from dotenv import load_dotenv
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import sys
import csv
import tiktoken
from tabulate import tabulate

from openai import OpenAI

from docling.document_converter import DocumentConverter

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma


# =========================================================
# region 1. Configuración
# =========================================================

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if api_key is None:
    print("Error: OPENAI_API_KEY no encontrada en el entorno.")
    sys.exit(1)

print("API Key cargada correctamente.")

MODEL_NAME = "gpt-4o-mini"

EMBEDDING_MODEL = "text-embedding-3-small"

CHROMA_DIR = "./chroma_db"

# Precios aproximados (puedes ajustarlos si cambian)
INPUT_PRICE_PER_1K = 0.00015
OUTPUT_PRICE_PER_1K = 0.0006

# endregion


# =========================================================
# region 2. Inicialización OpenAI
# =========================================================

client = OpenAI(api_key=api_key)

# endregion


# =========================================================
# region 3. Carga de documentos con Docling (FIXED)
# =========================================================

pdf_folder = "Documentos"

if not os.path.exists(pdf_folder):
    print(f"Error: carpeta '{pdf_folder}' no encontrada.")
    sys.exit(1)

documents = []
doc_names = []

converter = DocumentConverter()

print("\nCargando documentos PDF...\n")

for filename in sorted(os.listdir(pdf_folder)):

    if filename.lower().endswith(".pdf"):

        filepath = os.path.join(pdf_folder, filename)

        print(f"Cargando: {filepath}")

        try:
            # ❗ FIX IMPORTANTE: Docling sin flags experimentales
            result = converter.convert(filepath)

            markdown_text = result.document.export_to_markdown()

            # validación mínima
            if not markdown_text or len(markdown_text.strip()) < 50:
                print(f"⚠️ Documento vacío o insuficiente: {filename}")
                continue

            documents.append(markdown_text)
            doc_names.append(filename)

        except Exception as e:
            print(f"❌ Error procesando {filename}: {e}")
            continue

print(f"\nTotal documentos cargados: {len(documents)}")

# ❗ FIX CRÍTICO 1: abortar si Docling falla
if len(documents) == 0:
    print("❌ No se cargó ningún documento válido. Abortando pipeline.")
    sys.exit(1)

# endregion

# =========================================================
# region 4. Chunking
# =========================================================

print("\nGenerando chunks...\n")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=120,
    separators=[
        "\n## ",
        "\n### ",
        "\n\n",
        "\n",
        ". ",
        " "
    ]
)

chunks = []
chunk_metadata = []

for doc_text, doc_name in zip(documents, doc_names):

    split_docs = splitter.split_text(doc_text)

    for i, chunk in enumerate(split_docs):

        chunks.append(chunk)

        chunk_metadata.append({
            "source": doc_name,
            "chunk_id": i
        })

print(f"Total chunks generados: {len(chunks)}")

# endregion


# =========================================================
# region 5. Embeddings 
# y Vector Store
# =========================================================

print("\nCreando embeddings y base vectorial...\n")

embedding_model = OpenAIEmbeddings(
    model=EMBEDDING_MODEL,
    api_key=api_key
)
if len(chunks) == 0:
    print("❌ No hay chunks generados. Abortando pipeline.")
    sys.exit(1)
vectorstore = Chroma.from_texts(
    texts=chunks,
    embedding=embedding_model,
    metadatas=chunk_metadata,
    persist_directory=CHROMA_DIR
)

print("Base vectorial creada correctamente.")

# endregion


# =========================================================
# region 6. Retriever con MMR
# =========================================================

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 12,
        "lambda_mult": 0.5
    }
)

print("\nRetriever configurado.")

# endregion


# =========================================================
# region 7. Prompt 
# =========================================================

SYSTEM_PROMPT = """
Eres un asistente clínico especializado en obesidad.

INSTRUCCIONES:
- Responde SOLO usando el contexto proporcionado.
- Si la respuesta no está en el contexto, dilo explícitamente.
- No inventes información médica.
- Mantén un tono profesional y claro.
- Sé conciso.
- Incluye referencias [FUENTE].
"""

# endregion


# =========================================================
# region 8. Utilitys
#  tokens & cost
# =========================================================

def count_tokens(text, model=MODEL_NAME):

    encoding = tiktoken.encoding_for_model(model)

    return len(encoding.encode(text))


def estimate_cost(input_tokens, output_tokens):

    input_cost = (input_tokens / 1000) * INPUT_PRICE_PER_1K

    output_cost = (output_tokens / 1000) * OUTPUT_PRICE_PER_1K

    total_cost = input_cost + output_cost

    return round(total_cost, 6)

# endregion


# =========================================================
# region 9. Función principal RAG
# =========================================================

def answer_question(question):

    # -----------------------------------------
    # Retrieval
    # -----------------------------------------

    retrieved_docs = retriever.invoke(question)

    # -----------------------------------------
    # Construcción del contexto
    # -----------------------------------------

    context_parts = []

    for doc in retrieved_docs:

        source = doc.metadata.get("source", "desconocido")

        chunk_id = doc.metadata.get("chunk_id", -1)

        context_parts.append(
            f"[FUENTE: {source} | CHUNK {chunk_id}]\n{doc.page_content}"
        )

    context = "\n\n".join(context_parts)

    # -----------------------------------------
    # Prompt usuario
    # -----------------------------------------

    user_prompt = f"""
CONTEXTO:

{context}

PREGUNTA:

{question}
"""

    # -----------------------------------------
    # Tokens input
    # -----------------------------------------

    input_tokens = count_tokens(SYSTEM_PROMPT + user_prompt)

    # -----------------------------------------
    # Llamada al modelo
    # -----------------------------------------

    response = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0.2,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]
    )

    answer = response.choices[0].message.content

    # -----------------------------------------
    # Tokens output
    # -----------------------------------------

    output_tokens = count_tokens(answer)

    total_tokens = input_tokens + output_tokens

    estimated_cost = estimate_cost(
        input_tokens,
        output_tokens
    )

    # -----------------------------------------
    # Resultado final
    # -----------------------------------------

    return {
        "answer": answer,
        "context": context,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "estimated_cost": estimated_cost
    }

# endregion


# =========================================================
# region 10. Lectura de preguntas
# =========================================================

if len(sys.argv) < 2:

    print("\nUso:")
    print("python script.py preguntas.csv")

    sys.exit(1)

archivo_preguntas = sys.argv[1]

if not os.path.exists(archivo_preguntas):

    print(f"Error: El archivo '{archivo_preguntas}' no existe.")

    sys.exit(1)

print(f"\nLeyendo preguntas desde: {archivo_preguntas}")

# endregion


# =========================================================
# region 11. Procesamiento RAG
# =========================================================

results = []

total_input = 0
total_output = 0
total_tokens = 0
total_cost = 0

with open(archivo_preguntas, "r", encoding="utf-8") as f:

    reader = csv.reader(f)

    for row in reader:

        if len(row) < 2:
            continue

        id_pregunta = row[0].strip()

        texto_pregunta = row[1].strip()

        # Saltar encabezados
        if id_pregunta.lower() in (
            "id",
            "numero",
            "id_pregunta",
            "pregunta_id",
            ""
        ):
            continue

        print("\n=================================================")
        print(f"Pregunta [{id_pregunta}]")
        print("=================================================")

        print(f"\nPregunta:")
        print(texto_pregunta)

        try:

            rag_result = answer_question(texto_pregunta)

            # -----------------------------------------
            # Logs
            # -----------------------------------------

            print("\nRespuesta generada correctamente.")

            print(f"Input tokens: {rag_result['input_tokens']}")
            print(f"Output tokens: {rag_result['output_tokens']}")
            print(f"Total tokens: {rag_result['total_tokens']}")
            print(f"Costo estimado USD: ${rag_result['estimated_cost']}")

            # -----------------------------------------
            # Acumuladores
            # -----------------------------------------

            total_input += rag_result["input_tokens"]

            total_output += rag_result["output_tokens"]

            total_tokens += rag_result["total_tokens"]

            total_cost += rag_result["estimated_cost"]

            # -----------------------------------------
            # CSV limpio
            # -----------------------------------------

            results.append({
                "id": id_pregunta,
                "answer": rag_result["answer"],
                "context": rag_result["context"]
            })

        except Exception as e:

            print(f"\nError procesando pregunta: {e}")

            results.append({
                "id": id_pregunta,
                "answer": f"ERROR: {e}",
                "context": ""
            })

# endregion

# =========================================================
# region 12. Escritura CSV salida + TABLA
# =========================================================

print("\nGuardando resultados...\n")

# -------- CSV --------
script_name = os.path.splitext(os.path.basename(__file__))[0]
OUTPUT_CSV = f"{script_name}.csv"

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)

    # header
    writer.writerow(["id", "answer", "context"])

    # rows
    for r in results:
        writer.writerow([
            r["id"],
            r["answer"].replace("\n", " "),
            r["context"].replace("\n", " ")
        ])

print(f"Resultados guardados en: {OUTPUT_CSV}")

# -------- TABLA EN CONSOLA --------
print("\n=================================================")
print("RESULTADOS (TABLA)")
print("=================================================\n")

tabla = [
    [r["id"], r["answer"][:120], r["context"][:120]]
    for r in results
]

print(tabulate(tabla, headers=["id", "answer", "context"], tablefmt="grid"))

# endregion

# =========================================================
# region 13. Resumen final
# =========================================================

print("\n=================================================")
print("RESUMEN FINAL")
print("=================================================")

print(f"Preguntas procesadas: {len(results)}")
print(f"Input tokens totales: {total_input}")
print(f"Output tokens totales: {total_output}")
print(f"Tokens totales: {total_tokens}")
print(f"Costo total estimado USD: ${round(total_cost, 6)}")

# endregion