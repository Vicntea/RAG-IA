import os
import sys
import csv
import gc  
import tiktoken
from dotenv import load_dotenv
from tabulate import tabulate

# ❗ Variables para evitar descargas o bloqueos en HuggingFace (Igual que RAG 1)
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

from openai import OpenAI
from docling.document_converter import DocumentConverter

# LangChain - Base
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

# LangChain - Componentes Avanzados (RAG 2)
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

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

# Precios aproximados
INPUT_PRICE_PER_1K = 0.00015
OUTPUT_PRICE_PER_1K = 0.0006
# endregion

# =========================================================
# region 2. Inicialización OpenAI
# =========================================================
client = OpenAI(api_key=api_key)
# endregion


# =========================================================
# region 3. Carga de documentos con Docling
# =========================================================
from docling.document_converter import DocumentConverter

# Usamos el convertidor por defecto. Docling ya sabe cómo manejar 
# la memoria y el OCR de manera óptima por sí mismo.
converter = DocumentConverter()

documents = []
doc_names = []
pdf_folder = "Documentos"

print("\nCargando documentos PDF...\n")
for filename in sorted(os.listdir(pdf_folder)):
    if filename.lower().endswith(".pdf"):
        filepath = os.path.join(pdf_folder, filename)
        print(f"Cargando: {filename}")
        try:
            # La conversión estándar es mucho más robusta contra errores
            result = converter.convert(filepath)
            markdown_text = result.document.export_to_markdown()
            
            # Limpieza básica
            markdown_text = markdown_text.replace("\n\n\n", "\n\n").strip()

            if markdown_text and len(markdown_text) > 50:
                documents.append(markdown_text)
                doc_names.append(filename)
                print(f"✅ {filename} cargado con éxito.")
            
            # Limpieza para liberar RAM
            del result
            gc.collect() 
        except Exception as e:
            print(f"❌ Error procesando {filename}: {e}")
            gc.collect()

if documents:
    print(f"\n✅ Total documentos cargados: {len(documents)}.")
else:
    print("\n❌ No se cargó ningún documento válido.")
# endregion

# region 4. Chunking (Separadores RAG 1)
# =========================================================
print("\nGenerando chunks...\n")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " "]
)

chunks = []
chunk_metadata = []

for doc_text, doc_name in zip(documents, doc_names):
    split_docs = splitter.split_text(doc_text)
    for i, chunk in enumerate(split_docs):
        chunks.append(chunk)
        chunk_metadata.append({"source": doc_name, "chunk_id": i})

print(f"Total chunks generados: {len(chunks)}")
# endregion

# =========================================================
# region 5. Embeddings y Vector Store (Chroma)
# =========================================================
print("\nCreando embeddings y base vectorial (por lotes)...\n")

embedding_model = OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=api_key)

if len(chunks) == 0:
    print("❌ No hay chunks generados. Abortando pipeline.")
    sys.exit(1)

# Procesar en lotes de 100 para evitar saturación de RAM
batch_size = 100
vectorstore = None

for i in range(0, len(chunks), batch_size):
    batch_texts = chunks[i:i + batch_size]
    batch_metas = chunk_metadata[i:i + batch_size]
    
    if vectorstore is None:
        vectorstore = Chroma.from_texts(
            texts=batch_texts,
            embedding=embedding_model,
            metadatas=batch_metas,
            persist_directory=CHROMA_DIR
        )
    else:
        vectorstore.add_texts(texts=batch_texts, metadatas=batch_metas)
    
    print(f"Lote {i//batch_size + 1} de {(len(chunks)//batch_size) + 1} procesado...")
    gc.collect() # Liberar RAM tras cada lote

print("Base vectorial creada correctamente.")
# endregion

# =========================================================
# region 6. Retriever Híbrido + Reranker (LÓGICA RAG 2)
# =========================================================
print("\nConfigurando Retriever Avanzado (Híbrido + Reranker)...")

# 6.1 Híbrido: BM25 (exacto) + Vector (semántico)
bm25_retriever = BM25Retriever.from_texts(chunks, metadatas=chunk_metadata)
bm25_retriever.k = 6
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 6})

ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever], 
    weights=[0.5, 0.5]
)

# 6.2 Reranker para máxima precisión clínica
reranker_model = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
reranker = CrossEncoderReranker(model=reranker_model, top_n=5)

# 6.3 Compresión Contextual (Ensamblado final)
advanced_retriever = ContextualCompressionRetriever(
    base_compressor=reranker, 
    base_retriever=ensemble_retriever
)
print("Retriever configurado.")
# endregion

# =========================================================
# region 7. Prompt (RAG 1)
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
# region 8. Utilitys tokens & cost (RAG 1)
# =========================================================
def count_tokens(text, model=MODEL_NAME):
    encoding = tiktoken.encoding_for_model(model)
    return len(encoding.encode(text))

def estimate_cost(input_tokens, output_tokens):
    input_cost = (input_tokens / 1000) * INPUT_PRICE_PER_1K
    output_cost = (output_tokens / 1000) * OUTPUT_PRICE_PER_1K
    return round(input_cost + output_cost, 6)
# endregion

# =========================================================
# region 9. Función principal RAG AGENTIC
# =========================================================
def answer_question(question):
    total_input_tokens = 0
    total_output_tokens = 0

    # -----------------------------------------
    # 1. Query Rewriting (RAG 2)
    # -----------------------------------------
    rw_prompt = f"""Eres un experto en información médica. 
    Reescribe la siguiente pregunta de un paciente para una consulta técnica precisa 
    en una base de datos médica. Mantén los términos técnicos.
    PREGUNTA: {question}"""
    
    # Contar tokens del rewritter
    total_input_tokens += count_tokens(rw_prompt)
    
    rw_response = client.chat.completions.create(
        model=MODEL_NAME, 
        messages=[{"role": "user", "content": rw_prompt}]
    )
    rewritten_query = rw_response.choices[0].message.content
    
    total_output_tokens += count_tokens(rewritten_query)

    # -----------------------------------------
    # 2. Retrieval Híbrido + Reranking
    # -----------------------------------------
    retrieved_docs = advanced_retriever.invoke(rewritten_query)

    # -----------------------------------------
    # 3. Construcción del contexto (Formato RAG 1)
    # -----------------------------------------
    context_parts = []
    for doc in retrieved_docs:
        source = doc.metadata.get("source", "desconocido")
        chunk_id = doc.metadata.get("chunk_id", -1)
        context_parts.append(f"[FUENTE: {source} | CHUNK {chunk_id}]\n{doc.page_content}")

    context = "\n\n".join(context_parts)

    # -----------------------------------------
    # 4. Prompt Final y Generación
    # -----------------------------------------
    user_prompt = f"""CONTEXTO:\n{context}\n\nPREGUNTA:\n{rewritten_query}"""

    total_input_tokens += count_tokens(SYSTEM_PROMPT + user_prompt)

    response = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ]
    )
    
    answer = response.choices[0].message.content
    total_output_tokens += count_tokens(answer)

    # -----------------------------------------
    # 5. Cálculos finales
    # -----------------------------------------
    total_tokens = total_input_tokens + total_output_tokens
    estimated_cost = estimate_cost(total_input_tokens, total_output_tokens)

    return {
        "answer": answer,
        "context": context,
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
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
total_tokens_all = 0
total_cost = 0

with open(archivo_preguntas, "r", encoding="utf-8") as f:
    reader = csv.reader(f)
    for row in reader:
        if len(row) < 2:
            continue

        id_pregunta = row[0].strip()
        texto_pregunta = row[1].strip()

        if id_pregunta.lower() in ("id", "numero", "id_pregunta", "pregunta_id", ""):
            continue

        print("\n=================================================")
        print(f"Pregunta [{id_pregunta}]")
        print("=================================================")
        print(f"\nPregunta original:\n{texto_pregunta}")

        try:
            rag_result = answer_question(texto_pregunta)

            print("\nRespuesta generada correctamente.")
            print(f"Input tokens: {rag_result['input_tokens']}")
            print(f"Output tokens: {rag_result['output_tokens']}")
            print(f"Total tokens: {rag_result['total_tokens']}")
            print(f"Costo estimado USD: ${rag_result['estimated_cost']}")

            total_input += rag_result["input_tokens"]
            total_output += rag_result["output_tokens"]
            total_tokens_all += rag_result["total_tokens"]
            total_cost += rag_result["estimated_cost"]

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

script_name = os.path.splitext(os.path.basename(__file__))[0]
OUTPUT_CSV = f"{script_name}_agentic_results.csv"

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "answer", "context"])
    for r in results:
        writer.writerow([
            r["id"],
            r["answer"].replace("\n", " "),
            r["context"].replace("\n", " ")
        ])

print(f"Resultados guardados en: {OUTPUT_CSV}")

print("\n=================================================")
print("RESULTADOS (TABLA)")
print("=================================================\n")

tabla = [
    [r["id"], r["answer"][:120] + "...", r["context"][:120] + "..."]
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
print(f"Tokens totales: {total_tokens_all}")
print(f"Costo total estimado USD: ${round(total_cost, 6)}")
# endregion