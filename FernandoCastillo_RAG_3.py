from dotenv import load_dotenv
import os
import sys
import numpy as np
import csv
from openai import OpenAI
from docling.document_converter import DocumentConverter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi


# 1. Configuración

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

if api_key is None:
    print("Error: OPENAI_API_KEY no encontrada en el entorno.")
    sys.exit(1)
else:
    print("API Key cargada correctamente.")

client = OpenAI(api_key=api_key)


# 2. Carga de documentos (Docling)
pdf_folder = "Documentos"
if not os.path.exists(pdf_folder):
    print(f"Error: carpeta '{pdf_folder}' no encontrada.")
    sys.exit(1)

documents = []
doc_names = []
converter = DocumentConverter()

for filename in sorted(os.listdir(pdf_folder)):
    if filename.lower().endswith(".pdf"):
        filepath = os.path.join(pdf_folder, filename)
        print(f"Cargando: {filepath}")
        result = converter.convert(filepath)
        documents.append(result.document.export_to_markdown())
        doc_names.append(filename)

print(f"Total de documentos cargados: {len(documents)}")


# 3. Chunking con trazabilidad de fuente
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150,
    length_function=len,
    separators=["\n\n", "\n", ".", " "]
)

chunks = []
chunk_sources = []

for doc_text, doc_name in zip(documents, doc_names):
    splits = text_splitter.split_text(doc_text)
    chunks.extend(splits)
    chunk_sources.extend([doc_name] * len(splits))

print(f"Total de chunks: {len(chunks)}")


# 4. Embeddings en lotes
def get_embeddings(texts, model="text-embedding-3-small", batch_size=100):
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        response = client.embeddings.create(input=batch, model=model)
        all_embeddings.extend([d.embedding for d in response.data])
    return all_embeddings

print("Generando embeddings de los documentos...")
doc_embeddings = get_embeddings(chunks)
doc_embeddings_np = np.array(doc_embeddings)
print("Embeddings generados.")


# 5. Índice BM25 (búsqueda por palabras clave exactas)
#    Complementa los embeddings para términos médicos precisos
#    como "metformina", "IMC", "liraglutide", etc.
print("Construyendo índice BM25...")
tokenized_chunks = [chunk.lower().split() for chunk in chunks]
bm25 = BM25Okapi(tokenized_chunks)
print("Índice BM25 listo.")


# 6. Hybrid Search: BM25 + Embeddings
#    Combina los dos scores normalizados al rango [0,1]
#    y los promedia para obtener un ranking final
def hybrid_search(query, query_emb, doc_embeddings_np, bm25, k=5, alpha=0.5):
    """
    alpha controla el balance entre los dos métodos:
    - alpha=1.0 → solo embeddings (semántico)
    - alpha=0.0 → solo BM25 (palabras exactas)
    - alpha=0.5 → igual peso a ambos
    """
    # Score semántico (cosine similarity) → normalizado a [0,1]
    query_emb = np.array(query_emb)
    cosine_scores = doc_embeddings_np @ query_emb / (
        np.linalg.norm(doc_embeddings_np, axis=1) * np.linalg.norm(query_emb) + 1e-10
    )
    cosine_norm = (cosine_scores - cosine_scores.min()) / (cosine_scores.max() - cosine_scores.min() + 1e-10)

    # Score por palabras clave (BM25) → normalizado a [0,1]
    bm25_scores = np.array(bm25.get_scores(query.lower().split()))
    bm25_max = bm25_scores.max()
    bm25_norm = bm25_scores / (bm25_max + 1e-10)

    # Score combinado
    combined = alpha * cosine_norm + (1 - alpha) * bm25_norm

    top_k_indices = np.argsort(combined)[-k:][::-1]
    return [(chunks[i], chunk_sources[i]) for i in top_k_indices]


# 7. Compresión de contexto
#    Para cada chunk recuperado, el LLM extrae SOLO
#    las oraciones que realmente responden la pregunta.
#    Reduce ruido y mejora la faithfulness del modelo.
def comprimir_chunk(pregunta, chunk_text, fuente):
    """
    Extrae solo las oraciones relevantes de un chunk.
    Si nada es relevante, devuelve None para descartar el chunk.
    """
    prompt = f"""Eres un extractor de información médica.
Tu tarea es extraer SOLO las oraciones del fragmento que son directamente útiles para responder la pregunta.
Si ninguna oración del fragmento es relevante, responde exactamente: SIN_INFORMACION
No agregues texto propio, explicaciones ni reformulaciones.

Pregunta: {pregunta}

Fragmento:
{chunk_text}"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=300
    )
    resultado = response.choices[0].message.content.strip()
    if resultado == "SIN_INFORMACION" or len(resultado) < 20:
        return None
    return (resultado, fuente)

def comprimir_contexto(pregunta, chunks_recuperados):
    """
    Aplica compresión a todos los chunks recuperados.
    Descarta los que no aportan información relevante.
    """
    comprimidos = []
    for chunk_text, fuente in chunks_recuperados:
        resultado = comprimir_chunk(pregunta, chunk_text, fuente)
        if resultado is not None:
            comprimidos.append(resultado)
    # Si todos fueron descartados, usar los originales como fallback
    if not comprimidos:
        return chunks_recuperados
    return comprimidos


# 8. Generación con contexto comprimido
def generar_respuesta(pregunta, chunks_recuperados):
    contexto_prompt = "\n\n".join(
        f"[Fuente: {src}]\n{text}"
        for text, src in chunks_recuperados
    )
    contexto_csv = " | ".join(
        f"[{src}]: {text.strip().replace(chr(10), ' ')}"
        for text, src in chunks_recuperados
    )

    prompt_sistema = """Eres un asistente virtual especializado en salud, diseñado para responder preguntas de pacientes sobre la obesidad de forma segura, clara y empática.

REGLAS ESTRICTAS:
1. Responde ÚNICAMENTE con información presente en el contexto proporcionado.
2. Si el contexto no contiene información suficiente, indícalo explícitamente: "No tengo información suficiente para responder esto con certeza."
3. CERO alucinaciones: no inventes datos, cifras ni recomendaciones ausentes del contexto.
4. Tono: empático, claro y comprensible para un paciente sin formación médica.
5. Seguridad clínica: nunca recetes medicamentos, dosis ni procedimientos. Siempre sugiere consultar a un profesional de salud para decisiones individuales.
6. Estructura tu respuesta en párrafos breves. Usa viñetas solo si mejora la claridad.
7. Cita la fuente cuando sea posible (nombre del documento entre corchetes)."""

    prompt_usuario = f"Contexto médico:\n{contexto_prompt}\n\nPregunta del paciente: {pregunta}"

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": prompt_sistema},
            {"role": "user", "content": prompt_usuario}
        ],
        temperature=0.0,
        max_tokens=600
    )
    return response.choices[0].message.content.strip(), contexto_csv


# 9. Lectura de preguntas
if len(sys.argv) < 2:
    print("Uso: python FernandoCastillo_RAG_3.py preguntas.csv")
    sys.exit(1)

archivo_preguntas = sys.argv[1]
if not os.path.exists(archivo_preguntas):
    print(f"Error: El archivo '{archivo_preguntas}' no existe.")
    sys.exit(1)

print(f"\nLeyendo preguntas desde {archivo_preguntas}...")
resultados = []

with open(archivo_preguntas, "r", encoding="utf-8") as f:
    reader = csv.reader(f)
    for row in reader:
        if len(row) < 2:
            continue
        id_pregunta = row[0].strip()
        texto_pregunta = row[1].strip()

        try:
            int(id_pregunta)
        except ValueError:
            continue  # saltar encabezado o filas no numéricas

        print(f"  → [{id_pregunta}] {texto_pregunta[:80]}...")

        # Embedding de la pregunta
        q_emb = get_embeddings([texto_pregunta])[0]

        # Hybrid search: BM25 + embeddings
        print(f"     Hybrid search...")
        top_chunks = hybrid_search(texto_pregunta, q_emb, doc_embeddings_np, bm25, k=7, alpha=0.5)

        # Compresión de contexto: extraer solo lo relevante de cada chunk
        print(f"     Comprimiendo contexto...")
        chunks_comprimidos = comprimir_contexto(texto_pregunta, top_chunks)

        respuesta, contexto_csv = generar_respuesta(texto_pregunta, chunks_comprimidos)
        resultados.append([int(id_pregunta), respuesta, contexto_csv])


# 10. Escritura del CSV de salida
archivo_salida = "FernandoCastillo_RAG_3.csv"
print(f"\nGuardando {len(resultados)} respuestas en '{archivo_salida}'...")

with open(archivo_salida, "w", encoding="utf-8", newline="") as f:
    f.write("id,answer,context\n")
    writer = csv.writer(f, quoting=csv.QUOTE_NONNUMERIC)
    for id_p, respuesta, contexto in resultados:
        respuesta_limpia = respuesta.replace("\n", " ").replace("\r", " ")
        contexto_limpio  = contexto.replace("\n", " ").replace("\r", " ")
        writer.writerow([id_p, respuesta_limpia, contexto_limpio])

print("¡Proceso completado exitosamente!")
