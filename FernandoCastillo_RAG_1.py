from dotenv import load_dotenv
import os
import sys
import numpy as np
import csv
from openai import OpenAI
from docling.document_converter import DocumentConverter
from langchain_text_splitters import RecursiveCharacterTextSplitter


# 1. Configuración
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

if api_key is None:
    print("Error: OPENAI_API_KEY no encontrada en el entorno.")
    sys.exit(1)
else:
    print("API Key cargada correctamente.")

client = OpenAI(api_key=api_key)


# 2. Carga de documentos (docling)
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


# 3. Chunking
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,
    chunk_overlap=200,
    length_function=len,
    separators=["\n\n", "\n", ".", " "]
)

chunks = []          # texto de cada chunk
chunk_sources = []   # nombre del PDF origen de cada chunk

for doc_text, doc_name in zip(documents, doc_names):
    splits = text_splitter.split_text(doc_text)
    chunks.extend(splits)
    chunk_sources.extend([doc_name] * len(splits))

print(f"Total de chunks: {len(chunks)}")


# 4. Embeddings 
def get_embeddings(texts, model="text-embedding-3-small", batch_size=100):
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i: i + batch_size]
        response = client.embeddings.create(input=batch, model=model)
        all_embeddings.extend([d.embedding for d in response.data])
    return all_embeddings

print("Generando embeddings de los documentos...")
doc_embeddings = get_embeddings(chunks)
doc_embeddings_np = np.array(doc_embeddings)
print("Embeddings generados.")


# 5. Retrieval con MMR
def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)

def retrieve_mmr(query_embedding, doc_embeddings_np, doc_chunks, k=5, lambda_mult=0.6):
    """
    Retrieval con MMR:
    - k: número de chunks a recuperar
    - lambda_mult: balance relevancia (1.0) vs. diversidad (0.0)
    """
    query_emb = np.array(query_embedding)
    scores = doc_embeddings_np @ query_emb / (
        np.linalg.norm(doc_embeddings_np, axis=1) * np.linalg.norm(query_emb) + 1e-10
    )

    selected = []
    remaining = list(range(len(doc_chunks)))

    for _ in range(min(k, len(doc_chunks))):
        if not selected:
            best = int(np.argmax(scores))
        else:
            sel_embs = doc_embeddings_np[selected]
            mmr_scores = []
            for idx in remaining:
                relevance = scores[idx]
                redundancy = max(
                    cosine_similarity(doc_embeddings_np[idx], sel_embs[j])
                    for j in range(len(sel_embs))
                )
                mmr_scores.append(lambda_mult * relevance - (1 - lambda_mult) * redundancy)
            best = remaining[int(np.argmax(mmr_scores))]

        selected.append(best)
        remaining.remove(best)

    return [(doc_chunks[i], chunk_sources[i]) for i in selected]


# 6. Generación con prompt
def generar_respuesta(pregunta, chunks_recuperados):
    """
    chunks_recuperados: lista de (texto_chunk, nombre_fuente)
    Retorna: (respuesta_str, contexto_para_csv)
    """
    # Contexto para el prompt (con marcadores de fuente)
    contexto_prompt = "\n\n".join(
        f"[Fuente: {src}]\n{text}"
        for i, (text, src) in enumerate(chunks_recuperados, 1)
    )

    # Contexto para el CSV (limpio, sin saltos de línea innecesarios)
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
        temperature=0.0
    )

    respuesta = response.choices[0].message.content.strip()
    return respuesta, contexto_csv


# 7. Lectura de preguntas y generación de respuestas
if len(sys.argv) < 2:
    print("Uso: python FernandoCastillo_RAG_11.py preguntas.csv")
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

        if id_pregunta.lower() in ("id", "numero", "id_pregunta", "pregunta_id", ""):
            continue

        print(f"  → [{id_pregunta}] {texto_pregunta[:80]}...")

        q_emb = get_embeddings([texto_pregunta])[0]
        top_chunks = retrieve_mmr(q_emb, doc_embeddings_np, chunks, k=5, lambda_mult=0.6)
        respuesta, contexto_csv = generar_respuesta(texto_pregunta, top_chunks)

        resultados.append([id_pregunta, respuesta, contexto_csv])


# 8. Escritura del CSV de salida
archivo_salida = "FernandoCastillo_RAG_1.csv"
print(f"\nGuardando {len(resultados)} respuestas en '{archivo_salida}'...")
with open(archivo_salida, "w", encoding="utf-8", newline="") as f:
    f.write("id,answer,context\n")
    writer = csv.writer(f, quoting=csv.QUOTE_NONNUMERIC)
    for id_p, respuesta, contexto in resultados:
        respuesta_limpia = respuesta.replace("\n", " ").replace("\r", " ")
        contexto_limpio = contexto.replace("\n", " ").replace("\r", " ")
        writer.writerow([int(id_p), respuesta_limpia, contexto_limpio])

print("¡Proceso completado exitosamente!")
