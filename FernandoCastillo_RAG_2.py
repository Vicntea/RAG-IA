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
    chunk_size=1200,
    chunk_overlap=200,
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


# 5. Multi-Query: generar variantes de la pregunta
#    El LLM reformula la pregunta de 3 formas distintas
#    para cubrir diferentes formas de expresar lo mismo

def generar_variantes(pregunta, n=3):
    prompt = f"""Genera {n} reformulaciones distintas de la siguiente pregunta médica sobre obesidad.
Cada reformulación debe usar vocabulario diferente pero mantener el mismo significado.
Responde SOLO con las {n} preguntas, una por línea, sin numeración ni explicaciones adicionales.

Pregunta original: {pregunta}"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7
    )
    lineas = response.choices[0].message.content.strip().split("\n")
    variantes = [v.strip() for v in lineas if v.strip()]
    return variantes[:n]


# 6. Retrieval Multi-Query con MMR
#    Busca con la pregunta original + cada variante,
#    junta todos los candidatos, los deduplica,
#    y aplica MMR para elegir los más relevantes y diversos

def cosine_sim_matrix(query_emb, matrix):
    query_emb = np.array(query_emb)
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_emb) + 1e-10
    return (matrix @ query_emb) / norms

def retrieve_multiquery_mmr(query_emb, variantes_embs, doc_embeddings_np,
                            chunks, chunk_sources,
                            k_per_query=4, k_final=5, lambda_mult=0.6):
    # Paso 1: recolectar candidatos de todas las queries
    todas_queries = [query_emb] + variantes_embs
    candidate_indices = set()

    for qemb in todas_queries:
        scores = cosine_sim_matrix(qemb, doc_embeddings_np)
        top = np.argsort(scores)[-k_per_query:][::-1]
        candidate_indices.update(top.tolist())

    candidate_indices = list(candidate_indices)
    candidate_embs = doc_embeddings_np[candidate_indices]

    # Paso 2: MMR sobre el pool de candidatos usando query original
    scores = cosine_sim_matrix(query_emb, candidate_embs)
    selected = []
    remaining = list(range(len(candidate_indices)))

    for _ in range(min(k_final, len(candidate_indices))):
        if not selected:
            best = int(np.argmax(scores))
        else:
            sel_embs = candidate_embs[selected]
            mmr_scores = []
            for idx in remaining:
                relevance = scores[idx]
                redundancy = max(
                    float(np.dot(candidate_embs[idx], sel_embs[j]) /
                          (np.linalg.norm(candidate_embs[idx]) * np.linalg.norm(sel_embs[j]) + 1e-10))
                    for j in range(len(sel_embs))
                )
                mmr_scores.append(lambda_mult * relevance - (1 - lambda_mult) * redundancy)
            best = remaining[int(np.argmax(mmr_scores))]

        selected.append(best)
        remaining.remove(best)

    global_indices = [candidate_indices[i] for i in selected]
    return [(chunks[i], chunk_sources[i]) for i in global_indices]


# 7. Generación con prompt estricto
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


# 8. Lectura de preguntas
if len(sys.argv) < 2:
    print("Uso: python FernandoCastillo_RAG_2.py preguntas.csv")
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

        # Embedding de la pregunta original
        q_emb = get_embeddings([texto_pregunta])[0]

        # Generar variantes y sus embeddings
        print(f"     Generando variantes...")
        variantes = generar_variantes(texto_pregunta, n=3)
        variantes_embs = get_embeddings(variantes)

        # Retrieval multi-query + MMR
        top_chunks = retrieve_multiquery_mmr(
            q_emb, variantes_embs, doc_embeddings_np,
            chunks, chunk_sources,
            k_per_query=4, k_final=5
        )

        respuesta, contexto_csv = generar_respuesta(texto_pregunta, top_chunks)
        resultados.append([int(id_pregunta), respuesta, contexto_csv])


# 9. Escritura del CSV de salida
archivo_salida = "FernandoCastillo_RAG_2.csv"
print(f"\nGuardando {len(resultados)} respuestas en '{archivo_salida}'...")

with open(archivo_salida, "w", encoding="utf-8", newline="") as f:
    f.write("id,answer,context\n")
    writer = csv.writer(f, quoting=csv.QUOTE_NONNUMERIC)
    for id_p, respuesta, contexto in resultados:
        respuesta_limpia = respuesta.replace("\n", " ").replace("\r", " ")
        contexto_limpio  = contexto.replace("\n", " ").replace("\r", " ")
        writer.writerow([id_p, respuesta_limpia, contexto_limpio])

print("¡Proceso completado exitosamente!")
