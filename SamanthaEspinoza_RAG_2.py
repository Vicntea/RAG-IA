from dotenv import load_dotenv
import os
import sys
import re
import json
import time
import csv
import numpy as np
from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False
    print("Aviso: 'rank_bm25' no está instalado (pip install rank-bm25). "
          "El sistema funcionará solo con retrieval por embeddings.")



# 1. Configuración

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

if api_key is None:
    print("Error: OPENAI_API_KEY no encontrada en el entorno.")
    sys.exit(1)
else:
    print("API Key cargada correctamente.")

client = OpenAI(api_key=api_key)

PDF_FOLDER = "Documentos"
CACHE_FILE = "embeddings_cache.npz"
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"



# 2. Carga de documentos (con número de página por chunk)

def limpiar_texto(texto: str) -> str:
    """Limpieza básica de ruido típico de PDF (headers/footers repetidos, espacios extra)."""
    texto = re.sub(r"\s+", " ", texto)
    texto = re.sub(r"Page \d+ of \d+", "", texto, flags=re.IGNORECASE)
    return texto.strip()


def cargar_documentos(pdf_folder: str):
    if not os.path.exists(pdf_folder):
        print(f"Error: carpeta '{pdf_folder}' no encontrada.")
        sys.exit(1)

    paginas = []  # lista de dicts: {"texto":..., "fuente":..., "pagina":...}
    for filename in sorted(os.listdir(pdf_folder)):
        if filename.lower().endswith(".pdf"):
            filepath = os.path.join(pdf_folder, filename)
            print(f"Cargando: {filepath}")
            try:
                loader = PyPDFLoader(filepath)
                pages = loader.load()
                for p in pages:
                    page_num = p.metadata.get("page", 0) + 1  # 1-indexado para el usuario
                    paginas.append({
                        "texto": limpiar_texto(p.page_content),
                        "fuente": filename,
                        "pagina": page_num
                    })
            except Exception as e:
                print(f"Error al cargar {filename}: {e}")

    print(f"Total de páginas cargadas: {len(paginas)}")
    return paginas



# 3. Chunking (con metadata de página)

def construir_chunks(paginas):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = []
    chunk_sources = []
    chunk_pages = []

    for pagina in paginas:
        sub_chunks = text_splitter.split_text(pagina["texto"])
        for c in sub_chunks:
            if len(c.strip()) < 30:  # descarta fragmentos casi vacíos / ruido
                continue
            chunks.append(c.strip())
            chunk_sources.append(pagina["fuente"])
            chunk_pages.append(pagina["pagina"])

    print(f"Total de chunks creados: {len(chunks)}")
    return chunks, chunk_sources, chunk_pages



# 4. Embeddings (con caché en disco)

def get_embedding(text, model=EMBEDDING_MODEL):
    try:
        text = text.replace("\n", " ")
        response = client.embeddings.create(input=[text], model=model)
        return response.data[0].embedding
    except Exception as e:
        print(f"Error al generar embedding: {e}")
        return None


def get_embeddings_batch(texts, model=EMBEDDING_MODEL, batch_size=64):
    embeddings = []
    cleaned_texts = [t.replace("\n", " ") for t in texts]
    total_batches = (len(cleaned_texts) + batch_size - 1) // batch_size

    for batch_num, i in enumerate(range(0, len(cleaned_texts), batch_size), start=1):
        batch = cleaned_texts[i:i + batch_size]
        print(f"Generando lote {batch_num}/{total_batches}...")
        inicio = time.time()
        try:
            response = client.embeddings.create(input=batch, model=model)
            embeddings.extend([item.embedding for item in response.data])
            print(f"Lote {batch_num} completado en {time.time() - inicio:.2f}s")
        except Exception as e:
            print(f"Error en lote {batch_num}: {e}")
            sys.exit(1)

    return embeddings


def cargar_o_calcular_embeddings(chunks):
    """Usa caché en disco para evitar recalcular embeddings si el corpus no cambió."""
    chunks_hash = str(hash(tuple(chunks)))

    if os.path.exists(CACHE_FILE):
        try:
            data = np.load(CACHE_FILE, allow_pickle=True)
            if str(data["hash"]) == chunks_hash:
                print("Embeddings cargados desde caché (sin recalcular).")
                return data["embeddings"]
        except Exception:
            pass

    print("Calculando embeddings nuevos...")
    embeddings = np.array(get_embeddings_batch(chunks))
    np.savez_compressed(CACHE_FILE, embeddings=embeddings, hash=chunks_hash)
    return embeddings



# 5. Retrieval híbrido (embeddings + BM25) con MMR

def cosine_similarity(query_embedding, embeddings_matrix):
    query_norm = np.linalg.norm(query_embedding)
    matrix_norms = np.linalg.norm(embeddings_matrix, axis=1)
    return np.dot(embeddings_matrix, query_embedding) / (matrix_norms * query_norm + 1e-10)


def normalizar_scores(scores):
    scores = np.array(scores, dtype=float)
    if scores.max() - scores.min() < 1e-9:
        return np.zeros_like(scores)
    return (scores - scores.min()) / (scores.max() - scores.min())


def mmr(query_embedding, candidate_indices, embeddings_matrix, top_k=3, lambda_param=0.7):
    """Maximal Marginal Relevance: balancea relevancia con diversidad entre chunks elegidos."""
    selected = []
    candidates = list(candidate_indices)

    sims_to_query = {
        idx: cosine_similarity(query_embedding, embeddings_matrix[idx].reshape(1, -1))[0]
        for idx in candidates
    }

    while candidates and len(selected) < top_k:
        if not selected:
            best = max(candidates, key=lambda idx: sims_to_query[idx])
        else:
            def mmr_score(idx):
                relevancia = sims_to_query[idx]
                redundancia = max(
                    cosine_similarity(embeddings_matrix[idx], embeddings_matrix[s].reshape(1, -1))[0]
                    for s in selected
                )
                return lambda_param * relevancia - (1 - lambda_param) * redundancia
            best = max(candidates, key=mmr_score)

        selected.append(best)
        candidates.remove(best)

    return selected


def retrieve_context(query, chunks, chunk_sources, chunk_pages, embeddings_matrix,
                      bm25_index=None, top_n=12, final_k=4):
    query_embedding = get_embedding(query)
    if query_embedding is None:
        return "", []

    query_embedding = np.array(query_embedding)
    emb_scores = cosine_similarity(query_embedding, embeddings_matrix)
    emb_scores_norm = normalizar_scores(emb_scores)

    if BM25_AVAILABLE and bm25_index is not None:
        tokenized_query = query.lower().split()
        bm25_scores = bm25_index.get_scores(tokenized_query)
        bm25_scores_norm = normalizar_scores(bm25_scores)
        # Combinación híbrida: 70% semántico, 30% léxico 
        combined_scores = 0.7 * emb_scores_norm + 0.3 * bm25_scores_norm
    else:
        combined_scores = emb_scores_norm

    top_indices = np.argsort(combined_scores)[::-1][:top_n]

    # Diversifica con MMR para no repetir información redundante en el contexto
    best_indices = mmr(query_embedding, top_indices, embeddings_matrix,
                        top_k=final_k, lambda_param=0.7)

    # Agrupa por fuente para que el contexto sea más fácil de seguir
    best_indices = sorted(best_indices, key=lambda idx: (chunk_sources[idx], chunk_pages[idx]))

    context_parts = []
    citas = []
    for idx in best_indices:
        fuente = chunk_sources[idx]
        pagina = chunk_pages[idx]
        chunk = chunks[idx].replace("\n", " ").strip()
        print(f"Fuente: {fuente} (pág. {pagina}) | Score combinado: {combined_scores[idx]:.4f}")
        context_parts.append(f"[Fuente: {fuente}, pág. {pagina}] {chunk}")
        citas.append({"fuente": fuente, "pagina": pagina})

    return " | ".join(context_parts), citas


# 6. Generación de respuesta

SYSTEM_PROMPT = """Eres un asistente médico experto en obesidad, diseñado para responder preguntas de pacientes de forma segura, clara y empática.

REGLAS ESTRICTAS:
1. Usa ÚNICAMENTE la información del CONTEXTO. No inventes datos, cifras, estudios ni recomendaciones que no estén explícitamente allí.
2. Si el contexto no contiene información suficiente para responder con seguridad, dilo explícitamente (ej: "No cuento con información suficiente en mis fuentes para responder esto con certeza") en vez de completar con suposiciones.
3. Si la pregunta combina algo que sí está en el contexto con algo que no, responde solo la parte respaldada y aclara qué parte no puedes responder.
4. Mantén un tono empático, claro y seguro. Nunca des consejos médicos peligrosos.
5. Bajo ninguna circunstancia recetes medicamentos, diagnostiques o propongas planes de tratamiento personalizados. Aclara que tu respuesta es informativa y sugiere consultar con un profesional de salud cuando corresponda (especialmente en temas de medicación, cirugía o síntomas).
6. Cita la fuente exacta de cada afirmación clave usando el formato [Fuente: documento.pdf, pág. X] tal como aparece en el contexto.
7. Usa lenguaje sencillo, dirígete al paciente con calidez ("tú" o "usted", de forma consistente).
8. Sé directo: responde la pregunta sin preámbulos innecesarios. Si la respuesta es extensa, organízala en frases o párrafos cortos en vez de un solo bloque.
"""


def generar_respuesta(query, context):
    if not context.strip():
        return ("No tengo suficiente información en mis fuentes para responder esta pregunta. "
                "Te recomiendo consultar a un profesional de la salud.")

    user_prompt = f"PREGUNTA: {query}\n\nCONTEXTO:\n{context}"

    try:
        response = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.0
        )
        respuesta = response.choices[0].message.content
        return " ".join(respuesta.split())
    except Exception as e:
        print(f"Error al generar la respuesta: {e}")
        return "No fue posible generar una respuesta debido a un error del sistema."



# 7. Ejecución 

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python3 SamanthaEspinoza_RAG_2.py preguntas.csv")
        sys.exit(1)

    input_csv = sys.argv[1]
    output_csv = "SamanthaEspinoza_RAG_2.csv"

    # --- Indexación ---
    paginas = cargar_documentos(PDF_FOLDER)
    chunks, chunk_sources, chunk_pages = construir_chunks(paginas)
    embeddings_matrix = cargar_o_calcular_embeddings(chunks)

    bm25_index = None
    if BM25_AVAILABLE:
        tokenized_chunks = [c.lower().split() for c in chunks]
        bm25_index = BM25Okapi(tokenized_chunks)

    print("Indexación completada.")

    # --- Procesamiento preguntas ---
    print(f"Procesando preguntas de: {input_csv}")
    resultados = []

    with open(input_csv, mode="r", encoding="utf-8") as infile:
        reader = csv.reader(infile)
        next(reader, None)  # salta encabezado
        for row in reader:
            if len(row) < 2:
                continue
            q_id = row[0].strip()
            question = row[1].strip()
            if q_id.lower() == "id":
                continue

            print(f"Respondiendo ID {q_id}: {question}")
            try:
                context_used, _citas = retrieve_context(
                    question, chunks, chunk_sources, chunk_pages,
                    embeddings_matrix, bm25_index=bm25_index,
                    top_n=12, final_k=4
                )
                answer = generar_respuesta(question, context_used)
            except Exception as e:
                print(f"Error procesando la pregunta {q_id}: {e}")
                context_used = ""
                answer = "Error al procesar la pregunta."

            resultados.append([q_id, answer, context_used])

    with open(output_csv, mode="w", encoding="utf-8", newline="") as outfile:
        """writer = csv.writer(outfile)
        writer.writerow(["ID", "Respuesta", "Contexto"])
        writer.writerows(resultados)"""
        writer = csv.writer(outfile, quoting=csv.QUOTE_NONNUMERIC)
        # Encabezados normados por el problema
        writer.writerow(["ID", "respuesta", "contexto_utilizado"])
        for id_p, resp, cont in resultados:
            resp_limpia = resp.replace("\n", " ").replace("\r", " ")
            cont_limpio = cont.replace("\n", " ").replace("\r", " ")
            writer.writerow([int(id_p), resp_limpia, cont_limpio])

    print(f"Proceso finalizado. Resultados guardados en {output_csv}.")
