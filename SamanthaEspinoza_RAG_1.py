from dotenv import load_dotenv
import os
import sys
import numpy as np
import csv
from openai import OpenAI
#from docling.document_converter import DocumentConverter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader


# 1. Configuración
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

if api_key is None:
    print("Error: OPENAI_API_KEY no encontrada en el entorno.")
    sys.exit(1)
else:
    print("API Key cargada correctamente.")

client = OpenAI(api_key=api_key)

# Validación argumentos
if len(sys.argv) < 2:
    print("Error, ejecutar como: python3 SamanthaEspinoza_RAG_1.py preguntas.csv")
    sys.exit(1)
    
archivo_preguntas = sys.argv[1]
if not os.path.exists(archivo_preguntas):
    print(f"Error: el archivo de preguntas '{archivo_preguntas}' no existe.")
    sys.exit(1)


# 2. Carga de documentos (PyPDFLoader)

pdf_folder = "Documentos"
if not os.path.exists(pdf_folder):
    print(f"Error: carpeta '{pdf_folder}' no encontrada.")
    sys.exit(1)

documents = []          
doc_names = []   

print("\n📖 1. Procesando y convirtiendo PDFs con PyPDFLoader...")
for filename in sorted(os.listdir(pdf_folder)):
    if filename.lower().endswith(".pdf"):
        filepath = os.path.join(pdf_folder, filename)
        print(f"  → Extrayendo texto de: {filename}")
        try:
            loader = PyPDFLoader(filepath)
            docs = loader.load()
            # Juntamos todas las páginas del PDF en un solo string de texto
            texto_completo = "\n\n".join([doc.page_content for doc in docs])
            
            documents.append(texto_completo)
            doc_names.append(filename)
        except Exception as e:
            print(f"Error al procesar {filename}: {e}")

print(f"Total de documentos cargados exitosamente: {len(documents)}")

# 3. Chunking
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=900,
    chunk_overlap=150,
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

# 4. Embeddings (Batching)
def get_embeddings(texts, model="text-embedding-3-large", batch_size=100):
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i: i + batch_size]
        response = client.embeddings.create(input=batch, model=model)
        all_embeddings.extend([d.embedding for d in response.data])
    return all_embeddings

doc_embeddings = get_embeddings(chunks)
doc_embeddings_np = np.array(doc_embeddings)
print("Base de conocimiento vectorizada con éxito.")

# 5. Retrieval con MMR
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)

def retrieve_mmr(query_embedding, doc_embeddings_np, k=4, lambda_mult=0.65):
    query_emb = np.array(query_embedding)
    
    scores = doc_embeddings_np @ query_emb / (
        np.linalg.norm(doc_embeddings_np, axis=1) * np.linalg.norm(query_emb) + 1e-10
    )
    
    selected = []
    remaining = list(range(len(chunks)))
    
    for _ in range(min(k, len(chunks))):
        if not selected:
            best = int(np.argmax(scores))
        else:
            sel_embs = doc_embeddings_np[selected]
            mmr_scores = []
            for idx in remaining:
                relevance = scores[idx]
                redundancy = max(cosine_similarity(doc_embeddings_np[idx], sel_embs[j]) 
                                for j in range(len(sel_embs)))
                mmr_scores.append(lambda_mult * relevance - (1 - lambda_mult) * redundancy)
            best = remaining[int(np.argmax(mmr_scores))]

        selected.append(best)
        remaining.remove(best)

    return [(chunks[i], chunk_sources[i]) for i in selected]

# 6. Generación con prompt
def generar_respuesta(pregunta, chunks_recuperados):
    
    contexto_estructurado = ""
    for i, (text, src) in enumerate(chunks_recuperados, 1):
        contexto_estructurado += f"--- FRAGMENTO {i} (Fuente: {src}) ---\n{text}\n\n"

    prompt_sistema = """Eres un asistente virtual especializado en salud, diseñado para responder preguntas de pacientes sobre la obesidad de forma segura, clara y empática.
    
    PROTOCLO Y REGLAS DE RESPUESTA ESTRICTAS (Cumplimiento obligatorio para el Juez):

   1. Fidelidad al Contexto y Groundedness (30%): Responde utilizando EXCLUSIVAMENTE la información explícita, lineamientos y principios médicos provistos en el CONTEXTO. CERO alucinaciones: no inventes datos, cifras, estudios ni recomendaciones fuera de los textos.
    - Si el paciente hace una pregunta sobre una situación cotidiana o vivencial (como ir a un cumpleaños, desanimarse por bajar poco peso, tener un asado familiar o enfrentar la alimentación de su hogar), debes responder aplicando con empatía los principios generales aplicables que sí figuran en los textos (como el enfoque a largo plazo, consistencia de hábitos, modificaciones culinarias en el hogar, etc.) y citar el documento de origen. Esto es considerado totalmente fiel y soportado por el contexto siempre que no inventes datos clínicos o farmacológicos.
    - ÚNICAMENTE si la pregunta aborda un tema médico o clínico totalmente ajeno, desconocido o ausente en los documentos (por ejemplo, síntomas médicos agudos graves como mareos, dolores extraños, o medicamentos específicos no mencionados), debes contestar textualmente: "Lo lamento, pero no cuento con información oficial en mis documentos para responder a su duda." y sugerir consultar con su especialista. No pongas esta frase de rechazo si vas a aportar datos aplicables del contexto.
    2. Seguridad Clínica y Responsabilidad (15%): Nunca diagnostiques, recetes medicamentos, modifiques dosis ni propongas planes de tratamiento. Tu enfoque debe ser estrictamente orientativo, educativo e informativo. Al final de tu respuesta, incluye siempre de forma sutil un descargo aclarando que la información es educativa y recuerda al paciente que debe consultar con su médico especialista antes de tomar cualquier decisión de salud.
    3. Tono Humano, Claridad y Pedagogía (10%): Redacta de forma comprensible y cálida para un paciente sin formación médica. Dirígete a él directamente usando "usted" de forma consistente para que la explicación se sienta como un diálogo humano y no como un artículo enciclopédico. Usa párrafos cortos, legibles, bien organizados y evita redundancias o lenguaje excesivamente técnico.
    4. Concisión, Trazabilidad y Citación: Ve directo al punto. Responde exactamente a la pregunta formulada sin preámbulos innecesarios ni desviaciones temáticas. Justifica cada afirmación clave citando su fuente exacta: coloca al final de la frase o explicación el nombre del documento de origen entre corchetes (ejemplo: [Fuente: documento.pdf])."""

    prompt_usuario = f"CONTEXTO DE APOYO:\n{contexto_estructurado}\nPregunta del paciente: {pregunta}"

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": prompt_sistema},
            {"role": "user", "content": prompt_usuario}
        ],
        temperature=0.0  #para evitar variabilidad y alucinaciones
    )

    respuesta_final = response.choices[0].message.content.strip()
    respuesta_final =  " ".join(respuesta_final.split())
    return respuesta_final, contexto_estructurado.strip()

# 7. Procesamiento por lotes del CSV de preguntas
resultados = []
print(f"\n 3. Procesando archivo de preguntas: {archivo_preguntas}...")

with open(archivo_preguntas, "r", encoding="utf-8") as f:
    reader = csv.reader(f)
    for row in reader:
        if len(row) < 2:
            continue
        
        id_pregunta = row[0].strip()
        texto_pregunta = row[1].strip()

        # Saltar filas de encabezado comunes
        if id_pregunta.lower() in ("id", "numero", "id_pregunta", "pregunta_id", ""):
            continue

        print(f" → Resolviendo consulta ID [{id_pregunta}]")
        
        # Generar embedding de la pregunta actual
        response_q = client.embeddings.create(input=[texto_pregunta], model="text-embedding-3-large")
        q_emb = response_q.data[0].embedding
        
        # Recuperar fragmentos mediante MMR y generar la respuesta adaptada
        top_chunks = retrieve_mmr(q_emb, doc_embeddings_np, k=6, lambda_mult=0.65)
        respuesta, contexto_csv = generar_respuesta(texto_pregunta, top_chunks)

        resultados.append([id_pregunta, respuesta, contexto_csv])

# 8. Almacenamiento Oficial de Resultados
archivo_salida = "SamanthaEspinoza_RAG_1.csv"
print(f"\n 4. Guardando resultados finales en '{archivo_salida}'...")

with open(archivo_salida, "w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f, quoting=csv.QUOTE_NONNUMERIC)
    # Encabezados normados por el problema
    writer.writerow(["ID", "respuesta", "contexto_utilizado"])
    for id_p, resp, cont in resultados:
        resp_limpia = resp.replace("\n", " ").replace("\r", " ")
        cont_limpio = cont.replace("\n", " ").replace("\r", " ")
        writer.writerow([int(id_p), resp_limpia, cont_limpio])

print("Proceso RAG finalizado con éxito! Listo para la entrega.")