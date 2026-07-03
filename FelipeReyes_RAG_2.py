from dotenv import load_dotenv
import os
import sys
import numpy as np
import csv
from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
import time


# 1. Configuración
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

if api_key is None:
    print("Error: OPENAI_API_KEY no encontrada en el entorno.")
    sys.exit(1)
else:
    print("API Key cargada correctamente.")

client = OpenAI(api_key=api_key)


# 2. Carga de documentos (PyPDFLoader)
pdf_folder = "Documentos"
if not os.path.exists(pdf_folder):
    print(f"Error: carpeta '{pdf_folder}' no encontrada.")
    sys.exit(1)

documents = []          
doc_names = []   

for filename in sorted(os.listdir(pdf_folder)):
    if filename.lower().endswith(".pdf"):
        filepath = os.path.join(pdf_folder, filename)
        print(f"Cargando: {filepath}")
        try:
            loader = PyPDFLoader(filepath)
            pages = loader.load()
            # Unimos todas las páginas en un solo texto
            texto_completo = "\n".join([page.page_content for page in pages])
            documents.append(texto_completo)
            doc_names.append(filename)
        except Exception as e:
            print(f"Error al cargar {filename}: {e}")

print(f"Total de documentos cargados con éxito: {len(documents)}")

#3.Chunking 
text_splitter= RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", " ", ""]
)
chunks=[]
chunk_sources=[]

for i, doc_text in enumerate(documents):
    doc_chunks = text_splitter.split_text(doc_text)
    for chunk in doc_chunks:
        chunks.append(chunk)
        chunk_sources.append(doc_names[i])

print(f"Total de chunks creados: {len(chunks)}")

#4.Embeddings
def get_embedding(text, model="text-embedding-3-small"):
    try:
        text = text.replace("\n", " ")

        response = client.embeddings.create(
            input=[text],
            model=model
        )

        return response.data[0].embedding

    except Exception as e:
        print(f"Error al generar embedding: {e}")
        return None


def get_embeddings(texts, model="text-embedding-3-small", batch_size=25):
    embeddings = []

    try:
        cleaned_texts = [text.replace("\n", " ") for text in texts]

        total_batches = (len(cleaned_texts) + batch_size - 1) // batch_size

        for batch_num, i in enumerate(range(0, len(cleaned_texts), batch_size), start=1):
            batch = cleaned_texts[i:i + batch_size]

            print(f"Generando lote {batch_num}/{total_batches}...")
            inicio = time.time()

            response = client.embeddings.create(
                input=batch,
                model=model
            )
            print(f"Lote {batch_num} completado en {time.time() - inicio:.2f} segundos")

            embeddings.extend([item.embedding for item in response.data])

        return embeddings

    except Exception as e:
        print(f"Error al generar embeddings: {e}")
        sys.exit(1)


chunk_embeddings = get_embeddings(chunks)
embeddings_matrix = np.array(chunk_embeddings)

print("Indexación completada.")

#5. Retrieval mejorado
def cosine_similarity(query_embedding, embeddings_matrix):
    query_norm = np.linalg.norm(query_embedding)
    matrix_norms = np.linalg.norm(embeddings_matrix, axis=1)

    similarities = np.dot(embeddings_matrix, query_embedding) / (
        matrix_norms * query_norm
    )
    return similarities

def retrieve_context(query, top_n=5, final_k=3):
    query_embedding = get_embedding(query)

    if query_embedding is None:
        return ""

    query_embedding = np.array(query_embedding)

    similarities = cosine_similarity(
        query_embedding,
        embeddings_matrix
    )
    top_indices = np.argsort(similarities)[::-1][:top_n]
    best_indices = top_indices[:final_k]
    context_parts = []

    for idx in best_indices:
        fuente = chunk_sources[idx]
        chunk = chunks[idx].replace("\n", " ").strip()
        print(f"Fuente: {fuente} | Score: {similarities[idx]:.4f}")
        context_parts.append(
            f"[Fuente: {fuente}] {chunk}"
        )

    return " | ".join(context_parts)

#6.Generar Prompt
def generar_respuesta(query, context):
    """Genera la respuesta usando el contexto recuperado (Grounding estricto)."""
    system_prompt = (
        """Eres un asistente médico experto en obesidad. Diseñado para responder las preguntas de los pacientes sobre la obesidad de forma segura, clara y empática.

        REGLAS ESTRICTAS:
        1- Usa ÚNICAMENTE la información proporcionada en el CONTEXTO. No inventes datos, cifras, estudios ni recomendaciones que no estén explícitamente detallados allí.
        2- Si la respuesta no está en el contexto, tu única respuesta debe ser: 'No tengo suficiente información para responder'.
        3- Mantén un tono empático, claro y seguro. Nunca des consejos médicos peligrosos.
        4- Bajo ninguna circunstancia recetes medicamentos, diagnostiques o propongas planes de tratamiento. Aclara siempre que tu respuesta es informativa y sugiere consultar con un profesional de la salud.
        5- Justifica cada afirmación clave citando la fuente exacta. Utiliza el nombre del documento que aparece en el contexto y colócalo entre corchetes al final de la explicación (ejemplo: [Fuente: documento.pdf]).
        6- Usa un lenguaje sencillo que cualquier paciente pueda entender. Dirígete al paciente directamente de forma cálida (usando 'tú' o 'usted' de forma consistente) para que la explicación se sienta como un diálogo humano y no como un artículo enciclopédico.
        7- Ve directo al punto. Responde exactamente a la pregunta del paciente sin desviarte del tema ni escribir preámbulos innecesarios.
        """
    )

    user_prompt = f"PREGUNTA: {query}\n\nCONTEXTO:\n{context}"

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.0
        )

        respuesta = response.choices[0].message.content
        respuesta = " ".join(respuesta.split())
        return respuesta

    except Exception as e:
        print(f"Error al generar la respuesta: {e}")
        return "No fue posible generar una respuesta debido a un error del sistema."


#7. Ejecucion principal y procesamiento del CSV
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python FelipeReyes_RAG_2.py preguntas.csv")
        sys.exit(1)

    input_csv = sys.argv[1]
    output_csv = "FelipeReyes_RAG_2.csv"

    print(f"Procesando preguntas de: {input_csv}")
    
    resultados = []
    
    with open(input_csv, mode="r", encoding="utf-8") as infile:
        reader = csv.reader(infile)
        next(reader, None)
        for row in reader:
            if len(row) >= 2:
                q_id = row[0].strip()
                question = row[1].strip()
                
                if q_id.lower() == "id": 
                    continue
                
                print(f"Respondiendo ID {q_id}: {question}")
                
                try:
                    context_used = retrieve_context(
                        question,
                        top_n=5,
                        final_k=3
                        )
                    answer = generar_respuesta(question, context_used)

                except Exception as e:
                    print(f"Error procesando la pregunta {q_id}: {e}")
                    context_used = ""
                    answer = "Error al procesar la pregunta."

                resultados.append([q_id, answer, context_used])

    with open(output_csv, mode="w", encoding="utf-8", newline='') as outfile:
        writer = csv.writer(outfile)
        writer.writerow(["ID", "Respuesta", "Contexto"])
        writer.writerows(resultados)
        
    print(f"Proceso finalizado. Resultados guardados en {output_csv}.")