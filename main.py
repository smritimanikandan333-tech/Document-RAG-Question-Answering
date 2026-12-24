
import os
import numpy as np
import faiss
from pathlib import Path
from getpass import getpass
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai.types import HttpOptions

# 1. Load the document
folder = Path(__file__).parent
document_path = folder / "python_notes.txt"

document = document_path.read_text(encoding="utf-8")

# 2. Split the document into chunks
chunk_size = 200
overlap = 40
chunks = []

for i in range(0, len(document), chunk_size - overlap):
    chunks.append(document[i:i + chunk_size])

# 3. Convert chunks into embeddings
print("Loading embedding model...")
model = SentenceTransformer("model")

embeddings = model.encode(chunks)
embeddings = np.array(embeddings).astype("float32")

# 4. Create FAISS search index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# 5. Connect to Gemini
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    api_key = getpass("Enter your Gemini API key: ")

client = genai.Client(
    api_key=api_key,
    http_options=HttpOptions(timeout=60000, api_version="v1beta")
)

# 6. Retrieve relevant document chunks
def retrieve_documents(question, top_k=2, threshold=1.0):
    question_embedding = model.encode([question])
    question_embedding = np.array(question_embedding).astype("float32")

    distances, indices = index.search(question_embedding, top_k)

    results = []

    for distance, i in zip(distances[0], indices[0]):
        if i != -1 and distance <= threshold:
            results.append((chunks[i], i + 1))

    return results

# 7. Generate an answer using Gemini
def generate_answer(question, retrieved_passages):
    if not retrieved_passages:
        return "The answer is not available in the provided documents."

    context = "\n".join(
        passage for passage, chunk_number in retrieved_passages
    )

    prompt = f"""
    Answer using ONLY the information in the context below.

    Context:
    {context}

    Question:
    {question}

    If the answer is not clearly available in the context,
    reply exactly:
    The answer is not available in the provided documents.
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text

# 8. Ask questions
print("\nDocument RAG Question Answering System")
print("Type 'exit' to stop.")

while True:
    question = input("\nEnter your question: ")

    if question.lower() == "exit":
        print("Thank you!")
        break

    retrieved = retrieve_documents(question)

    print("\nRetrieved passages:")

    if retrieved:
        for passage, chunk_number in retrieved:
            print(f"\nSource: python_notes.txt | Chunk {chunk_number}")
            print(passage)
    else:
        print("No relevant passages found.")

    print("\nGenerating answer...")
    answer = generate_answer(question, retrieved)

    print("\nAnswer:")
    print(answer)
