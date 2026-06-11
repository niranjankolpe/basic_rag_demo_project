from pypdf import PdfReader
from google import genai
import chromadb
import os
from dotenv import load_dotenv

# Config
load_dotenv()
API_KEY = os.getenv("API_KEY")
PDF_PATH = "document.pdf"

client = genai.Client(api_key=API_KEY)

# STEP 1: Read PDF and extract text
def load_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

# STEP 2: Split text into small chunks
def split_into_chunks(text, chunk_size=500):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i : i + chunk_size])
        chunks.append(chunk)
    return chunks

# STEP 3: Embed a piece of text using Gemini
def embed_text(text):
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    return response.embeddings[0].values

# STEP 4: Store all chunks in ChromaDB
def build_vector_store(chunks):
    chroma_client = chromadb.Client()
    collection = chroma_client.create_collection(name="rag_docs")

    print("Embedding chunks... (this may take a moment)")
    for i, chunk in enumerate(chunks):
        embedding = embed_text(chunk)
        collection.add(
            ids=[str(i)],
            embeddings=[embedding],
            documents=[chunk],
        )
        print(f"  Stored chunk {i + 1}/{len(chunks)}")

    return collection

# STEP 5: Find the most relevant chunks for a question
def retrieve(collection, question, top_k=3):
    question_embedding = embed_text(question)
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k,
    )
    return results["documents"][0]  # list of top matching chunks

# STEP 6: Ask Gemini with the retrieved context
def ask_gemini(question, context_chunks):
    context = "\n\n".join(context_chunks)
    prompt = f"""Use the context below to answer the question.
If the answer is not in the context, say "I don't know."

Context:
{context}

Question: {question}
"""
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return response.text

# Driver code
if __name__ == "__main__":
    # Load and chunk the PDF
    print("Loading PDF...")
    text = load_pdf(PDF_PATH)
    chunks = split_into_chunks(text)
    print(f"Split into {len(chunks)} chunks.")

    # Build vector store
    collection = build_vector_store(chunks)
    print("Vector store ready!\n")

    # Chat loop
    print("Ask questions about your PDF. Type 'exit' to quit.\n")
    while True:
        question = input("You: ")
        if question.lower() == "exit":
            break

        relevant_chunks = retrieve(collection, question)
        answer = ask_gemini(question, relevant_chunks)
        print(f"\nBot: {answer}\n")
