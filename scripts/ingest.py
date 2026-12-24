import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from embeddings import model, generate_embeddings
from utils import chunk_text
from vectorstore import VectorStore

# Initialize vector store
vector_store = VectorStore(dimension=384)

def ingest_document(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read()

    # Split document into chunks
    chunks = chunk_text(text)

    # Generate embeddings
    embeddings = generate_embeddings(chunks)

    # Store chunks and embeddings
    vector_store.add_documents(chunks, embeddings)

    print(f"Successfully ingested: {file_path}")
    print(f"Total chunks: {len(chunks)}")


if __name__ == "__main__":
    document_path = "sample.txt"

    if os.path.exists(document_path):
        ingest_document(document_path)
    else:
        print("Document not found:", document_path)
