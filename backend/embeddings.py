from sentence_transformers import SentenceTransformer

# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

def generate_embeddings(texts):
    embeddings = model.encode(texts)
    return embeddings

if __name__ == "__main__":
    documents = [
        "Retrieval Augmented Generation uses external documents.",
        "FastAPI is a Python framework for building APIs.",
        "FAISS helps perform similarity searches."
    ]

    embeddings = generate_embeddings(documents)

    print("Generated embeddings:")
    print(embeddings)
    print("Embedding shape:", embeddings.shape)
