from embeddings import generate_embeddings
from vectorstore import VectorStore
from utils import chunk_text
from config import VECTOR_DIMENSION, TOP_K


class RAGPipeline:
    def __init__(self):
        self.vector_store = VectorStore(dimension=VECTOR_DIMENSION)

    def ingest_text(self, text):
        chunks = chunk_text(text)

        if not chunks:
            return 0

        embeddings = generate_embeddings(chunks)
        self.vector_store.add_documents(chunks, embeddings)

        return len(chunks)

    def retrieve(self, query):
        query_embedding = generate_embeddings([query])[0]

        results = self.vector_store.search(
            query_embedding,
            top_k=TOP_K
        )

        return results
