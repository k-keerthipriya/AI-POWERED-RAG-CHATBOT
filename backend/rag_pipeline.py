from embeddings import generate_embeddings
from vectorstore import VectorStore
from utils import chunk_text

from config import (
    VECTOR_DIMENSION,
    TOP_K,
    VECTOR_STORE_DIR
)


class RAGPipeline:

    def __init__(self):

        self.vector_store = VectorStore(
            dimension=VECTOR_DIMENSION
        )

        self.vector_store.load(VECTOR_STORE_DIR)

    def ingest_text(self, text):

        chunks = chunk_text(text)

        if not chunks:
            return 0

        embeddings = generate_embeddings(chunks)

        self.vector_store.add_documents(
            chunks, embeddings
        )

        self.vector_store.save(VECTOR_STORE_DIR)

        return len(chunks)

    def retrieve(self, query):

        if not query or not query.strip():
            return []

        query_embedding = generate_embeddings([query])[0]

        return self.vector_store.search(
            query_embedding,
            top_k=TOP_K
        )


