import faiss
import numpy as np
import os


class VectorStore:
    def __init__(self, dimension=384):
        self.dimension = dimension
        self.index = faiss.IndexFlatL2(dimension)
        self.documents = []

    def add_documents(self, documents, embeddings):
        embeddings = np.asarray(
            embeddings, dtype="float32"
        )

        if len(documents) != len(embeddings):
            raise ValueError("Documents and embeddings count must match")

        if embeddings.shape[1] != self.dimension:
            raise ValueError("Embedding dimension mismatch")

        self.index.add(embeddings)
        self.documents.extend(documents)

    def search(self, query_embedding, top_k=3):
        if self.index.ntotal == 0:
            return []

        query_embedding = np.asarray(
            [query_embedding], dtype="float32"
        )

        k = min(top_k, self.index.ntotal)

        distances, indices = self.index.search(query_embedding, k)

        results = []

        for idx in indices[0]:
            if idx != -1:
                results.append(self.documents[idx])

        return results

    def save(self, folder="vector_data"):
        os.makedirs(folder, exist_ok=True)

        faiss.write_index(
            self.index,
            os.path.join(folder, "faiss.index")
        )

        np.save(
            os.path.join(folder, "documents.npy"),
            np.array(self.documents, dtype=object),
            allow_pickle=True
        )

    def load(self, folder="vector_data"):
        index_path = os.path.join(folder, "faiss.index")
        documents_path = os.path.join(folder, "documents.npy")

        if os.path.exists(index_path) and os.path.exists(documents_path):
            self.index = faiss.read_index(index_path)

            self.documents = np.load(
                documents_path,
                allow_pickle=True
            ).tolist()

            if self.index.d != self.dimension:
                raise ValueError("Saved index dimension mismatch")

            if self.index.ntotal != len(self.documents):
                raise ValueError("Index and document count mismatch")
