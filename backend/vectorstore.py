import faiss
import numpy as np

from pathlib import Path


class VectorStore:

    def __init__(self, dimension=384):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.documents = []

    def add_documents(self, documents, embeddings):

        embeddings = np.asarray(
            embeddings, dtype="float32"
        )

        if len(documents) == 0:
            return

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array")

        if len(documents) != len(embeddings):
            raise ValueError("Document and embedding counts differ")

        if embeddings.shape[1] != self.dimension:
            raise ValueError("Embedding dimension mismatch")

        # Normalize vectors for cosine similarity
        faiss.normalize_L2(embeddings)

        self.index.add(embeddings)
        self.documents.extend(documents)

    def search(self, query_embedding, top_k=3, threshold=0.25):

        if self.index.ntotal == 0:
            return []

        query_embedding = np.asarray(
            [query_embedding], dtype="float32"
        )

        if query_embedding.shape[1] != self.dimension:
            raise ValueError("Query embedding dimension mismatch")

        # Normalize query vector
        faiss.normalize_L2(query_embedding)

        k = min(top_k * 3, self.index.ntotal)

        scores, indices = self.index.search(
            query_embedding, k
        )

        results = []
        seen = set()

        for score, idx in zip(scores[0], indices[0]):

            if idx == -1:
                continue

            if float(score) < threshold:
                continue

            document = self.documents[idx]
            normalized_text = " ".join(document.lower().split())

            # Remove exact duplicate chunks
            if normalized_text in seen:
                continue

            seen.add(normalized_text)
            results.append(document)

            if len(results) >= top_k:
                break

        return results

    def save(self, folder):

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)

        faiss.write_index(
            self.index,
            str(folder / "faiss.index")
        )

        np.save(
            folder / "documents.npy",
            np.array(self.documents, dtype=object),
            allow_pickle=True
        )

    def load(self, folder):

        folder = Path(folder)

        index_path = folder / "faiss.index"
        documents_path = folder / "documents.npy"

        if not index_path.exists() or not documents_path.exists():
            return

        index = faiss.read_index(str(index_path))

        documents = np.load(
            documents_path,
            allow_pickle=True
        ).tolist()

        if index.d != self.dimension:
            raise ValueError("Saved index dimension mismatch")

        if index.ntotal != len(documents):
            raise ValueError("Index and document count mismatch")

        self.index = index
        self.documents = documents

