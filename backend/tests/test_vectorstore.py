import numpy as np

from vectorstore import VectorStore


def test_add_and_search():
    store = VectorStore(dimension=3)

    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0]
    ], dtype="float32")

    store.add_documents(
        ["First document", "Second document"],
        embeddings
    )

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=1
    )

    assert results == ["First document"]


def test_empty_search():
    store = VectorStore(dimension=3)

    assert store.search(
        np.array([1.0, 0.0, 0.0])
    ) == []
