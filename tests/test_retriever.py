import numpy as np
import pytest

from app.chunking import Chunk
from app.retriever import Retriever

CHUNKS = [
    Chunk("a.md", "Shipping", "Standard delivery costs 25 NIS."),
    Chunk("b.md", "Returns", "A refund is paid within 14 days."),
    Chunk("c.md", "Care", "Dry your tent before storing it."),
]
WORDS = ["delivery", "refund", "tent"]


class FakeModel:
    """Stands in for e5, so tests run without the 1 GB model.

    It turns text into one number per keyword, and records everything it is asked to encode.
    """

    def __init__(self):
        self.calls = []

    def encode(self, texts, normalize_embeddings=True):
        self.calls.append(texts)

        def vector(text):
            v = np.array([text.lower().count(w) for w in WORDS], dtype=float) + 0.01
            return v / np.linalg.norm(v)

        return np.array([vector(t) for t in texts]) if isinstance(texts, list) else vector(texts)


@pytest.fixture
def model():
    return FakeModel()


def test_search_returns_best_first_and_at_most_k(model, tmp_path):
    retriever = Retriever(CHUNKS, model=model, cache_dir=tmp_path)

    results = retriever.search("How much does delivery cost?", k=2)

    assert len(results) == 2
    assert results[0][0].document == "a.md"
    assert results[0][1] >= results[1][1]


def test_e5_labels_are_added(model, tmp_path):
    retriever = Retriever(CHUNKS, model=model, cache_dir=tmp_path)
    retriever.search("Can I get a refund?")

    chunk_texts, question = model.calls
    assert all(t.startswith("passage: ") for t in chunk_texts)
    assert chunk_texts[0] == "passage: Shipping\nStandard delivery costs 25 NIS."
    assert question == "query: Can I get a refund?"


def test_second_start_loads_from_cache(model, tmp_path):
    first = Retriever(CHUNKS, model=model, cache_dir=tmp_path)
    second = Retriever(CHUNKS, model=model, cache_dir=tmp_path)

    assert len(model.calls) == 1  # the chunks were embedded only once
    assert len(list(tmp_path.glob("*.npy"))) == 1
    assert np.array_equal(first.vectors, second.vectors)


def test_changed_chunk_makes_a_new_cache(model, tmp_path):
    Retriever(CHUNKS, model=model, cache_dir=tmp_path)
    edited = [*CHUNKS[:2], Chunk("c.md", "Care", "Dry your tent before packing it.")]
    Retriever(edited, model=model, cache_dir=tmp_path)

    assert len(model.calls) == 2  # the edit forced a fresh embedding
    assert len(list(tmp_path.glob("*.npy"))) == 2


def test_no_chunks_is_rejected(model, tmp_path):
    with pytest.raises(ValueError):
        Retriever([], model=model, cache_dir=tmp_path)


def test_search_any_keeps_each_chunks_best_score(model, tmp_path):
    retriever = Retriever(CHUNKS, model=model, cache_dir=tmp_path)

    results = retriever.search_any(["How much does delivery cost?", "Can I get a refund?"], k=3)

    documents = [chunk.document for chunk, _ in results]
    assert sorted(documents[:2]) == ["a.md", "b.md"]  # each question's best match makes the top
    assert len(documents) == len(set(documents)) == 3  # no chunk listed twice
    assert [s for _, s in results] == sorted((s for _, s in results), reverse=True)
