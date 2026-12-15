import hashlib
from pathlib import Path

import numpy as np

from app.chunking import Chunk

MODEL_NAME = "intfloat/multilingual-e5-base"
CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"  # the project's .cache, wherever the server starts


class Retriever:
    """Embeds the chunks once and finds the ones closest to a question."""

    def __init__(self, chunks: list[Chunk], model=None, model_name: str = MODEL_NAME, cache_dir: Path = CACHE_DIR):
        if not chunks:
            raise ValueError("No chunks to search: is the documents folder empty?")
        if model is None:
            # Imported here because it pulls in torch, which takes seconds; tests pass a fake model instead
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(model_name)
        self.chunks = chunks
        self.model = model
        self.vectors = self._load_or_embed(model_name, cache_dir)

    def _load_or_embed(self, model_name: str, cache_dir: Path) -> np.ndarray:
        # The key covers the model and the exact text embedded, so any change makes a new cache file
        passages = [f"passage: {chunk.embedding_text}" for chunk in self.chunks]
        key = hashlib.sha256("\n".join([model_name, *passages]).encode()).hexdigest()[:16]
        path = cache_dir / f"embeddings_{key}.npy"
        if path.exists():
            return np.load(path)

        vectors = self.model.encode(passages, normalize_embeddings=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
        return vectors

    def search(self, question: str, k: int = 5) -> list[tuple[Chunk, float]]:
        """Return the k chunks most similar to the question, best first, with their scores."""
        query = self.model.encode(f"query: {question}", normalize_embeddings=True)
        scores = self.vectors @ query
        best = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in best]

    def search_any(self, questions: list[str], k: int = 5) -> list[tuple[Chunk, float]]:
        """Search with several versions of one question; each chunk keeps its best score.

        Used with the question and its translation, so a passage in either language can rank high.
        """
        best: dict[int, tuple[Chunk, float]] = {}
        for question in questions:
            for chunk, score in self.search(question, k):  # a chunk outside every top k can't make the merged top k
                if id(chunk) not in best or score > best[id(chunk)][1]:
                    best[id(chunk)] = (chunk, score)
        return sorted(best.values(), key=lambda pair: -pair[1])[:k]
