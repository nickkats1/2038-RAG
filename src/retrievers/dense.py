from collections.abc import Callable

import faiss
import numpy as np

from src.embeddings import DEFAULT_BI_ENCODER, embed_texts


class DenseRetriever:
    def __init__(
        self,
        model_name: str = DEFAULT_BI_ENCODER,
        embed: Callable[[list[str], str], np.ndarray] = embed_texts,
    ) -> None:
        self.model_name = model_name
        self.embed = embed
        self.index: faiss.Index | None = None

    def create_index(self, texts: list[str]) -> None:
        embeddings = self.embed(texts, self.model_name)
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        if self.index is None:
            raise RuntimeError("Call create_index() before search().")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        result_count = min(top_k, self.index.ntotal)
        if result_count == 0:
            return []

        query_vector = self.embed([query], self.model_name)
        scores, positions = self.index.search(query_vector, result_count)
        return [
            (int(position), float(score))
            for position, score in zip(positions[0], scores[0])
        ]
