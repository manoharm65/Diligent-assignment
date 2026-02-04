from __future__ import annotations

from functools import lru_cache
from typing import Iterable

from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=1)
def _get_model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def embed_texts(model_name: str, texts: list[str]) -> list[list[float]]:
    model = _get_model(model_name)
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return [v.tolist() for v in vectors]


def embedding_dimension(model_name: str) -> int:
    model = _get_model(model_name)
    dim = model.get_sentence_embedding_dimension()
    if not isinstance(dim, int) or dim <= 0:
        raise RuntimeError("Could not determine embedding dimension")
    return dim
