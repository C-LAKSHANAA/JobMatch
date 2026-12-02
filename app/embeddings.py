from functools import lru_cache
from typing import Any


EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


@lru_cache(maxsize=1)
def get_embedding_model() -> Any:
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=EMBEDDING_MODEL)


def embed_query(query: str) -> list[float]:
    embeddings = iter(get_embedding_model().embed([query], batch_size=1))
    try:
        return [float(value) for value in next(embeddings)]
    except StopIteration as exc:
        raise RuntimeError("Embedding model returned no query vector") from exc
