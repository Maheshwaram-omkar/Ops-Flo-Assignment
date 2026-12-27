"""
embeddings.py
-------------
Local embedding model wrapper for Task 4: RAG Assistant.

Why Sentence Transformers (`all-MiniLM-L6-v2`)?
- Runs completely locally — no API key or per-token embedding cost.
- Fast, lightweight (384-dimensional vectors), and widely used in RAG demos.
- Important rule: The EXACT SAME embedding model must be used both when
  indexing document chunks and when embedding user questions at query time.
"""

from functools import lru_cache
import os
from typing import Optional

from langchain_core.embeddings import Embeddings


DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class SentenceTransformerEmbeddings(Embeddings):
    """
    Minimal LangChain-compatible wrapper around `sentence_transformers.SentenceTransformer`.

    Implementing `embed_documents` and `embed_query` allows us to plug Sentence
    Transformers directly into ChromaDB via `langchain_chroma.Chroma`.
    """

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. "
                "Run: pip install sentence-transformers"
            ) from exc

        # Load the model once on initialization
        self._model = SentenceTransformer(self.model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Convert a batch of document chunk strings into normalized float vectors."""
        if not texts:
            return []
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,  # Makes cosine similarity crisp & accurate
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        """Convert a single user question into a normalized float vector."""
        vector = self._model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()


@lru_cache(maxsize=2)
def get_embedding_model(model_name: Optional[str] = None) -> SentenceTransformerEmbeddings:
    """
    Return a cached SentenceTransformerEmbeddings instance so the model is
    loaded only once per Python process (crucial for fast Streamlit reruns).
    """
    resolved_name = model_name or os.getenv("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
    return SentenceTransformerEmbeddings(model_name=resolved_name)
