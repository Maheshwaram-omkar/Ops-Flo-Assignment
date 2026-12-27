"""
retriever.py
------------
Semantic similarity search over ChromaDB for Task 4: RAG Assistant.

Retrieves the top `k` (default 3) most relevant chunks for a user question
along with source metadata and normalized similarity scores.
"""

from typing import Any

from .vector_store import VectorStoreManager


DEFAULT_TOP_K = 3
# Cosine similarity below this threshold typically indicates an unrelated question
DEFAULT_MIN_SIMILARITY = 0.25


def distance_to_similarity(distance: float) -> float:
    """
    Convert Chroma cosine distance into an intuitive similarity score in [0, 1].
    For cosine space: distance = 1 - cosine_similarity, so:
        distance 0.0 -> similarity 1.0 (exact match)
        distance 1.0 -> similarity 0.0 (orthogonal / unrelated)
    """
    return round(max(0.0, min(1.0, 1.0 - float(distance))), 4)


class MaintenanceRetriever:
    """Retrieves top-k relevant maintenance chunks with similarity scores."""

    def __init__(
        self,
        vector_store_manager: VectorStoreManager,
        top_k: int = DEFAULT_TOP_K,
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        self.vector_store_manager = vector_store_manager
        self.top_k = top_k
        self.min_similarity = min_similarity

    def retrieve(self, query: str) -> list[dict[str, Any]]:
        """
        Embed the user query and return the top-k matching chunks from ChromaDB.

        Returns a list of dicts, each containing:
            - rank (1-indexed)
            - chunk_text
            - source
            - title
            - chunk_id
            - chunk_index
            - distance
            - similarity_score
            - metadata
        """
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Query cannot be empty or whitespace only.")

        store = self.vector_store_manager.get_store()
        if self.vector_store_manager.get_document_count() == 0:
            raise RuntimeError(
                "The ChromaDB vector store is empty. Run document ingestion first."
            )

        try:
            results = store.similarity_search_with_score(cleaned_query, k=self.top_k)
        except Exception as exc:
            raise RuntimeError(f"Similarity search failed: {exc}") from exc

        formatted: list[dict[str, Any]] = []
        for rank, (doc, distance) in enumerate(results, start=1):
            metadata = dict(doc.metadata or {})
            similarity = distance_to_similarity(distance)
            formatted.append(
                {
                    "rank": rank,
                    "chunk_text": doc.page_content,
                    "source": str(metadata.get("source", "unknown_document")),
                    "title": str(metadata.get("title", metadata.get("source", "Unknown"))),
                    "chunk_id": str(metadata.get("chunk_id", f"chunk_{rank}")),
                    "chunk_index": metadata.get("chunk_index", rank - 1),
                    "distance": round(float(distance), 4),
                    "similarity_score": similarity,
                    "metadata": metadata,
                }
            )

        # Ensure results are ordered highest similarity first
        formatted.sort(key=lambda item: item["similarity_score"], reverse=True)
        for idx, item in enumerate(formatted, start=1):
            item["rank"] = idx

        return formatted

    def is_context_sufficient(self, retrieved_chunks: list[dict[str, Any]]) -> bool:
        """Return True if at least one retrieved chunk exceeds min_similarity."""
        if not retrieved_chunks:
            return False
        best_score = max(chunk["similarity_score"] for chunk in retrieved_chunks)
        return best_score >= self.min_similarity
