"""
vector_store.py
---------------
Persistent ChromaDB vector store management for Task 4: RAG Assistant.

What ChromaDB stores:
- Document text chunks (`page_content`)
- Corresponding numerical embedding vectors
- Chunk metadata (`source`, `title`, `chunk_index`, `chunk_id`, `chunk_length`)

Using `persist_directory="./vector_db"` ensures indexed embeddings survive
restarts so we do NOT have to re-embed every document on every user question.
"""

from pathlib import Path
from typing import Any, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document


DEFAULT_VECTOR_DB_DIR = Path(__file__).resolve().parent.parent / "vector_db"
DEFAULT_COLLECTION_NAME = "maintenance_documents"


class VectorStoreManager:
    """Creates, loads, rebuilds, and queries the persistent ChromaDB collection."""

    def __init__(
        self,
        embedding_function: Any,
        persist_directory: Optional[Path | str] = None,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        self.persist_directory = Path(persist_directory) if persist_directory else DEFAULT_VECTOR_DB_DIR
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding_function = embedding_function
        self._store: Optional[Chroma] = None

    def get_store(self) -> Chroma:
        """Return the active LangChain Chroma instance (creating it if needed)."""
        if self._store is None:
            self._store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embedding_function,
                persist_directory=str(self.persist_directory),
                collection_metadata={"hnsw:space": "cosine"},
            )
        return self._store

    def get_document_count(self) -> int:
        """Return the number of chunks currently stored in the Chroma collection."""
        store = self.get_store()
        try:
            return int(store._collection.count())
        except Exception as exc:
            raise RuntimeError(f"Failed to read ChromaDB collection count: {exc}") from exc

    def reset_collection(self) -> None:
        """Delete the existing collection contents so it can be cleanly rebuilt."""
        store = self.get_store()
        try:
            store.delete_collection()
        except Exception:
            # Collection may not exist yet — safe to ignore
            pass
        # Force re-initialization on next get_store()
        self._store = None

    def add_chunks(self, chunks: list[Document], force_rebuild: bool = False) -> int:
        """
        Store document chunks and embeddings in ChromaDB with deterministic IDs.

        Args:
            chunks: Output list from `split_documents()`.
            force_rebuild: If True, clears existing chunks before re-indexing.

        Returns:
            Total number of chunks stored in the collection after the operation.
        """
        if not chunks:
            raise ValueError("Cannot index an empty list of document chunks.")

        if force_rebuild:
            self.reset_collection()

        store = self.get_store()
        ids = [
            str(chunk.metadata.get("chunk_id") or f"chunk_{idx}")
            for idx, chunk in enumerate(chunks)
        ]

        try:
            store.add_documents(documents=chunks, ids=ids)
        except Exception as exc:
            raise RuntimeError(f"Failed to add chunks to ChromaDB: {exc}") from exc

        return self.get_document_count()

    def get_all_sources(self) -> list[str]:
        """Return sorted unique source document names stored in the collection."""
        store = self.get_store()
        try:
            data = store.get(include=["metadatas"])
            metadatas = data.get("metadatas") or []
            sources = {
                str(meta.get("source"))
                for meta in metadatas
                if meta and meta.get("source")
            }
            return sorted(sources)
        except Exception:
            return []
