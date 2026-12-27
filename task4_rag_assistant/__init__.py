"""Task 4: Retrieval-Based AI Assistant (RAG Basics)."""

from .document_loader import DEFAULT_DOCUMENTS_DIR, load_documents
from .chunking import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, split_documents
from .embeddings import DEFAULT_EMBEDDING_MODEL, SentenceTransformerEmbeddings, get_embedding_model
from .vector_store import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_VECTOR_DB_DIR,
    VectorStoreManager,
)
from .retriever import DEFAULT_MIN_SIMILARITY, DEFAULT_TOP_K, MaintenanceRetriever
from .llm_handler import (
    DEFAULT_LOG_PATH,
    SYSTEM_INSTRUCTION,
    INSUFFICIENT_INFO_MESSAGE,
    RAGLLMError,
    MissingRAGAPIKeyError,
    format_context,
    generate_rag_answer,
    generate_grounded_preview,
    log_retrieval,
    load_retrieval_logs,
)

__all__ = [
    "DEFAULT_DOCUMENTS_DIR",
    "load_documents",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_CHUNK_OVERLAP",
    "split_documents",
    "DEFAULT_EMBEDDING_MODEL",
    "SentenceTransformerEmbeddings",
    "get_embedding_model",
    "DEFAULT_COLLECTION_NAME",
    "DEFAULT_VECTOR_DB_DIR",
    "VectorStoreManager",
    "DEFAULT_TOP_K",
    "DEFAULT_MIN_SIMILARITY",
    "MaintenanceRetriever",
    "DEFAULT_LOG_PATH",
    "SYSTEM_INSTRUCTION",
    "INSUFFICIENT_INFO_MESSAGE",
    "RAGLLMError",
    "MissingRAGAPIKeyError",
    "format_context",
    "generate_rag_answer",
    "generate_grounded_preview",
    "log_retrieval",
    "load_retrieval_logs",
]
