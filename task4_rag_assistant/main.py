"""
main.py
-------
Standalone CLI entry point and orchestrator for Task 4: RAG Assistant.

Usage examples (run from opsflo-ai-assignment/):
    python -m task4_rag_assistant.main --ingest
    python -m task4_rag_assistant.main --force-rebuild
    python -m task4_rag_assistant.main --question "How do I inspect a conveyor belt?"
    python -m task4_rag_assistant.main --question "Who invented the telephone?" --demo-no-llm
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Optional

from .chunking import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, split_documents
from .document_loader import DEFAULT_DOCUMENTS_DIR, load_documents
from .embeddings import get_embedding_model
from .llm_handler import (
    DEFAULT_LOG_PATH,
    MissingRAGAPIKeyError,
    RAGLLMError,
    generate_grounded_preview,
    generate_rag_answer,
    log_retrieval,
)
from .retriever import DEFAULT_MIN_SIMILARITY, DEFAULT_TOP_K, MaintenanceRetriever
from .vector_store import DEFAULT_VECTOR_DB_DIR, VectorStoreManager


def ensure_indexed(
    documents_dir: Optional[Path | str] = None,
    vector_db_dir: Optional[Path | str] = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    force_rebuild: bool = False,
    embedding_model: Optional[Any] = None,
) -> tuple[VectorStoreManager, int]:
    """
    Ensure documents are loaded, chunked, embedded, and stored in ChromaDB.
    Skips re-indexing if the persisted collection already contains chunks
    unless `force_rebuild=True`.
    """
    embedder = embedding_model if embedding_model is not None else get_embedding_model()
    manager = VectorStoreManager(
        embedding_function=embedder,
        persist_directory=vector_db_dir or DEFAULT_VECTOR_DB_DIR,
    )

    if force_rebuild or manager.get_document_count() == 0:
        docs = load_documents(documents_dir or DEFAULT_DOCUMENTS_DIR)
        chunks = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        count = manager.add_chunks(chunks, force_rebuild=force_rebuild)
        return manager, count

    return manager, manager.get_document_count()


def run_rag_pipeline(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    documents_dir: Optional[Path | str] = None,
    vector_db_dir: Optional[Path | str] = None,
    log_path: Optional[Path | str] = None,
    embedding_model: Optional[Any] = None,
    llm: Optional[Any] = None,
    offline_preview: bool = False,
    save_log: bool = True,
) -> dict[str, Any]:
    """Execute the full Stage 2 RAG workflow: retrieve -> answer -> log."""
    manager, indexed_count = ensure_indexed(
        documents_dir=documents_dir,
        vector_db_dir=vector_db_dir,
        embedding_model=embedding_model,
    )
    retriever = MaintenanceRetriever(
        vector_store_manager=manager,
        top_k=top_k,
        min_similarity=min_similarity,
    )

    retrieved_chunks = retriever.retrieve(query)
    context_sufficient = retriever.is_context_sufficient(retrieved_chunks)

    if offline_preview:
        answer = generate_grounded_preview(
            query=query,
            retrieved_chunks=retrieved_chunks,
            context_sufficient=context_sufficient,
        )
        mode = "offline_context_preview"
    else:
        answer = generate_rag_answer(
            query=query,
            retrieved_chunks=retrieved_chunks,
            context_sufficient=context_sufficient,
            llm=llm,
        )
        mode = "gemini_llm"

    if save_log:
        log_retrieval(
            user_query=query,
            retrieved_chunks=retrieved_chunks,
            generated_response=answer,
            log_path=log_path or DEFAULT_LOG_PATH,
            mode=mode,
            context_sufficient=context_sufficient,
        )

    return {
        "user_query": query.strip(),
        "answer": answer,
        "retrieved_chunks": retrieved_chunks,
        "context_sufficient": context_sufficient,
        "indexed_chunks": indexed_count,
        "mode": mode,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="OpsFlo Task 4 - Retrieval-Based AI Assistant (CLI)"
    )
    parser.add_argument("--question", type=str, help="Question to ask the RAG assistant.")
    parser.add_argument("--ingest", action="store_true", help="Ingest documents into ChromaDB if empty.")
    parser.add_argument("--force-rebuild", action="store_true", help="Rebuild ChromaDB index from scratch.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of chunks to retrieve.")
    parser.add_argument(
        "--demo-no-llm",
        action="store_true",
        help="Show top retrieved chunks + offline excerpt preview without calling Gemini.",
    )
    args = parser.parse_args()

    if args.ingest or args.force_rebuild:
        manager, count = ensure_indexed(force_rebuild=args.force_rebuild)
        sources = manager.get_all_sources()
        print(f"[INDEXED] {count} chunks stored in {manager.persist_directory}")
        print(f"[SOURCES] {', '.join(sources)}")
        if not args.question:
            return 0

    question = args.question
    if not question:
        question = input("Ask a maintenance question: ").strip()

    try:
        result = run_rag_pipeline(
            query=question,
            top_k=args.top_k,
            offline_preview=args.demo_no_llm,
        )
    except ValueError as exc:
        print(f"[INPUT ERROR] {exc}", file=sys.stderr)
        return 1
    except MissingRAGAPIKeyError as exc:
        print(f"[CONFIG ERROR] {exc}", file=sys.stderr)
        print("Tip: Re-run with --demo-no-llm to test retrieval & logging offline.", file=sys.stderr)
        return 1
    except RAGLLMError as exc:
        print(f"[RAG LLM ERROR] {exc}", file=sys.stderr)
        return 1

    print("\n=== Generated Answer ===")
    print(result["answer"])
    print(f"\n=== Retrieved Chunks (Top {len(result['retrieved_chunks'])}) ===")
    for chunk in result["retrieved_chunks"]:
        print(f"\n[Rank {chunk['rank']}] Source: {chunk['source']} | Similarity: {chunk['similarity_score']:.4f}")
        print(chunk["chunk_text"])
    print(f"\n[LOGGED] Saved to {DEFAULT_LOG_PATH} (context_sufficient={result['context_sufficient']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
