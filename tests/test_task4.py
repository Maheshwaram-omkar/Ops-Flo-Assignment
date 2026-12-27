"""
test_task4.py
-------------
Unit tests for Task 4: Retrieval-Based AI Assistant (RAG Basics).

Uses a lightweight deterministic bag-of-words embedding stub so tests run
quickly and offline while still testing real LangChain Document loading,
RecursiveCharacterTextSplitter chunking, real ChromaDB persistence & cosine
similarity search, context-grounded LLM prompting, unsupported question
handling, and JSON retrieval logging.
"""

import json
import math
from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.embeddings import Embeddings
import pytest

from task4_rag_assistant.chunking import split_documents
from task4_rag_assistant.document_loader import load_documents
from task4_rag_assistant.llm_handler import (
    INSUFFICIENT_INFO_MESSAGE,
    SYSTEM_INSTRUCTION,
    MissingRAGAPIKeyError,
    generate_rag_answer,
    load_retrieval_logs,
    log_retrieval,
)
from task4_rag_assistant.main import ensure_indexed, run_rag_pipeline
from task4_rag_assistant.retriever import MaintenanceRetriever
from task4_rag_assistant.vector_store import VectorStoreManager


VOCABULARY = [
    "conveyor", "belt", "tension", "roller", "alignment", "inspect",
    "vibration", "bearing", "mounting", "bolts", "noise",
    "safety", "lockout", "tagout", "loto", "repair", "ppe", "power", "isolate",
    "preventive", "daily", "weekly", "monthly", "quarterly", "annual", "lubricate", "grease",
    "sensor", "temperature", "rtd", "pt100", "calibration", "probe", "wiring",
    "motor", "overheating", "cooling", "fins",
]


class DeterministicTestEmbeddings(Embeddings):
    """Fast deterministic keyword-vector embeddings for offline unit tests."""

    def _embed(self, text: str) -> list[float]:
        lowered = text.lower()
        stopwords = {"the", "a", "an", "is", "are", "was", "to", "and", "of", "in", "for", "on", "who", "what", "how", "do"}
        vec = [float(lowered.count(term)) for term in VOCABULARY]
        # Hash non-stopword tokens outside the vocabulary into a wide tail space
        # so unrelated queries never collide with short document chunks.
        import hashlib
        tail_size = 128
        tail = [0.0] * tail_size
        if sum(vec) == 0.0:
            tokens = [t.strip("?.!,;:-") for t in lowered.split()]
            for token in tokens:
                if token and token not in stopwords:
                    idx = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % tail_size
                    tail[idx] += 1.0
        combined = vec + tail
        norm = math.sqrt(sum(v * v for v in combined))
        if norm == 0.0:
            return combined
        return [v / norm for v in combined]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def _mock_llm(answer_text: str) -> MagicMock:
    response = MagicMock()
    response.content = answer_text
    llm = MagicMock()
    llm.invoke.return_value = response
    return llm


class TestDocumentLoaderAndChunking:
    def test_loads_all_five_maintenance_documents(self) -> None:
        docs = load_documents()
        assert len(docs) == 5
        sources = {doc.metadata["source"] for doc in docs}
        assert sources == {
            "maintenance_manual.txt",
            "machine_safety.txt",
            "troubleshooting.txt",
            "preventive_maintenance.txt",
            "sensor_maintenance.txt",
        }
        for doc in docs:
            assert len(doc.page_content) > 200
            assert doc.metadata["document_type"] == "txt"
            assert "file_path" in doc.metadata

    def test_splits_documents_with_metadata_and_overlap(self) -> None:
        docs = load_documents()
        chunks = split_documents(docs, chunk_size=500, chunk_overlap=50)
        assert len(chunks) > len(docs)
        for chunk in chunks:
            assert len(chunk.page_content) <= 500
            assert "source" in chunk.metadata
            assert "chunk_id" in chunk.metadata
            assert "chunk_index" in chunk.metadata

    def test_invalid_chunk_params_rejected(self) -> None:
        docs = load_documents()
        with pytest.raises(ValueError):
            split_documents(docs, chunk_size=0, chunk_overlap=0)
        with pytest.raises(ValueError):
            split_documents(docs, chunk_size=100, chunk_overlap=100)


class TestChromaVectorStoreAndRetrieval:
    def test_index_persist_and_retrieve_top_3(self, tmp_path: Path) -> None:
        embedder = DeterministicTestEmbeddings()
        db_dir = tmp_path / "chroma_db"

        manager, count = ensure_indexed(
            vector_db_dir=db_dir,
            embedding_model=embedder,
            force_rebuild=True,
        )
        assert count > 10
        assert len(manager.get_all_sources()) == 5

        retriever = MaintenanceRetriever(manager, top_k=3)
        results = retriever.retrieve("How should I inspect a conveyor belt tension and roller?")
        assert len(results) == 3
        assert results[0]["source"] in {"maintenance_manual.txt", "troubleshooting.txt", "preventive_maintenance.txt"}
        assert results[0]["similarity_score"] > 0.3
        assert retriever.is_context_sufficient(results) is True

    def test_safety_query_retrieves_machine_safety(self, tmp_path: Path) -> None:
        embedder = DeterministicTestEmbeddings()
        manager, _ = ensure_indexed(vector_db_dir=tmp_path / "chroma_safety", embedding_model=embedder)
        retriever = MaintenanceRetriever(manager, top_k=3)
        results = retriever.retrieve("What safety lockout tagout steps before repair?")
        sources = [r["source"] for r in results]
        assert "machine_safety.txt" in sources

    def test_unrelated_query_marked_insufficient(self, tmp_path: Path) -> None:
        embedder = DeterministicTestEmbeddings()
        manager, _ = ensure_indexed(vector_db_dir=tmp_path / "chroma_unrelated", embedding_model=embedder)
        retriever = MaintenanceRetriever(manager, top_k=3, min_similarity=0.25)
        results = retriever.retrieve("Who invented the telephone?")
        assert retriever.is_context_sufficient(results) is False

    def test_empty_query_rejected(self, tmp_path: Path) -> None:
        embedder = DeterministicTestEmbeddings()
        manager = VectorStoreManager(embedding_function=embedder, persist_directory=tmp_path / "chroma_empty")
        retriever = MaintenanceRetriever(manager)
        with pytest.raises(ValueError, match="empty"):
            retriever.retrieve("   ")


class TestRAGLLMAndLogging:
    def test_grounded_prompt_contains_exact_system_instruction(self) -> None:
        fake_llm = _mock_llm("Check belt tension and roller alignment (maintenance_manual.txt).")
        chunks = [
            {
                "rank": 1,
                "source": "maintenance_manual.txt",
                "chunk_id": "maintenance_manual.txt_chunk_0",
                "similarity_score": 0.88,
                "chunk_text": "Check belt tension and inspect roller alignment.",
            }
        ]
        answer = generate_rag_answer(
            query="How do I inspect the conveyor belt?",
            retrieved_chunks=chunks,
            context_sufficient=True,
            llm=fake_llm,
        )
        assert "maintenance_manual.txt" in answer
        passed_messages = fake_llm.invoke.call_args[0][0]
        assert passed_messages[0].content == SYSTEM_INSTRUCTION

    def test_insufficient_context_returns_refusal_without_calling_llm(self) -> None:
        fake_llm = _mock_llm("Should not be called")
        answer = generate_rag_answer(
            query="Who invented the telephone?",
            retrieved_chunks=[],
            context_sufficient=False,
            llm=fake_llm,
        )
        assert answer == INSUFFICIENT_INFO_MESSAGE
        fake_llm.invoke.assert_not_called()

    def test_missing_api_key_raises_clear_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        chunks = [
            {
                "rank": 1,
                "source": "maintenance_manual.txt",
                "chunk_id": "c1",
                "similarity_score": 0.8,
                "chunk_text": "Inspect belt tension.",
            }
        ]
        with pytest.raises(MissingRAGAPIKeyError, match="GEMINI_API_KEY"):
            generate_rag_answer("How do I inspect?", chunks, context_sufficient=True)

    def test_full_pipeline_logs_json(self, tmp_path: Path) -> None:
        embedder = DeterministicTestEmbeddings()
        fake_llm = _mock_llm("Follow the 7-step LOTO procedure before repairs.")
        log_file = tmp_path / "retrieval_logs.json"

        result = run_rag_pipeline(
            query="What safety lockout steps are needed before repair?",
            vector_db_dir=tmp_path / "chroma_pipe",
            log_path=log_file,
            embedding_model=embedder,
            llm=fake_llm,
            save_log=True,
        )
        assert result["context_sufficient"] is True
        assert len(result["retrieved_chunks"]) == 3
        assert log_file.exists()

        saved_logs = load_retrieval_logs(log_file)
        assert len(saved_logs) == 1
        assert saved_logs[0]["user_query"] == "What safety lockout steps are needed before repair?"
        assert len(saved_logs[0]["retrieved_chunks"]) == 3
        assert saved_logs[0]["retrieved_chunks"][0]["source"]
        assert "similarity_score" in saved_logs[0]["retrieved_chunks"][0]
        assert saved_logs[0]["generated_response"] == "Follow the 7-step LOTO procedure before repairs."
