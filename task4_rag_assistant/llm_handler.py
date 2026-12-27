"""
llm_handler.py
--------------
Context-grounded answer generation and JSON retrieval logging for Task 4: RAG.

Strict anti-hallucination rule:
The system instruction below forbids the LLM from inventing maintenance steps
or answering questions outside the retrieved document chunks.
"""

from datetime import datetime
import json
import os
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv


ENV_FILE_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=ENV_FILE_PATH)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "retrieval_logs.json"

# Exact required system instruction from the OpsFlo assignment specification
SYSTEM_INSTRUCTION = (
    "You are an industrial maintenance assistant. Answer questions using ONLY "
    "the retrieved document context. If the answer is not available in the "
    "retrieved context, clearly state that sufficient information is not "
    "available in the knowledge base."
)

INSUFFICIENT_INFO_MESSAGE = (
    "Sufficient information is not available in the knowledge base to answer "
    "this question. Please consult the plant supervisor or add the relevant "
    "equipment manual to the documents folder."
)


class RAGLLMError(Exception):
    """Raised when the RAG LLM handler fails to generate an answer."""


class MissingRAGAPIKeyError(RAGLLMError):
    """Raised when no Gemini API key is configured in environment variables."""


def get_gemini_api_key() -> Optional[str]:
    """Read Gemini API key from supported environment variable names."""
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if key and key.strip() and "your_gemini_api_key" not in key.lower():
        return key.strip()
    return None


def _build_gemini_llm(api_key: str, model_name: Optional[str] = None) -> Any:
    """Initialize LangChain's ChatGoogleGenerativeAI model."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    selected_model = model_name or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
    kwargs: dict[str, Any] = {
        "model": selected_model,
        "google_api_key": api_key,
    }
    # Newer Gemini Flash-Lite models use fixed sampling defaults and warn if temperature is passed.
    if "flash-lite" not in selected_model.lower():
        kwargs["temperature"] = 0.0
    return ChatGoogleGenerativeAI(**kwargs)


def _normalize_llm_content(response: Any) -> str:
    """Extract plain text from a LangChain AIMessage or string response."""
    if isinstance(response, str):
        return response.strip()
    content = getattr(response, "content", response)
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
            else:
                parts.append(str(block))
        return "\n".join(parts).strip()
    return str(content).strip()


def format_context(retrieved_chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks with clear source headers for the LLM prompt."""
    sections = []
    for chunk in retrieved_chunks:
        header = (
            f"[Chunk {chunk.get('rank', '?')} | Source: {chunk.get('source', 'unknown')} "
            f"| Similarity: {chunk.get('similarity_score', 'N/A')}]"
        )
        sections.append(f"{header}\n{chunk.get('chunk_text', '').strip()}")
    return "\n\n---\n\n".join(sections)


def generate_rag_answer(
    query: str,
    retrieved_chunks: list[dict[str, Any]],
    context_sufficient: bool = True,
    llm: Optional[Any] = None,
    model_name: Optional[str] = None,
) -> str:
    """
    Generate an answer strictly grounded in `retrieved_chunks`.

    If `context_sufficient` is False (similarity fell below threshold), we
    immediately return `INSUFFICIENT_INFO_MESSAGE` without risking hallucination.
    """
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("Question cannot be empty.")

    if not retrieved_chunks or not context_sufficient:
        return INSUFFICIENT_INFO_MESSAGE

    if llm is None:
        api_key = get_gemini_api_key()
        if not api_key:
            raise MissingRAGAPIKeyError(
                "GEMINI_API_KEY is not configured. "
                "Get a free API key from https://aistudio.google.com/, "
                "add GEMINI_API_KEY=your_key to your .env file, and restart the app."
            )
        llm = _build_gemini_llm(api_key=api_key, model_name=model_name)

    context_text = format_context(retrieved_chunks)
    user_prompt = (
        f"Retrieved Document Context:\n{context_text}\n\n"
        f"User Question: {cleaned_query}\n\n"
        "Provide a clear, concise answer strictly based on the context above. "
        "Cite the source filename(s) when relevant. If the context does not "
        "contain the answer, state that sufficient information is not available "
        "in the knowledge base."
    )

    from langchain_core.messages import HumanMessage, SystemMessage

    messages = [
        SystemMessage(content=SYSTEM_INSTRUCTION),
        HumanMessage(content=user_prompt),
    ]

    try:
        response = llm.invoke(messages)
    except Exception as exc:
        raise RAGLLMError(f"LLM API request failed: {exc}") from exc

    answer = _normalize_llm_content(response)
    if not answer:
        raise RAGLLMError("LLM returned an empty response.")
    return answer


def generate_grounded_preview(
    query: str,
    retrieved_chunks: list[dict[str, Any]],
    context_sufficient: bool = True,
) -> str:
    """
    Offline extractive preview used ONLY when a user explicitly opts into
    no-API-key Demo Mode. Never invents text — quotes only retrieved chunks.
    """
    if not retrieved_chunks or not context_sufficient:
        return INSUFFICIENT_INFO_MESSAGE

    top_chunk = retrieved_chunks[0]
    excerpt = top_chunk["chunk_text"].strip()
    source = top_chunk["source"]
    score = top_chunk["similarity_score"]
    return (
        f"[Offline Context-Only Preview — No LLM API key used]\n\n"
        f"Most relevant excerpt found in `{source}` (similarity: {score:.4f}):\n\n"
        f"{excerpt}\n\n"
        "Configure GEMINI_API_KEY in `.env` for full synthesized answers."
    )


def log_retrieval(
    user_query: str,
    retrieved_chunks: list[dict[str, Any]],
    generated_response: str,
    log_path: Optional[Path | str] = None,
    mode: str = "gemini_llm",
    context_sufficient: bool = True,
) -> dict[str, Any]:
    """
    Append a structured retrieval + generation record to `logs/retrieval_logs.json`.
    """
    target_path = Path(log_path) if log_path else DEFAULT_LOG_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)

    entry: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "user_query": user_query.strip(),
        "mode": mode,
        "context_sufficient": context_sufficient,
        "retrieved_chunks": [
            {
                "rank": chunk.get("rank"),
                "source": chunk.get("source"),
                "chunk_id": chunk.get("chunk_id"),
                "similarity_score": chunk.get("similarity_score"),
                "chunk_text": chunk.get("chunk_text"),
            }
            for chunk in retrieved_chunks
        ],
        "generated_response": generated_response,
    }

    existing: list[dict[str, Any]] = []
    if target_path.exists():
        try:
            loaded = json.loads(target_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = []

    existing.append(entry)
    target_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    return entry


def load_retrieval_logs(log_path: Optional[Path | str] = None) -> list[dict[str, Any]]:
    """Read saved retrieval log entries from JSON file."""
    target_path = Path(log_path) if log_path else DEFAULT_LOG_PATH
    if not target_path.exists():
        return []
    try:
        data = json.loads(target_path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []
