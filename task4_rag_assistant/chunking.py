"""
chunking.py
-----------
Splits full maintenance documents into smaller overlapping chunks using
LangChain's `RecursiveCharacterTextSplitter`.

Why chunking matters:
- Embedding models and LLMs work best on focused, self-contained passages.
- `chunk_size=500` keeps each chunk concise (~75–100 words), fitting neatly
  into top-3 retrieval without crowding out unrelated instructions.
- `chunk_overlap=50` repeats the last ~50 characters of one chunk at the start
  of the next so sentences or step lists split across boundaries keep context.
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50


def split_documents(
    documents: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """
    Split LangChain Documents into overlapping text chunks while preserving
    each document's metadata and adding chunk-level identifiers.

    Raises:
        ValueError: If parameters are invalid or documents list is empty.
    """
    if not documents:
        raise ValueError("Cannot split an empty list of documents.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks = splitter.split_documents(documents)

    # Track per-source chunk numbering so every chunk gets a deterministic ID
    per_source_counts: dict[str, int] = {}
    for chunk in chunks:
        source = str(chunk.metadata.get("source", "unknown_document"))
        idx = per_source_counts.get(source, 0)
        per_source_counts[source] = idx + 1

        chunk.metadata["chunk_index"] = idx
        chunk.metadata["chunk_id"] = f"{source}_chunk_{idx}"
        chunk.metadata["chunk_length"] = len(chunk.page_content)

    return chunks
