"""
document_loader.py
------------------
Loads industrial maintenance text documents from the `documents/` directory
and preserves rich metadata on every LangChain Document object.

Metadata preserved per document:
    - source: File name (e.g., "maintenance_manual.txt")
    - file_path: Full path string for traceability
    - document_type: File extension/type ("txt")
    - title: First non-comment "Document Title:" line if present, else filename stem
    - char_count: Character count of extracted text
"""

from pathlib import Path
from typing import Optional

from langchain_core.documents import Document


DEFAULT_DOCUMENTS_DIR = Path(__file__).resolve().parent.parent / "documents"


def _extract_title(text: str, fallback: str) -> str:
    """Extract a readable document title from header metadata if present."""
    for line in text.splitlines()[:20]:
        stripped = line.strip()
        if stripped.lower().startswith("document title:"):
            title = stripped.split(":", 1)[1].strip()
            if title:
                return title
    return fallback.replace("_", " ").title()


def load_documents(documents_dir: Optional[Path | str] = None) -> list[Document]:
    """
    Read all `.txt` files from `documents_dir` and return LangChain Documents.

    Raises:
        FileNotFoundError: If the documents folder does not exist.
        ValueError: If no non-empty `.txt` documents are found.
    """
    folder = Path(documents_dir) if documents_dir else DEFAULT_DOCUMENTS_DIR

    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Documents directory not found: {folder}")

    txt_files = sorted(folder.glob("*.txt"))
    if not txt_files:
        raise ValueError(f"No .txt documents found in: {folder}")

    documents: list[Document] = []
    for file_path in txt_files:
        try:
            content = file_path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise RuntimeError(f"Failed to read document '{file_path.name}': {exc}") from exc

        if not content:
            continue

        doc = Document(
            page_content=content,
            metadata={
                "source": file_path.name,
                "file_path": str(file_path.resolve()),
                "document_type": "txt",
                "title": _extract_title(content, file_path.stem),
                "char_count": len(content),
            },
        )
        documents.append(doc)

    if not documents:
        raise ValueError(f"All .txt files in '{folder}' were empty.")

    return documents
