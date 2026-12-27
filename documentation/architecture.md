# System Architecture

This project implements **Task 1 (Intelligent Maintenance Agent)** and **Task 4 (Retrieval-Based AI Assistant — RAG)** behind a unified **Streamlit** industrial dashboard (`app.py`), while keeping both tasks runnable independently via CLI modules.

## Task 1 — Intelligent Maintenance Agent Flow

```mermaid
flowchart LR
    A["User Complaint\n(Natural Language)"] --> B["Input Validation\n(Pydantic ComplaintInput)"]
    B --> C["Prompt Builder\n(prompt.py)"]
    C --> D["Gemini LLM API\n(ChatGoogleGenerativeAI)"]
    D --> E["JSON Extractor &\nPydantic Validator"]
    E -->|"Valid"| F["Structured JSON\n(complaint, category, priority)"]
    E -->|"Invalid JSON / Label"| X["Reject & Show\nClear Error"]
    F --> G["SQLite Transaction\n(database/maintenance.db)"]
    G --> H["Confirmation & History\n(Streamlit UI / CLI)"]
```

## Task 4 — Retrieval-Based AI Assistant (RAG) Flow

### Stage 1 — Document Ingestion (Offline / On Rebuild)

```mermaid
flowchart LR
    D1["documents/*.txt\n(5 Maintenance Manuals)"] --> D2["document_loader.py\n(Extract Text + Metadata)"]
    D2 --> D3["chunking.py\n(RecursiveCharacterTextSplitter\n500 / 50)"]
    D3 --> D4["embeddings.py\n(all-MiniLM-L6-v2)"]
    D4 --> D5["vector_store.py\n(Persistent ChromaDB\nvector_db/)"]
```

### Stage 2 — Question Answering (Online Query Time)

```mermaid
flowchart LR
    Q1["User Question"] --> Q2["Query Embedding\n(all-MiniLM-L6-v2)"]
    Q2 --> Q3["ChromaDB Cosine\nSimilarity Search (Top k=3)"]
    Q3 --> Q4{"Best Score\n>= 0.25?"}
    Q4 -->|"No"| Q5["Safe Refusal:\nInsufficient Info"]
    Q4 -->|"Yes"| Q6["Strict Grounded Prompt\n+ Context -> Gemini LLM"]
    Q6 --> Q7["Generated Answer +\nRetrieved Chunks & Sources"]
    Q5 --> Q8["Append JSON Log\n(logs/retrieval_logs.json)"]
    Q7 --> Q8
```

## Module Responsibilities

- **`app.py`**: Two-section Streamlit industrial dashboard connecting Task 1 and Task 4.
- **`task1_maintenance_agent/`**: `models.py` (Pydantic validation), `prompt.py` (LLM instructions), `classifier.py` (Gemini + explicit rule baseline), `database.py` (SQLite CRUD & transactions), `main.py` (CLI).
- **`task4_rag_assistant/`**: `document_loader.py`, `chunking.py`, `embeddings.py`, `vector_store.py`, `retriever.py`, `llm_handler.py` (grounded generation + JSON logging), `main.py` (orchestrator + CLI).
- **`tests/`**: Automated `pytest` suites covering happy paths, invalid inputs, mocks, SQLite, ChromaDB, and RAG logging.
