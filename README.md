# OpsFlo AI Developer Intern Assignment

A complete, modular, beginner-friendly implementation of **Task 1 (Intelligent Maintenance Agent)** and **Task 4 (Retrieval-Based AI Assistant — RAG Basics)** built with Python, LangChain, Gemini, SQLite, ChromaDB, Sentence Transformers, Pydantic, and Streamlit.

> **Selected Tasks (per official OpsFlo assessment rules):**
> - **Group 1:** Task 1 — Intelligent Maintenance Agent (Agentic AI + SQL)
> - **Group 2:** Task 4 — Retrieval-Based AI Assistant (RAG Basics)
> - Tasks 2, 3, and 5 are intentionally **not** implemented.

---

## 1. Project Overview

This repository provides two industrial maintenance AI systems unified inside a clean Streamlit dashboard (`app.py`), while also keeping both tasks runnable independently via CLI modules:

1. **Intelligent Maintenance Agent (Task 1):** Accepts natural-language equipment complaints, analyzes them with Google Gemini (or an explicit offline rule-based baseline), validates strict JSON output with Pydantic, and persists every ticket in SQLite (`database/maintenance.db`).
2. **Retrieval-Based AI Assistant (Task 4):** Indexes 5 industrial maintenance manuals (`documents/*.txt`) into a persistent local ChromaDB vector store using Sentence Transformers (`all-MiniLM-L6-v2`), retrieves the top 3 relevant chunks with cosine similarity scores, generates strictly grounded answers, refuses unsupported questions, and logs every interaction to `logs/retrieval_logs.json`.

---

## 2. Assignment Task Selection

| Group | Options | Selected |
| --- | --- | --- |
| Group 1 | Task 1, Task 2, Task 3 | **Task 1 — Intelligent Maintenance Agent** |
| Group 2 | Task 4, Task 5 | **Task 4 — Retrieval-Based AI Assistant (RAG Basics)** |

---

## 3. Features

### Task 1 — Intelligent Maintenance Agent
- Natural-language complaint triage using Google Gemini (`ChatGoogleGenerativeAI`).
- Strict classification into **exactly one** category: `Electrical`, `Mechanical`, `Sensor`, or `Unknown`.
- Priority assignment (`Low`, `Medium`, `High`) evaluating safety risk, equipment downtime, production impact, and fault severity.
- Runtime JSON validation with **Pydantic v2** — rejects malformed JSON, invalid categories, invalid priorities, and blank complaints.
- Persistent **SQLite** database (`database/maintenance.db`) with `CHECK` constraints, parameterized queries, and transaction rollback safety.
- Optional explicit offline rule-based baseline (`--demo-rules` CLI flag / sidebar toggle) so reviewers can test SQLite and the UI without an API key.

### Task 4 — Retrieval-Based AI Assistant (RAG)
- 5 structured industrial maintenance manuals covering conveyor belts, LOTO safety, troubleshooting, preventive maintenance schedules, and sensors.
- Document loading with preserved metadata (`source`, `file_path`, `title`, `document_type`, `char_count`).
- Chunking via LangChain `RecursiveCharacterTextSplitter` (`chunk_size=500`, `chunk_overlap=50`).
- Local semantic embeddings using Sentence Transformers (`all-MiniLM-L6-v2`).
- Persistent **ChromaDB** storage (`vector_db/`) with cosine similarity (`hnsw:space: cosine`).
- Top-`k=3` retrieval with normalized similarity scores and source filenames displayed alongside every answer.
- Dual anti-hallucination guardrail: cosine similarity threshold (`0.25`) + strict required system instruction.
- Full JSON audit logging saved to `logs/retrieval_logs.json`.

### Streamlit Industrial Dashboard (`app.py`)
- Clean dual-mode light/dark theme configured via `.streamlit/config.toml`.
- Easy top-level navigation between **Maintenance agent (Task 1)** and **RAG maintenance assistant (Task 4)**.
- KPI metrics, sample quick-fill buttons, loading spinners, category/priority filtering, structured JSON viewer, retrieved chunk cards, and lazy-loaded log inspector.
- Clear configuration error messages when `GEMINI_API_KEY` is missing (never crashes).

---

## 4. Technology Stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.10+ (verified on Python 3.13.1) |
| LLM API | Google Gemini via `langchain-google-genai` |
| RAG Framework | LangChain (`langchain`, `langchain-core`, `langchain-text-splitters`, `langchain-chroma`) |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector Database | ChromaDB (persistent local storage) |
| SQL Database | SQLite (`sqlite3`, standard library) |
| Validation | Pydantic v2 |
| Data Processing | NumPy & Pandas |
| Frontend | Streamlit |
| Configuration | `python-dotenv` |
| Testing | `pytest` + Streamlit `AppTest` |
| Version Control | Git & GitHub |

---

## 5. Project Folder Structure

```text
opsflo-ai-assignment/
├── .streamlit/
│   └── config.toml                 # Dual-mode light/dark theme config
├── app.py                          # Main Streamlit dashboard (Task 1 + Task 4)
├── requirements.txt                # Compatible Python dependencies
├── pytest.ini                      # Pytest path & default options
├── .env.example                    # Safe environment variable template
├── .gitignore                      # Excludes venv/, .env, cache, temp DB files
├── README.md                       # Complete setup & usage guide
│
├── task1_maintenance_agent/
│   ├── __init__.py
│   ├── models.py                   # Pydantic input/output/record schemas
│   ├── prompt.py                   # LLM triage prompt & priority matrix
│   ├── classifier.py               # Gemini classifier + explicit rule baseline
│   ├── database.py                 # SQLite connection, CRUD, transactions
│   └── main.py                     # Standalone CLI entry point
│
├── task4_rag_assistant/
│   ├── __init__.py
│   ├── document_loader.py          # Loads documents/*.txt with metadata
│   ├── chunking.py                 # RecursiveCharacterTextSplitter (500 / 50)
│   ├── embeddings.py               # Cached Sentence Transformers wrapper
│   ├── vector_store.py             # Persistent ChromaDB collection manager
│   ├── retriever.py                # Top-3 cosine similarity retriever
│   ├── llm_handler.py              # Grounded LLM answers + JSON logging
│   └── main.py                     # Orchestrator + standalone CLI
│
├── documents/
│   ├── maintenance_manual.txt
│   ├── machine_safety.txt
│   ├── troubleshooting.txt
│   ├── preventive_maintenance.txt
│   └── sensor_maintenance.txt
│
├── database/
│   └── maintenance.db              # SQLite database (auto-created)
│
├── vector_db/                      # Persistent ChromaDB vectors (auto-created)
├── logs/
│   └── retrieval_logs.json         # RAG query & retrieval JSON log
├── outputs/
│   ├── task1_sample_output.json    # Verified Task 1 sample outputs
│   └── task4_sample_output.json    # Verified Task 4 sample outputs
├── documentation/
│   ├── technical_explanation.md    # Concise summary (assumptions/trade-offs/prod)
│   ├── assumptions.md
│   ├── tradeoffs.md
│   ├── production_improvements.md
│   └── architecture.md             # Mermaid architecture diagrams
└── tests/
    ├── test_task1.py               # Task 1 unit tests
    ├── test_task4.py               # Task 4 unit tests
    └── test_app_ui.py              # Headless Streamlit UI tests (AppTest)
```

---

## 6. Installation Instructions (Windows VS Code Terminal)

Open the terminal inside `opsflo-ai-assignment/`:

```powershell
cd opsflo-ai-assignment
```

## 7. Virtual Environment Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once, or use `venv\Scripts\activate.bat` in Command Prompt.)*

## 8. Dependency Installation

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 9. Environment Variable Configuration

1. Obtain a free Gemini API key from **Google AI Studio**: https://aistudio.google.com/
2. Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

3. Open `.env` and add your actual key:

```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
EMBEDDING_MODEL=all-MiniLM-L6-v2
```

> **Security:** Never commit `.env` or hardcode API keys in Python files. `.env` is already excluded in `.gitignore`.
>
> **If the key is missing:** Both CLIs and the Streamlit dashboard display a clear configuration error instead of crashing. You can explicitly enable **Offline demo mode (no API key)** in the Streamlit sidebar (or pass `--demo-rules` / `--demo-no-llm` on CLI) to test SQLite, ChromaDB, and logging offline.

---

## 10. How to Run the Application

### Launch the Streamlit Dashboard (both tasks)

```powershell
streamlit run app.py
```

### Run Task 1 Standalone (CLI)

```powershell
# With live Gemini LLM (requires GEMINI_API_KEY in .env)
python -m task1_maintenance_agent.main --complaint "Motor wiring is damaged."

# Offline baseline demo (no API key required)
python -m task1_maintenance_agent.main --complaint "Motor wiring is damaged." --demo-rules

# View all stored SQLite complaints
python -m task1_maintenance_agent.main --list
```

### Run Task 4 Standalone (CLI)

```powershell
# Build/rebuild the ChromaDB index from documents/
python -m task4_rag_assistant.main --force-rebuild

# Ask a question with live Gemini LLM (requires GEMINI_API_KEY in .env)
python -m task4_rag_assistant.main --question "How do I inspect a conveyor belt?"

# Offline retrieval + extractive preview (no API key required)
python -m task4_rag_assistant.main --question "Who invented the telephone?" --demo-no-llm
```

---

## 11. How to Test Both Tasks

Run the complete automated test suite (Task 1 unit tests, Task 4 unit tests, and headless Streamlit `AppTest` checks):

```powershell
pytest
```

Or run an individual file:

```powershell
pytest tests/test_task1.py
pytest tests/test_task4.py
pytest tests/test_app_ui.py
```

**Latest verified test result:** `36 passed in 15.60s` (executed on Python 3.13.1 with `pytest-9.2.0`).

---

## 12. Sample Inputs and Outputs

Full machine-readable outputs are committed in:
- [`outputs/task1_sample_output.json`](outputs/task1_sample_output.json)
- [`outputs/task4_sample_output.json`](outputs/task4_sample_output.json)
- [`logs/retrieval_logs.json`](logs/retrieval_logs.json)

### Task 1 Verified Results (7 complaints stored in `database/maintenance.db`)

*(Generated with the explicit offline rule-based baseline because no `GEMINI_API_KEY` was configured in the environment during automated verification. When `GEMINI_API_KEY` is configured, the same Pydantic validation and SQLite storage pipeline run via `ChatGoogleGenerativeAI`.)*

| ID | Complaint | Category | Priority | Assumption / Rationale |
| --- | --- | --- | --- | --- |
| 1 | Motor wiring is damaged. | `Electrical` | `High` | Electrical hazard / safety risk |
| 2 | Conveyor belt is making unusual noise. | `Mechanical` | `Medium` | Mechanical wear; still operating |
| 3 | Temperature sensor is not responding. | `Sensor` | `Medium` | Faulty monitoring reading |
| 4 | Machine stopped due to overheating. | `Electrical` | `High` | Downtime + thermal overload hazard |
| 5 | Something is wrong with the machine. | `Unknown` | `Medium` | Ambiguous complaint; avoid guessing |
| 6 | Minor cosmetic paint scratch on the outer guard cover. | `Unknown` | `Low` | Non-critical cosmetic issue |
| 7 | Bearing housing is vibrating loudly during continuous operation. | `Mechanical` | `Medium` | Mechanical wear without immediate stop |

Example required JSON structure:

```json
{
  "complaint": "Motor wiring is damaged.",
  "category": "Electrical",
  "priority": "High"
}
```

### Task 4 Verified Retrieval Results (10 questions via real `all-MiniLM-L6-v2` + ChromaDB)

46 chunks were indexed across 5 documents (`chunk_size=500`, `chunk_overlap=50`, cosine space, `min_similarity=0.25`):

| # | Question | Sufficient? | Top Source Document | Cosine Similarity |
| --- | --- | --- | --- | --- |
| 1 | How do I inspect a conveyor belt? | Yes | `maintenance_manual.txt` | `0.7841` |
| 2 | What causes unusual machine vibration? | Yes | `troubleshooting.txt` | `0.8182` |
| 3 | How frequently should bearings be lubricated and components inspected? | Yes | `preventive_maintenance.txt` | `0.6335` |
| 4 | What mandatory safety steps should I follow before performing repairs? | Yes | `machine_safety.txt` | `0.5302` |
| 5 | How do I troubleshoot a temperature sensor or RTD probe? | Yes | `sensor_maintenance.txt` | `0.7851` |
| 6 | What is the recommended calibration procedure for a Pt100 temperature sensor? | Yes | `sensor_maintenance.txt` | `0.7785` |
| 7 | What should I do if a motor is overheating and shuts down? | Yes | `troubleshooting.txt` | `0.7018` |
| 8 | What personal protective equipment (PPE) is required near moving conveyors? | Yes | `machine_safety.txt` | `0.6486` |
| 9 | What is the hydraulic fluid viscosity specification for a Boeing 747? | **No (refused)** | `maintenance_manual.txt` | `0.2481` |
| 10 | Who invented the telephone? | **No (refused)** | `preventive_maintenance.txt` | `0.1439` |

---

## 13. Database Explanation

Task 1 uses SQLite (`database/maintenance.db`) with the table `maintenance_complaints`:

```sql
CREATE TABLE IF NOT EXISTS maintenance_complaints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    complaint TEXT NOT NULL,
    category TEXT NOT NULL CHECK (category IN ('Electrical', 'Mechanical', 'Sensor', 'Unknown')),
    priority TEXT NOT NULL CHECK (priority IN ('Low', 'Medium', 'High')),
    created_at DATETIME NOT NULL DEFAULT (datetime('now', 'localtime'))
);
```

- **Defense in depth:** Both Pydantic (application layer) and SQL `CHECK` constraints (database layer) enforce allowed categories and priorities.
- **Transactions & safety:** All inserts use parameterized `?` placeholders (preventing SQL injection) inside context-managed transactions with explicit `rollback()` on error.

---

## 14. RAG Architecture and Workflow

See [`documentation/architecture.md`](documentation/architecture.md) for Mermaid diagrams of both pipelines.

- **Stage 1 (Ingestion):** `documents/*.txt` → `document_loader.py` → `RecursiveCharacterTextSplitter (500/50)` → `all-MiniLM-L6-v2` embeddings → persistent ChromaDB (`vector_db/`).
- **Stage 2 (Querying):** User question → `all-MiniLM-L6-v2` embedding → top-3 cosine similarity search → threshold check (`>= 0.25`) → strict grounded prompt → Gemini LLM answer (or refusal) → appended to `logs/retrieval_logs.json`.

Required system instruction used in `task4_rag_assistant/llm_handler.py`:
> *"You are an industrial maintenance assistant. Answer questions using ONLY the retrieved document context. If the answer is not available in the retrieved context, clearly state that sufficient information is not available in the knowledge base."*

---

## 15–18. Assumptions, Trade-offs, Limitations & Production Improvements

Detailed documentation is located in the `documentation/` folder:
- **Combined Summary:** [`documentation/technical_explanation.md`](documentation/technical_explanation.md)
- **Assumptions:** [`documentation/assumptions.md`](documentation/assumptions.md)
- **Trade-offs Considered:** [`documentation/tradeoffs.md`](documentation/tradeoffs.md)
- **Production Improvements:** [`documentation/production_improvements.md`](documentation/production_improvements.md)

**Key Limitations:**
- Currently handles UTF-8 `.txt` manuals only (no PDF/DOCX/OCR yet).
- SQLite and local ChromaDB are designed for single-node local usage rather than high-concurrency multi-plant production loads.
- Offline rule-based / extractive preview modes are baseline utilities and cannot match a live LLM on paraphrased or complex multi-part complaints.
- Without `GEMINI_API_KEY`, live LLM synthesis is disabled until configured.

---

## 19. GitHub Submission Instructions

Run these commands inside `opsflo-ai-assignment/` to initialize a clean Git repository and push to GitHub (making sure `.env` and `venv/` stay ignored):

```powershell
git init
git add .
git status   # Confirm .env and venv/ are NOT listed!
git commit -m "Initial project structure and OpsFlo Task 1 & Task 4 implementation"
git branch -M main
git remote add origin https://github.com/<your-username>/opsflo-ai-assignment.git
git push -u origin main
```

*(Tip: For bonus reviewer polish, you can also split commits cleanly by milestone — setup, Task 1, Task 4, Streamlit UI, tests & sample outputs, documentation.)*
