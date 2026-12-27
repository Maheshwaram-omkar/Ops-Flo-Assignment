# Assumptions Made

This document lists the key assumptions made while designing and implementing **Task 1 (Intelligent Maintenance Agent)** and **Task 4 (Retrieval-Based AI Assistant — RAG)**.

## Task 1 — Intelligent Maintenance Agent

1. **Strict Taxonomy:** Every maintenance complaint must map to exactly one of the four required categories (`Electrical`, `Mechanical`, `Sensor`, `Unknown`) and exactly one priority level (`Low`, `Medium`, `High`).
2. **Unknown Over Guessing:** Ambiguous complaints such as `"Something is wrong with the machine."` are classified as `Unknown` rather than inventing a subsystem category.
3. **Motor Overheating Classification:** When a complaint mentions `"Machine stopped due to overheating"` without specifying whether the root cause is blocked cooling airflow (mechanical) or winding/overload failure (electrical), the triage agent classifies it as `Electrical` by default because industrial motor overheating most commonly triggers thermal overload relays and poses an electrical hazard. Its priority is strictly `High` due to equipment stoppage and overheating risk.
4. **Priority Decision Matrix:** Priority balances safety risk, equipment downtime, production impact, and fault severity.
   - `High`: Safety hazards (damaged wiring, sparks, smoke, burning smell), stopped machinery, or serious overheating.
   - `Medium`: Running equipment with degraded output, failed/missing sensor readings, unusual vibration/noise requiring prompt repair, or `Unknown` complaints needing technician inspection.
   - `Low`: Minor non-critical, cosmetic, or routine servicing requests.
5. **Single-Facility SQLite Scope:** A local SQLite database (`database/maintenance.db`) is sufficient for storing complaint history in a prototype/assessment environment with single-user or low-concurrency access.
6. **Exact Original Complaint Preservation:** Even if the LLM slightly edits punctuation or wording in the JSON field, the application preserves the user's exact submitted complaint string before saving it to SQLite.
7. **Transparent Demo Fallback:** Missing API keys raise a clear configuration error by default. The optional offline rule-based baseline is only activated when explicitly requested so users always know whether an LLM or rule-based classifier ran.

## Task 4 — Retrieval-Based AI Assistant (RAG)

1. **Curated Self-Created Knowledge Base:** Five structured `.txt` documents covering industrial conveyor maintenance, machine safety/LOTO, troubleshooting, preventive maintenance schedules, and sensor maintenance serve as the authoritative source of truth.
2. **Text-Only Document Ingestion:** The current loader processes UTF-8 `.txt` files from `documents/`. Binary formats (PDF, DOCX, scanned images) are out of scope for this assessment prototype.
3. **Chunking Parameters:** `RecursiveCharacterTextSplitter` with `chunk_size=500` and `chunk_overlap=50` was selected to keep chunks focused (~75–100 words) while retaining continuity across paragraph and sentence boundaries.
4. **Same Embedding Space:** The exact same Sentence Transformers model (`all-MiniLM-L6-v2`) embeds both stored document chunks and incoming user queries.
5. **Cosine Similarity Threshold:** With ChromaDB configured for cosine distance (`hnsw:space: cosine`), similarity is normalized to `1 - distance`. Queries whose top retrieved chunk scores below `0.25` are treated as having insufficient knowledge-base support and immediately return a safe refusal without risking LLM hallucination.
6. **Grounding Over Fluency:** If the retrieved context does not contain the answer, the assistant explicitly states that sufficient information is not available rather than answering from the LLM's pre-trained general knowledge.
7. **JSON Audit Log:** A local JSON array (`logs/retrieval_logs.json`) is appropriate for logging queries, retrieved chunks, sources, similarity scores, and answers during evaluation.
