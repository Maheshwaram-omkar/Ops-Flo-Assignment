# Technical Explanation: Assumptions, Trade-offs & Production Improvements

This concise summary accompanies the **OpsFlo AI Developer Intern Technical Assessment** submission (Task 1 & Task 4). For expanded details, see [assumptions.md](assumptions.md), [tradeoffs.md](tradeoffs.md), [production_improvements.md](production_improvements.md), and [architecture.md](architecture.md).

## 1. Key Assumptions

- **Task 1 (Maintenance Agent):** Complaints map strictly to one of four categories (`Electrical`, `Mechanical`, `Sensor`, `Unknown`) and three priorities (`Low`, `Medium`, `High`). Ambiguous issues default to `Unknown` rather than being guessed. Priority weighs safety risk, downtime, production impact, and fault severity. Original complaint wording is preserved verbatim in SQLite.
- **Task 4 (RAG Assistant):** The five maintenance `.txt` manuals in `documents/` represent the complete authoritative knowledge base. Chunk size `500` with overlap `50` preserves sentence context. A single local embedding model (`all-MiniLM-L6-v2`) embeds both chunks and queries. Queries scoring below cosine similarity `0.25` are refused as unsupported.

## 2. Trade-offs Considered

- **LLM vs. Rules (Task 1):** Chosen Gemini LLM (`ChatGoogleGenerativeAI`) for natural-language understanding over brittle keyword rules, trading small latency and an API key requirement for accuracy. An explicit `--demo-rules` / UI toggle allows offline testing without disguising rule logic as AI.
- **SQLite vs. PostgreSQL (Task 1):** SQLite gives zero-setup portability and ACID transactions for assessment demos, trading away high-concurrency multi-user scaling.
- **Local Sentence Transformers + ChromaDB vs. Cloud Services (Task 4):** `all-MiniLM-L6-v2` + local persistent ChromaDB keeps RAG free, reproducible, and offline-capable for retrieval without paid vector hosting, trading away distributed scaling and large-model accuracy.
- **Dual Grounding Guardrail (Task 4):** Combining a similarity threshold gate with a strict system instruction prevents hallucinations on unrelated queries while keeping prompts readable.

## 3. Production Improvements

- **Task 1:** Migrate to PostgreSQL, add authentication/RBAC and supervisor approval for `High` priority alerts, integrate with a real CMMS (SAP PM / Maximo), add retry/backoff and observability dashboards, and track human override rates.
- **Task 4:** Add hybrid search (BM25 + dense vectors) with cross-encoder reranking, multi-format ingestion (PDF/DOCX with OCR), document revision/version filtering, automated RAGAS evaluation in CI, managed vector storage, append-only structured logging, and Docker + GitHub Actions deployment.
