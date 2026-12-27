# Production Improvements

The current repository is intentionally scoped for clarity and reliability as a technical assessment prototype. Below are concrete upgrades recommended before deploying either system in a live manufacturing plant.

## Task 1 — Intelligent Maintenance Agent

1. **Database Upgrade:** Migrate from SQLite to **PostgreSQL** with connection pooling (SQLAlchemy / Alembic migrations) to handle concurrent shift operators and high write throughput.
2. **Authentication & RBAC:** Add role-based access control (Operator, Technician, Supervisor, Admin) with SSO/OAuth2 and full audit trails (who submitted, reviewed, or closed each ticket).
3. **Human-in-the-Loop Approval:** Route `High` priority electrical/safety alerts for instant supervisor confirmation and integrate notifications via Slack, Microsoft Teams, email, or SMS.
4. **CMMS Integration:** Sync validated tickets directly into enterprise maintenance platforms (SAP PM, IBM Maximo, UpKeep, or Fiix) with equipment asset IDs, plant zone tags, and work-order statuses.
5. **Retry, Fallback & Rate Limiting:** Implement exponential backoff retries, structured output mode / JSON schema enforcement at the API level, and fallback routing if the primary LLM provider experiences downtime.
6. **Observability & Drift Monitoring:** Track classification confidence, operator override rates, latency, and token cost per ticket to continuously refine prompts or fine-tune a small local classifier.

## Task 4 — Retrieval-Based AI Assistant (RAG)

1. **Hybrid Search & Reranking:** Combine dense vector similarity with keyword search (**BM25**) to catch exact part numbers/codes (e.g., `CB-400`, `Pt100`, `ISO VG 220`), followed by a cross-encoder reranker (e.g., `bge-reranker`).
2. **Multi-Format Document Ingestion:** Support PDF manuals (with OCR for scanned schematics), DOCX SOPs, tables, and SharePoint/Confluence connectors while preserving page and section numbers.
3. **Document Versioning & Lifecycle:** Track manual revision numbers, equipment models, and effective dates so retired procedures are never retrieved; use metadata filtering by machine ID.
4. **Automated RAG Evaluation:** Run regression suites with **RAGAS** or **TruLens** measuring faithfulness, answer relevance, context precision, and context recall whenever documents or prompts change.
5. **Scalable Vector Store & Streaming Logs:** Move from local ChromaDB + JSON file logs to a managed vector database (Qdrant / pgvector / Pinecone) and append-only structured logging (PostgreSQL, OpenTelemetry, or LangSmith).
6. **Security & Prompt Injection Defense:** Sanitize user queries and uploaded documents, apply document-level access permissions, and enforce API rate limits.
7. **Deployment & CI/CD:** Containerize with Docker, run `pytest` automatically via GitHub Actions, manage secrets via a vault (AWS Secrets Manager / Azure Key Vault), and add automated backups.
