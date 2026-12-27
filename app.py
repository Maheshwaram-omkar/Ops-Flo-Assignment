"""
app.py
------
Unified Streamlit Industrial AI Dashboard for the OpsFlo AI Developer Intern
Technical Assessment.

Includes ONLY the two selected tasks:
- Task 1: Intelligent Maintenance Agent (Agentic AI + SQLite)
- Task 4: Retrieval-Based AI Assistant (RAG with LangChain + ChromaDB)

Run from inside opsflo-ai-assignment/:
    streamlit run app.py
"""

from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
import streamlit as st
from pydantic import ValidationError

from task1_maintenance_agent.classifier import (
    DEFAULT_GEMINI_MODEL,
    MaintenanceClassifierError,
    MissingAPIKeyError,
    classify_complaint,
    classify_with_rules,
    get_gemini_api_key,
)
from task1_maintenance_agent.database import MaintenanceDatabase
from task1_maintenance_agent.models import ALLOWED_CATEGORIES, ALLOWED_PRIORITIES
from task4_rag_assistant.chunking import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from task4_rag_assistant.document_loader import DEFAULT_DOCUMENTS_DIR, load_documents
from task4_rag_assistant.embeddings import DEFAULT_EMBEDDING_MODEL, get_embedding_model
from task4_rag_assistant.llm_handler import (
    DEFAULT_LOG_PATH,
    MissingRAGAPIKeyError,
    RAGLLMError,
    load_retrieval_logs,
)
from task4_rag_assistant.main import ensure_indexed, run_rag_pipeline
from task4_rag_assistant.retriever import DEFAULT_MIN_SIMILARITY, DEFAULT_TOP_K


# ------------------------------------------------------------------------------
# Page configuration & cached resources
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="OpsFlo industrial AI dashboard",
    page_icon=":material/precision_manufacturing:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def get_database() -> MaintenanceDatabase:
    """Create and reuse a single SQLite database manager."""
    return MaintenanceDatabase()


@st.cache_resource(show_spinner="Loading local embedding model (all-MiniLM-L6-v2)...")
def load_cached_embedder():
    """Load the Sentence Transformers model once per server process."""
    return get_embedding_model(DEFAULT_EMBEDDING_MODEL)


def init_session_state() -> None:
    """Initialize all session state keys in one predictable place."""
    defaults = {
        "complaint_input": "",
        "last_task1_output": None,
        "rag_question_input": "",
        "last_task4_output": None,
        "demo_offline_mode": False,
        "rag_index_status": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def set_example_complaint(text: str) -> None:
    st.session_state.complaint_input = text


def set_example_question(text: str) -> None:
    st.session_state.rag_question_input = text


def priority_badge_markdown(priority: str) -> str:
    """Pair color with icon and text so meaning never relies on color alone."""
    mapping = {
        "High": ":red-badge[:material/error: High priority]",
        "Medium": ":orange-badge[:material/warning: Medium priority]",
        "Low": ":green-badge[:material/check_circle: Low priority]",
    }
    return mapping.get(priority, f":gray-badge[{priority}]")


def category_badge_markdown(category: str) -> str:
    mapping = {
        "Electrical": ":blue-badge[:material/bolt: Electrical]",
        "Mechanical": ":violet-badge[:material/settings: Mechanical]",
        "Sensor": ":orange-badge[:material/sensors: Sensor]",
        "Unknown": ":gray-badge[:material/help: Unknown]",
    }
    return mapping.get(category, f":gray-badge[{category}]")


init_session_state()

# Reload .env from project root when no key is loaded yet so newly saved keys
# work on the next rerun (even if Streamlit was started from another directory).
ENV_FILE_PATH = Path(__file__).resolve().parent / ".env"
if not get_gemini_api_key() and ENV_FILE_PATH.exists():
    load_dotenv(dotenv_path=ENV_FILE_PATH, override=True)

db = get_database()
api_key_configured = get_gemini_api_key() is not None


# ------------------------------------------------------------------------------
# Sidebar: navigation, configuration status, and offline demo toggle
# ------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### :material/precision_manufacturing: OpsFlo AI")
    st.caption("AI Developer Intern assessment — Tasks 1 & 4")

    st.divider()

    st.markdown("**System status**")
    if api_key_configured:
        st.success(f"Gemini API key detected (`{DEFAULT_GEMINI_MODEL}`)", icon=":material/key:")
    else:
        st.warning(
            "No `GEMINI_API_KEY` found in `.env` or environment variables. "
            "Add your key from Google AI Studio to enable live LLM responses.",
            icon=":material/key_off:",
        )

    st.divider()

    st.toggle(
        "Offline demo mode (no API key)",
        key="demo_offline_mode",
        help=(
            "Explicitly uses Task 1's keyword baseline and Task 4's extractive "
            "context-only preview so you can test SQLite, ChromaDB, and logging offline."
        ),
    )

    if st.session_state.demo_offline_mode:
        st.caption(
            ":material/info: Demo mode is active. Results are clearly labeled as "
            "non-LLM baseline / excerpt previews."
        )

    st.divider()

    st.markdown("**Configuration summary**")
    st.caption(
        f"- Database: `database/maintenance.db`\n"
        f"- Vector DB: `vector_db/` (ChromaDB)\n"
        f"- Embeddings: `{DEFAULT_EMBEDDING_MODEL}`\n"
        f"- Chunking: `{DEFAULT_CHUNK_SIZE}` chars / `{DEFAULT_CHUNK_OVERLAP}` overlap\n"
        f"- Retrieval: Top `{DEFAULT_TOP_K}` chunks (min sim `{DEFAULT_MIN_SIMILARITY}`)\n"
        f"- RAG Logs: `logs/retrieval_logs.json`"
    )

    with st.expander("How to configure Gemini API key"):
        st.markdown(
            "1. Get a free key at [Google AI Studio](https://aistudio.google.com/).\n"
            "2. Copy `.env.example` to `.env` in `opsflo-ai-assignment/`.\n"
            "3. Set `GEMINI_API_KEY=your_actual_key`.\n"
            "4. Restart `streamlit run app.py`."
        )


# ------------------------------------------------------------------------------
# Main header & top-level section navigation
# ------------------------------------------------------------------------------
st.title("OpsFlo industrial AI dashboard", icon=":material/factory:", anchor=False)
st.caption(
    "Structured maintenance complaint triage with SQLite storage (Task 1) "
    "and grounded document Q&A with ChromaDB RAG (Task 4)."
)

active_section = st.segmented_control(
    "Select assessment module",
    options=[
        "Maintenance agent (Task 1)",
        "RAG maintenance assistant (Task 4)",
    ],
    default="Maintenance agent (Task 1)",
    required=True,
    key="active_section",
    label_visibility="collapsed",
)

st.divider()


# ==============================================================================
# SECTION 1: TASK 1 — INTELLIGENT MAINTENANCE AGENT
# ==============================================================================
if active_section == "Maintenance agent (Task 1)":
    stats = db.get_summary_stats()
    cat_counts = stats["by_category"]

    st.subheader("Intelligent maintenance agent", anchor=False)
    st.caption(
        "Submit a natural-language equipment complaint. The agent classifies it into "
        "Electrical, Mechanical, Sensor, or Unknown, assigns Low/Medium/High priority, "
        "validates the JSON with Pydantic, and saves it to SQLite."
    )

    # KPI summary strip
    with st.container(horizontal=True):
        st.metric("Total complaints", int(stats["total"]), border=True)
        st.metric("High priority", int(stats["high_priority"]), border=True)
        st.metric("Electrical", int(cat_counts.get("Electrical", 0)), border=True)
        st.metric("Mechanical", int(cat_counts.get("Mechanical", 0)), border=True)
        st.metric("Sensor / Unknown", int(cat_counts.get("Sensor", 0)) + int(cat_counts.get("Unknown", 0)), border=True)

    # Quick-fill examples for effortless testing
    st.markdown("**Try a sample complaint**")
    sample_complaints = [
        "Motor wiring is damaged.",
        "Conveyor belt is making unusual noise.",
        "Temperature sensor is not responding.",
        "Machine stopped due to overheating.",
        "Something is wrong with the machine.",
    ]
    with st.container(horizontal=True):
        for idx, sample in enumerate(sample_complaints):
            st.button(
                sample,
                key=f"sample_complaint_{idx}",
                type="secondary",
                size="small",
                on_click=set_example_complaint,
                args=(sample,),
            )

    left_col, right_col = st.columns([1.15, 1], gap="medium")

    with left_col:
        with st.card("Submit complaint", icon=":material/edit_note:"):
            with st.form("maintenance_complaint_form", clear_on_submit=False):
                complaint_text = st.text_area(
                    "Describe the equipment maintenance issue",
                    key="complaint_input",
                    height=130,
                    placeholder="Example: The drive motor is overheating and emitting a burning smell.",
                    help="Include equipment name, symptoms, and whether production has stopped.",
                )
                submitted = st.form_submit_button(
                    "Analyze complaint",
                    type="primary",
                    icon=":material/analytics:",
                    width="stretch",
                )

            if submitted:
                use_rules = bool(st.session_state.demo_offline_mode)
                spinner_label = (
                    "Classifying with offline rule-based baseline..."
                    if use_rules
                    else "Analyzing complaint with Gemini LLM and validating JSON..."
                )
                with st.spinner(spinner_label):
                    try:
                        if use_rules:
                            classification = classify_with_rules(complaint_text)
                            mode = "rule_based_baseline"
                        else:
                            classification = classify_complaint(complaint_text)
                            mode = "gemini_llm"

                        saved_record = db.insert_complaint(classification)
                        st.session_state.last_task1_output = {
                            "required_json": classification.to_required_json(),
                            "full_details": classification.to_full_dict(),
                            "record": saved_record.model_dump(),
                            "mode": mode,
                        }
                        st.rerun()
                    except ValidationError as exc:
                        st.error(
                            f"Please enter a valid complaint (at least 3 non-blank characters). Details: {exc.errors()[0]['msg']}",
                            title="Invalid complaint input",
                            icon=":material/error:",
                        )
                    except MissingAPIKeyError as exc:
                        st.error(
                            f"{exc}\n\nEnable **Offline demo mode (no API key)** in the sidebar "
                            "if you want to test SQLite storage before adding a key.",
                            title="Gemini API key not configured",
                            icon=":material/key_off:",
                        )
                    except MaintenanceClassifierError as exc:
                        st.error(str(exc), title="Classification failed", icon=":material/warning:")
                    except RuntimeError as exc:
                        st.error(str(exc), title="Database error", icon=":material/database:")

    with right_col:
        with st.card("Latest classification result", icon=":material/task_alt:"):
            output = st.session_state.last_task1_output
            if output is None:
                st.info(
                    "Submit a complaint on the left to inspect its validated category, "
                    "priority, structured JSON, and SQLite confirmation.",
                    icon=":material/info:",
                )
            else:
                rec = output["record"]
                details = output["full_details"]
                mode_label = (
                    "Offline rule-based baseline"
                    if output["mode"] == "rule_based_baseline"
                    else "Gemini LLM (Pydantic validated)"
                )

                st.success(
                    f"Record **ID #{rec['id']}** committed to `database/maintenance.db` "
                    f"at `{rec['created_at']}` ({mode_label}).",
                    title="Stored in SQLite database",
                    icon=":material/database:",
                )

                with st.container(horizontal=True):
                    st.markdown(category_badge_markdown(rec["category"]))
                    st.markdown(priority_badge_markdown(rec["priority"]))

                if details.get("reason"):
                    st.markdown(f"**Reasoning:** {details['reason']}")
                if details.get("recommended_action"):
                    st.markdown(f"**Recommended action:** {details['recommended_action']}")

                st.markdown("**Structured JSON output (assignment schema)**")
                st.json(output["required_json"])

    st.subheader("Maintenance complaint history", anchor=False)

    all_records = db.get_all_complaints()
    if not all_records:
        st.info("No complaints have been stored yet. Analyze a complaint above to populate the history table.")
    else:
        df = pd.DataFrame([r.model_dump() for r in all_records])

        filter_col1, filter_col2 = st.columns(2)
        with filter_col1:
            selected_categories = st.pills(
                "Filter by category",
                options=list(ALLOWED_CATEGORIES),
                selection_mode="multi",
                key="filter_categories",
            )
        with filter_col2:
            selected_priorities = st.pills(
                "Filter by priority",
                options=list(ALLOWED_PRIORITIES),
                selection_mode="multi",
                key="filter_priorities",
            )

        filtered_df = df.copy()
        if selected_categories:
            filtered_df = filtered_df[filtered_df["category"].isin(selected_categories)]
        if selected_priorities:
            filtered_df = filtered_df[filtered_df["priority"].isin(selected_priorities)]

        hist_col, chart_col = st.columns([1.6, 1], gap="medium")
        with hist_col:
            with st.card(f"Saved records ({len(filtered_df)} of {len(df)})", icon=":material/table_rows:"):
                st.dataframe(
                    filtered_df,
                    hide_index=True,
                    width="stretch",
                    alt="Historical maintenance complaints stored in SQLite with category, priority, and timestamp",
                    column_config={
                        "id": st.column_config.NumberColumn("ID", format="%d", width="small"),
                        "complaint": st.column_config.TextColumn("Complaint", width="large"),
                        "category": st.column_config.TextColumn("Category", width="small"),
                        "priority": st.column_config.TextColumn("Priority", width="small"),
                        "created_at": st.column_config.TextColumn("Created at", width="medium"),
                    },
                )
        with chart_col:
            with st.card("Complaints by category", icon=":material/bar_chart:"):
                chart_df = (
                    filtered_df.groupby("category", as_index=False)
                    .size()
                    .rename(columns={"size": "count"})
                )
                st.bar_chart(
                    chart_df,
                    x="category",
                    y="count",
                    alt="Number of logged maintenance complaints grouped by Electrical, Mechanical, Sensor, and Unknown categories",
                )


# ==============================================================================
# SECTION 2: TASK 4 — RETRIEVAL-BASED AI ASSISTANT (RAG)
# ==============================================================================
else:
    st.subheader("RAG maintenance assistant", anchor=False)
    st.caption(
        "Ask questions grounded strictly in the 5 industrial maintenance documents inside "
        "`documents/`. Answers cite retrieved chunks and refuse unsupported questions."
    )

    # Knowledge base status & rebuild control
    doc_files = sorted(Path(DEFAULT_DOCUMENTS_DIR).glob("*.txt"))
    with st.container(border=True):
        info_col, action_col = st.columns([3, 1], vertical_alignment="center")
        with info_col:
            st.markdown(
                f"**Knowledge base:** {len(doc_files)} text manuals loaded from `documents/` · "
                f"Chunking: `{DEFAULT_CHUNK_SIZE}` chars / `{DEFAULT_CHUNK_OVERLAP}` overlap · "
                f"Retriever: top `k={DEFAULT_TOP_K}` (ChromaDB cosine similarity)"
            )
            st.caption("Sources: " + ", ".join(f"`{p.name}`" for p in doc_files))
        with action_col:
            rebuild_clicked = st.button(
                "Rebuild vector index",
                icon=":material/sync:",
                width="stretch",
                help="Re-chunk all documents, regenerate embeddings, and overwrite ChromaDB.",
            )

        if rebuild_clicked:
            with st.spinner("Rebuilding ChromaDB index with Sentence Transformers..."):
                try:
                    embedder = load_cached_embedder()
                    manager, chunk_count = ensure_indexed(
                        force_rebuild=True,
                        embedding_model=embedder,
                    )
                    st.session_state.rag_index_status = (
                        f"Successfully indexed {chunk_count} chunks from "
                        f"{len(manager.get_all_sources())} documents."
                    )
                except Exception as exc:
                    st.error(str(exc), title="Indexing failed", icon=":material/error:")

        if st.session_state.rag_index_status:
            st.success(st.session_state.rag_index_status, icon=":material/check_circle:")

    # Quick test questions (supported + unsupported)
    st.markdown("**Try a sample question**")
    sample_questions = [
        "How do I inspect a conveyor belt?",
        "What causes unusual machine vibration?",
        "What safety steps must I take before repairs?",
        "How often should sensors be calibrated?",
        "Who invented the telephone?",
    ]
    with st.container(horizontal=True):
        for idx, q in enumerate(sample_questions):
            st.button(
                q,
                key=f"sample_question_{idx}",
                type="secondary",
                size="small",
                on_click=set_example_question,
                args=(q,),
            )

    with st.card("Ask a maintenance question", icon=":material/question_answer:"):
        with st.form("rag_question_form", clear_on_submit=False):
            user_question = st.text_input(
                "Enter your question about industrial maintenance, safety, or troubleshooting",
                key="rag_question_input",
                placeholder="Example: What should I do if the conveyor belt starts vibrating?",
            )
            ask_clicked = st.form_submit_button(
                "Ask AI",
                type="primary",
                icon=":material/search:",
                width="stretch",
            )

        if ask_clicked:
            if not user_question or not user_question.strip():
                st.error(
                    "Please enter a maintenance question before clicking Ask AI.",
                    title="Empty question",
                    icon=":material/error:",
                )
            else:
                offline_mode = bool(st.session_state.demo_offline_mode)
                with st.spinner("Embedding query, searching ChromaDB, and generating grounded answer..."):
                    try:
                        embedder = load_cached_embedder()
                        rag_result = run_rag_pipeline(
                            query=user_question,
                            top_k=DEFAULT_TOP_K,
                            min_similarity=DEFAULT_MIN_SIMILARITY,
                            embedding_model=embedder,
                            offline_preview=offline_mode,
                            save_log=True,
                        )
                        st.session_state.last_task4_output = rag_result
                    except MissingRAGAPIKeyError as exc:
                        st.error(
                            f"{exc}\n\nEnable **Offline demo mode (no API key)** in the sidebar "
                            "to preview ChromaDB retrieval and logging without a key.",
                            title="Gemini API key not configured",
                            icon=":material/key_off:",
                        )
                    except (ValueError, RAGLLMError, RuntimeError) as exc:
                        st.error(str(exc), title="RAG query failed", icon=":material/warning:")

    # Display generated answer & retrieved chunks
    rag_output = st.session_state.last_task4_output
    if rag_output is not None:
        st.subheader("Generated answer", anchor=False)
        with st.container(border=True):
            if not rag_output["context_sufficient"]:
                st.warning(
                    "Top retrieved similarity score fell below the grounding threshold "
                    f"({DEFAULT_MIN_SIMILARITY:.2f}). Refused to hallucinate an answer.",
                    title="Insufficient knowledge base context",
                    icon=":material/shield:",
                )
            elif rag_output["mode"] == "offline_context_preview":
                st.info(
                    "Showing an extractive preview from the top retrieved chunk (no LLM called).",
                    icon=":material/info:",
                )
            st.markdown(rag_output["answer"])
            st.caption(
                f"Query: \"{rag_output['user_query']}\" · "
                f"Logged to `logs/retrieval_logs.json` · "
                f"Indexed chunks: {rag_output['indexed_chunks']}"
            )

        st.subheader(f"Retrieved document chunks (Top {len(rag_output['retrieved_chunks'])})", anchor=False)
        chunk_cols = st.columns(len(rag_output["retrieved_chunks"]))
        for col, chunk in zip(chunk_cols, rag_output["retrieved_chunks"]):
            with col:
                score = float(chunk["similarity_score"])
                relevance_tag = (
                    ":green-badge[Relevant]"
                    if score >= DEFAULT_MIN_SIMILARITY
                    else ":gray-badge[Low match]"
                )
                with st.card(
                    f"Rank #{chunk['rank']} · {chunk['source']}",
                    icon=":material/description:",
                    caption=f"Similarity score: {score:.4f} · {chunk['chunk_id']}",
                ):
                    st.markdown(relevance_tag)
                    st.text(chunk["chunk_text"])

    # Retrieval logs viewer (lazy-loaded only when expanded)
    logs_expander = st.expander(
        "View saved retrieval logs (`logs/retrieval_logs.json`)",
        icon=":material/history:",
        on_change="rerun",
    )
    if logs_expander.open:
        with logs_expander:
            logs = load_retrieval_logs(DEFAULT_LOG_PATH)
            if not logs:
                st.info("No retrieval logs recorded yet. Ask a question above to create your first log entry.")
            else:
                st.caption(f"Showing most recent {min(len(logs), 15)} of {len(logs)} logged queries.")
                log_rows = [
                    {
                        "timestamp": entry.get("timestamp", ""),
                        "user_query": entry.get("user_query", ""),
                        "mode": entry.get("mode", ""),
                        "context_sufficient": entry.get("context_sufficient", False),
                        "top_source": (
                            entry["retrieved_chunks"][0].get("source", "")
                            if entry.get("retrieved_chunks")
                            else ""
                        ),
                        "top_score": (
                            entry["retrieved_chunks"][0].get("similarity_score", 0.0)
                            if entry.get("retrieved_chunks")
                            else 0.0
                        ),
                    }
                    for entry in reversed(logs[-15:])
                ]
                st.dataframe(
                    pd.DataFrame(log_rows),
                    hide_index=True,
                    width="stretch",
                    alt="Recent RAG retrieval logs showing query, mode, top source document, and similarity score",
                )
                with st.popover("Inspect latest raw JSON log", icon=":material/data_object:"):
                    st.json(logs[-1])
