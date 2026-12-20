"""Streamlit UI for Contexta — Agentic RAG Knowledge Assistant.

Redesign goals:
- One clear path: add sources -> pick what to include -> ask -> review
- Section navigation instead of nested tabs (and buttons can jump between sections)
- Agent internals (routing, evaluation) tucked into a per-answer "How this answer was produced"
- Citations shown as chips under each answer
- Helpful empty states, suggested questions, spinners, and approval flow in context
- Highlighter-on-notebook-paper theme: dot-grid paper, ink lines, yellow highlighter actions,
  answers in a reading serif with highlighted margin notes for sources
"""

from __future__ import annotations

from datetime import datetime
from html import escape
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

# ---------------------------------------------------------------------------
# Backend (LangGraph agent) integration
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.app.graph.build_graph import ContextaGraph  # noqa: E402
from backend.app.embeddings.embedding_model import EmbeddingModel  # noqa: E402
from backend.app.generation.document_comparator import DocumentComparator  # noqa: E402
from backend.app.generation.flashcard_generator import FlashcardGenerator  # noqa: E402
from backend.app.generation.knowledge_map import build_knowledge_map  # noqa: E402
from backend.app.generation.notebook_documents import (  # noqa: E402
    load_notebook_documents,
)
from backend.app.generation.quiz_generator import QuizGenerator  # noqa: E402
from backend.app.generation.summarizer import DocumentSummarizer  # noqa: E402
from backend.app.ingestion.document_ingestor import (  # noqa: E402
    ingest_uploaded_document,
)
from backend.app.vectorstore.chroma_store import ChromaStore  # noqa: E402


@st.cache_resource
def get_ctx_graph() -> ContextaGraph:
    """Build and cache the LangGraph agent for the session."""
    return ContextaGraph()


@st.cache_resource
def get_vector_store() -> ChromaStore:
    """Provide persistent notebook storage independently from model loading."""
    return ChromaStore()


@st.cache_resource
def get_ingestion_resources() -> tuple[ChromaStore, EmbeddingModel]:
    """Provide ingestion resources when the LLM graph is not configured."""
    return get_vector_store(), EmbeddingModel()


def agent_thread_id(active_notebook: str, epoch: int = 0) -> str:
    safe = "".join(
        c if c.isalnum() or c in ("-", "_") else "-" for c in active_notebook.strip()
    )
    return f"ctx-{safe.lower()}-{epoch}"


st.set_page_config(
    page_title="Contexta | Student Learning Assistant",
    page_icon="✳",
    layout="wide",
    initial_sidebar_state="expanded",
)

SECTIONS = ["Chat", "Sources", "Study tools", "Knowledge map"]
CATEGORIES = ["Course", "Lecture Notes", "Exam Prep", "Other"]
SUGGESTED_PROMPTS = [
    "Summarize this lecture and list the key takeaways",
    "Explain this concept using only my course materials",
    "Create a quick revision checklist for this topic",
]
ROUTE_LABELS = {
    "retrieval": "Searched your documents",
    "expanded_retrieval": "Expanded search for a complex question",
    "general_conversation": "General conversation (no documents searched)",
    "documents_required": "Course documents are needed for this question",
    "out_of_scope": "Question is outside your documents",
    "clarification": "Needed a clearer question",
}

# ---------------------------------------------------------------------------
# THEME
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,400..800&family=Newsreader:opsz,wght@6..72,400..600&display=swap');

    :root {
        --paper: #f4f5f9;
        --dots: #cfd4e2;
        --surface: #ffffff;
        --ink: #12141c;
        --ink-2: #4b5263;
        --muted: #7c8294;
        --line: #d8dbe6;
        --hl: #7ee2b8;
        --hl-soft: #e3f8ef;
        --cobalt: #2b44ff;
        --cobalt-soft: #e8ebff;
        --danger: #c42b1c;
        --c-research: #2b44ff;
        --c-finance: #0e9f6e;
        --c-healthcare: #f25c54;
        --c-policy: #9b51e0;
        --c-other: #12141c;
        --ui: "Bricolage Grotesque", system-ui, -apple-system, "Segoe UI", sans-serif;
        --read: "Newsreader", Georgia, "Times New Roman", serif;
    }

    .stApp { background: var(--paper); color: var(--ink); }
    [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background-color: var(--paper);
        background-image: radial-gradient(circle at 1px 1px, var(--dots) 1px, transparent 0);
        background-size: 24px 24px;
        color: var(--ink);
    }
    .stApp, .stApp button, .stApp input, .stApp textarea, .stApp select { font-family: var(--ui); }

    header[data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbarActions"], [data-testid="stAppDeployButton"],
    button[data-testid="stMainMenuButton"], footer { display: none !important; }

    .block-container { max-width: 1120px; padding: 2.25rem 2rem 6rem; }

    h1, h2, h3, h4 { color: var(--ink); font-family: var(--ui); letter-spacing: -0.02em; font-weight: 700; }
    .page-title { font-family: var(--ui); font-size: 2.4rem; font-weight: 700; letter-spacing: -0.035em; line-height: 1.08; color: var(--ink); margin: 0 0 0.3rem; }
    .page-sub { color: var(--ink-2); font-size: 0.98rem; margin: 0 0 1rem; }
    [data-testid="stCaptionContainer"] { color: var(--muted); }
    .stApp :focus-visible { outline: 2px solid var(--cobalt) !important; outline-offset: 2px; }

    /* ---- Buttons: quiet by default, highlighter "stickers" for the main action ---- */
    [data-testid="stMain"] [data-testid="stButton"] button,
    [data-testid="stMain"] [data-testid="stDownloadButton"] button,
    [data-testid="stMain"] [data-testid="stPopover"] button {
        background: var(--surface);
        color: var(--ink);
        border: 1px solid #c5cad9;
        border-radius: 10px;
        font-weight: 600;
        font-size: 0.92rem;
        min-height: 2.5rem;
        box-shadow: none;
        transition: border-color 120ms ease, transform 120ms ease, box-shadow 120ms ease;
    }
    [data-testid="stMain"] button p { color: inherit; }
    [data-testid="stMain"] [data-testid="stButton"] button:hover,
    [data-testid="stMain"] [data-testid="stDownloadButton"] button:hover,
    [data-testid="stMain"] [data-testid="stPopover"] button:hover { border-color: var(--ink); color: var(--ink); background: var(--surface); }
    [data-testid="stMain"] button[kind="primary"],
    [data-testid="stMain"] button[data-testid="stBaseButton-primary"] {
        background: var(--hl);
        color: var(--ink);
        border: 1.5px solid var(--ink);
        box-shadow: 2px 2px 0 var(--ink);
        font-weight: 700;
    }
    [data-testid="stMain"] button[kind="primary"]:hover,
    [data-testid="stMain"] button[data-testid="stBaseButton-primary"]:hover {
        background: var(--hl); color: var(--ink); border-color: var(--ink);
        transform: translate(-1px, -1px); box-shadow: 3px 3px 0 var(--ink);
    }
    [data-testid="stMain"] button[kind="primary"]:active,
    [data-testid="stMain"] button[data-testid="stBaseButton-primary"]:active {
        transform: translate(2px, 2px); box-shadow: 0 0 0 var(--ink);
    }

    [data-testid="stTextInput"] input,
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stMultiSelect"] [data-baseweb="select"] > div {
        background: var(--surface); border-radius: 10px; border-color: #c5cad9;
    }
    [data-testid="stVerticalBlockBorderWrapper"] { background: var(--surface); border-radius: 12px; border-color: var(--line); }

    [data-testid="stSegmentedControl"] { margin: 0.25rem 0 1.5rem; }
    [data-testid="stSegmentedControl"] button { font-family: var(--ui); font-weight: 600; }

    /* ---- Sidebar: light paper, notebooks as colored spines ---- */
    [data-testid="stSidebar"] {
        background: #eceef6;
        border-right: 1.5px solid var(--ink);
        min-width: 270px !important; width: 270px !important;
    }
    [data-testid="stSidebar"] * { color: var(--ink); }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.2rem; }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: var(--muted); font-size: 0.8rem; padding: 1rem 0.5rem 0.2rem; margin: 0; }
    .brand { display: flex; align-items: center; gap: 0.65rem; padding: 0.4rem 0.5rem 1.1rem; }
    .brand-name {
        display: inline-block;
        font-family: var(--ui); font-size: 1.65rem; font-weight: 800; letter-spacing: -0.05em; line-height: 1.05;
        background: linear-gradient(transparent 60%, var(--hl) 60%);
        padding: 0 0.15rem;
    }
    .brand-tag { font-size: 0.76rem; color: var(--ink-2) !important; margin-top: 0.3rem; }

    [data-testid="stSidebar"] [data-testid="stButton"] button {
        width: 100%; justify-content: flex-start; text-align: left;
        background: transparent; border: 0; border-left: 4px solid transparent;
        border-radius: 0 10px 10px 0;
        font-size: 0.93rem; font-weight: 500; min-height: 2.35rem; padding: 0.35rem 0.75rem; box-shadow: none;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button:hover { background: #ffffff; }
    [data-testid="stSidebar"] button[kind="primary"],
    [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] { background: #ffffff; font-weight: 700; }
    [data-testid="stSidebar"] button[kind="primary"] p,
    [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] p {
        display: inline; background: linear-gradient(transparent 58%, var(--hl) 58%);
    }
    .st-key-sb-new button {
        background: var(--hl) !important; border: 1.5px solid var(--ink) !important; border-radius: 10px !important;
        box-shadow: 2px 2px 0 var(--ink) !important; justify-content: center !important; font-weight: 700 !important; margin: 0 0 0.5rem;
    }
    [class*="st-key-sidebar-nb-research-"] button { border-left-color: var(--c-research); }
    [class*="st-key-sidebar-nb-finance-"] button { border-left-color: var(--c-finance); }
    [class*="st-key-sidebar-nb-healthcare-"] button { border-left-color: var(--c-healthcare); }
    [class*="st-key-sidebar-nb-policy-"] button { border-left-color: var(--c-policy); }
    [class*="st-key-sidebar-nb-other-"] button { border-left-color: var(--c-other); }
    [data-testid="stSidebar"] [data-testid="stTextInput"] input { background: #fff; border: 1px solid #c5cad9; }

    /* ---- Notebook shelf: each card has a spine in its category color ---- */
    [class*="st-key-nbcard-"] { padding: 0.3rem 0.25rem 0.3rem 0.75rem; box-shadow: inset 7px 0 0 var(--c-other); border-radius: 12px; }
    [class*="st-key-nbcard-research-"] { box-shadow: inset 7px 0 0 var(--c-research); }
    [class*="st-key-nbcard-finance-"] { box-shadow: inset 7px 0 0 var(--c-finance); }
    [class*="st-key-nbcard-healthcare-"] { box-shadow: inset 7px 0 0 var(--c-healthcare); }
    [class*="st-key-nbcard-policy-"] { box-shadow: inset 7px 0 0 var(--c-policy); }
    .nb-title { font-family: var(--ui); font-size: 1.3rem; font-weight: 700; letter-spacing: -0.025em; color: var(--ink); line-height: 1.15; }
    .nb-meta { color: var(--ink-2); font-size: 0.86rem; margin: 0.4rem 0 0.35rem; }
    .nb-preview { font-family: var(--read); color: var(--ink-2); font-size: 0.98rem; line-height: 1.5; min-height: 2.9rem; margin-bottom: 0.8rem; }
    .tag { display: inline-block; font-size: 0.76rem; font-weight: 600; padding: 0.1rem 0.55rem; border-radius: 6px; background: #eef0f7; color: var(--ink-2); margin: 0.4rem 0.3rem 0 0; }
    .tag-status { background: var(--hl-soft); color: var(--ink); }

    /* ---- Chat reads like notebook entries: question, then answer with margin notes ---- */
    [data-testid="stChatMessage"] { background: transparent; border: 0; padding: 0.5rem 0 0.9rem; margin: 0; }
    [data-testid="stChatMessage"] [data-testid^="stChatMessageAvatar"] { display: none; }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { border-top: 1.5px dashed #b9bfd1; padding-top: 1.1rem; }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p {
        font-family: var(--ui); font-size: 1.4rem; font-weight: 700; letter-spacing: -0.02em; line-height: 1.3; color: var(--ink);
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p::before { content: "Q  "; color: var(--cobalt); }
    [data-testid="stChatMessage"]:not(:has([data-testid="stChatMessageAvatarUser"])) [data-testid="stMarkdownContainer"] p,
    [data-testid="stChatMessage"]:not(:has([data-testid="stChatMessageAvatarUser"])) [data-testid="stMarkdownContainer"] li {
        font-family: var(--read); font-size: 1.12rem; line-height: 1.72; color: #1c1f2a;
    }
    [data-testid="stChatInput"] {
        background: var(--surface); border: 1.5px solid var(--ink); border-radius: 12px; box-shadow: 3px 3px 0 var(--ink);
    }
    [data-testid="stChatInput"]:focus-within { border-color: var(--cobalt); box-shadow: 3px 3px 0 var(--cobalt); }

    .margin-head { font-size: 0.82rem; font-weight: 600; color: var(--ink-2); margin: 0.3rem 0 0.55rem; }
    .note { font-family: var(--ui); font-size: 0.84rem; line-height: 1.4; color: var(--ink); background: var(--hl-soft); border-left: 4px solid var(--hl); border-radius: 2px 8px 8px 2px; padding: 0.5rem 0.65rem; margin-bottom: 0.5rem; }
    .note-n { display: inline-block; min-width: 1.25rem; height: 1.25rem; line-height: 1.25rem; text-align: center; border-radius: 50%; background: var(--ink); color: #fff; font-size: 0.72rem; font-weight: 700; margin-right: 0.45rem; }

    .approval { background: var(--hl-soft); border: 1.5px solid var(--ink); border-radius: 12px; padding: 0.85rem 1.1rem; color: var(--ink); font-size: 0.95rem; margin: 0.5rem 0 0.75rem; }
    .approval strong { color: var(--ink); }

    /* Suggested questions become index cards */
    [class*="st-key-suggest-"] button {
        min-height: 5.6rem; text-align: left; justify-content: flex-start; align-items: flex-start;
        padding: 0.9rem 1rem; font-family: var(--read); font-size: 1.05rem; font-weight: 500; line-height: 1.4; white-space: normal;
        background: var(--surface); border: 1px solid #c5cad9; border-top: 4px solid var(--hl); border-radius: 4px 4px 12px 12px;
    }
    [class*="st-key-suggest-"] button:hover { background: var(--hl-soft); border-color: var(--ink); border-top-color: var(--hl); }

    .empty { text-align: center; padding: 2.5rem 1rem 1.25rem; }
    .empty .mark { display: inline-grid; place-items: center; width: 2.9rem; height: 2.9rem; border-radius: 50%; background: var(--hl); border: 1.5px solid var(--ink); box-shadow: 2px 2px 0 var(--ink); font-weight: 800; font-size: 1.15rem; color: var(--ink); }
    .empty .head { font-family: var(--ui); font-size: 1.7rem; font-weight: 700; letter-spacing: -0.03em; margin: 0.9rem 0 0.35rem; color: var(--ink); }
    .empty .body { font-family: var(--read); color: var(--ink-2); max-width: 31rem; margin: 0 auto 1.1rem; font-size: 1.08rem; line-height: 1.6; }

    @media (max-width: 900px) {
        .block-container { padding: 1rem 1rem 6rem; }
        .page-title { font-size: 1.7rem; }
    }
    @media (prefers-reduced-motion: reduce) { * { transition: none !important; } }

    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------------------------
def initialize_state() -> None:
    ss = st.session_state
    raw = ss.get("notebooks")
    cleaned = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        cleaned.append({
            "name": name,
            "tags": list(item["tags"]) if isinstance(item.get("tags"), list) else [],
            "sources_count": item.get("sources_count", 0),
            "preview": item.get("preview", "No sources yet."),
            "status": item.get("status", "Ready for sources"),
        })

    # Sync notebooks that persist in ChromaDB but were lost from session_state
    # (e.g. after a Streamlit restart). Prevents "already exists" errors when
    # re-creating a notebook that survives in the vector store.
    try:
        store = get_vector_store()
        existing_chroma = set(store.list_notebooks())
        chroma_names = {nb["name"] for nb in cleaned}
        for name in sorted(existing_chroma - chroma_names):
            cleaned.append({
                "name": name,
                "tags": [],
                "sources_count": 0,
                "preview": "No documents yet. Add a PDF, PPTX, or TXT file to get started.",
                "status": "Ready for sources",
            })
    except Exception:  # noqa: BLE001
        # If the store isn't ready yet, skip syncing; it will be retried on next run.
        pass

    ss.notebooks = cleaned

    for key in (
        "sources_by_notebook",
        "selected_sources_by_notebook",
        "messages_by_notebook",
        "thread_titles",
        "study_outputs_by_notebook",
        "thread_epoch",
        "knowledge_map_data",
    ):
        if not isinstance(ss.get(key), dict):
            ss[key] = {}

    idx = ss.get("active_notebook_idx", 0)
    if not isinstance(idx, int) or not 0 <= idx < len(cleaned):
        idx = 0
    ss.active_notebook_idx = idx
    ss.setdefault("current_view", "library")
    ss.setdefault("workspace_section", "Chat")
    if not cleaned:
        ss.current_view = "library"


initialize_state()

has_notebooks = bool(st.session_state.notebooks)
active_notebook: Optional[str] = (
    st.session_state.notebooks[st.session_state.active_notebook_idx]["name"]
    if has_notebooks
    else None
)
sources: List[str] = (
    st.session_state.sources_by_notebook.setdefault(active_notebook, [])
    if active_notebook
    else []
)
selected_sources: List[str] = (
    [
        s
        for s in sources
        if s in st.session_state.selected_sources_by_notebook.get(active_notebook, [])
    ]
    if active_notebook
    else []
)

ctx_graph = None
graph_thread = None
if active_notebook:
    if "ctx_graph" not in st.session_state:
        try:
            with st.spinner("Preparing your workspace..."):
                st.session_state.ctx_graph = get_ctx_graph()
        except Exception as exc:  # noqa: BLE001
            st.session_state.ctx_graph = None
            st.session_state.llm_error = str(exc)
    ctx_graph = st.session_state.ctx_graph
    if ctx_graph is not None:
        graph_thread = agent_thread_id(
            active_notebook,
            st.session_state.thread_epoch.get(active_notebook, 0),
        )

# ---------------------------------------------------------------------------
# CALLBACKS & HELPERS
# ---------------------------------------------------------------------------
def _open_notebook(idx: int, section: str = "Chat") -> None:
    st.session_state.active_notebook_idx = idx
    st.session_state.current_view = "workspace"
    st.session_state.workspace_section = section


def _show_library() -> None:
    st.session_state.current_view = "library"


def _goto(section: str) -> None:
    st.session_state.workspace_section = section


def _queue_prompt(text: str) -> None:
    st.session_state.queued_prompt = text


def _delete_single_notebook(idx: int) -> None:
    """Delete one notebook from ChromaDB and session state."""
    nb_name = st.session_state.notebooks[idx]["name"]
    try:
        store = ctx_graph.vector_store if ctx_graph is not None else get_vector_store()
        store.delete_notebook(nb_name)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not delete “{nb_name}”: {exc}")
        return
    _remove_notebook_from_state(idx, nb_name)


def _delete_selected_notebooks() -> None:
    """Delete all notebooks currently in the delete_selection set."""
    to_delete = sorted(st.session_state.delete_selection, reverse=True)
    for idx in to_delete:
        nb_name = st.session_state.notebooks[idx]["name"]
        try:
            store = ctx_graph.vector_store if ctx_graph is not None else get_vector_store()
            store.delete_notebook(nb_name)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not delete “{nb_name}”: {exc}")
            continue
        _remove_notebook_from_state(idx, nb_name)


def _remove_notebook_from_state(idx: int, nb_name: str) -> None:
    """Remove a notebook from all session_state dicts and fix active index."""
    st.session_state.notebooks.pop(idx)
    st.session_state.sources_by_notebook.pop(nb_name, None)
    st.session_state.selected_sources_by_notebook.pop(nb_name, None)
    st.session_state.messages_by_notebook.pop(nb_name, None)
    st.session_state.thread_titles.pop(nb_name, None)
    st.session_state.thread_epoch.pop(nb_name, None)
    st.session_state.study_outputs_by_notebook.pop(nb_name, None)
    st.session_state.knowledge_map_data.pop(nb_name, None)

    # Fix active index if it pointed at a deleted notebook or is now out of range.
    active = st.session_state.active_notebook_idx
    if active == idx or active >= len(st.session_state.notebooks):
        st.session_state.active_notebook_idx = 0
        st.session_state.current_view = "library"

    st.toast(f"Deleted “{nb_name}”.")


def _chunk_sources(chunks: List[Dict[str, Any]]) -> List[str]:
    labels: List[str] = []
    for chunk in chunks[:5]:
        meta = chunk.get("metadata", {}) or {}
        name = meta.get("document_name") or meta.get("source") or "Unknown source"
        page = meta.get("page_number")
        label = f"{name}, p. {page}" if page is not None else str(name)
        if label not in labels:
            labels.append(label)
    return labels


def _assistant_message(result: Dict[str, Any], pending: bool = False) -> Dict[str, Any]:
    """Turn a graph result into a chat message (answer + citations + agent details)."""
    approval = result.get("approval_status")
    rejected = approval == "rejected"
    return {
        "role": "assistant",
        "content": (
            "This answer was rejected and discarded."
            if rejected
            else result.get("answer") or ""
        ),
        "sources": (
            []
            if rejected
            else _chunk_sources(result.get("retrieved_chunks", []) or [])
        ),
        "meta": {
            "route": result.get("route"),
            "complexity": result.get("complexity"),
            "data_source": result.get("data_source"),
            "path": result.get("retrieval_path", []) or [],
            "evaluation": result.get("answer_evaluation") or {},
            "approval": approval,
            "needs_rewrite": result.get("needs_rewrite"),
            "answer_retry_count": result.get("answer_retry_count", 0),
        },
        "_hitl_pending": pending,
    }


def _finalize_pending_message(result: Dict[str, Any], notebook_name: str) -> None:
    messages = st.session_state.messages_by_notebook.setdefault(notebook_name, [])
    new_message = _assistant_message(result)
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("_hitl_pending"):
            messages[index] = new_message
            return
    messages.append(new_message)


def render_meta(meta: Dict[str, Any]) -> None:
    lines = []
    if meta.get("route"):
        lines.append(f"**What happened:** {ROUTE_LABELS.get(meta['route'], meta['route'])}")
    if meta.get("complexity"):
        lines.append(f"**Query complexity:** {meta['complexity']}")
    if meta.get("data_source"):
        lines.append(f"**Data source:** {meta['data_source'].replace('_', ' ')}")
    if meta.get("path"):
        lines.append("**Steps:** " + " → ".join(str(p) for p in meta["path"]))
    ev = meta.get("evaluation") or {}
    if ev:
        verdict = "passed" if ev.get("passed") else "needs review"
        lines.append(
            f"**Quality check:** {verdict} · faithfulness {ev.get('faithfulness_score', '-')}"
            f" · relevance {ev.get('relevance_score', '-')}"
        )
    if meta.get("needs_rewrite"):
        lines.append("**Search refined:** your question was rewritten to find better passages.")
    if meta.get("answer_retry_count"):
        lines.append(f"**Answer retries:** {meta['answer_retry_count']}")
    approval = meta.get("approval")
    if approval == "pending":
        lines.append("**Workflow state:** Paused at human approval.")
    elif approval in ("approved", "rejected"):
        lines.append(f"**Workflow resumed:** answer {approval}.")
    if lines:
        with st.expander("How this answer was produced"):
            st.markdown("\n\n".join(lines))


def render_message(message: Dict[str, Any]) -> None:
    """Questions read like entries; answers carry their sources as margin notes."""
    meta = message.get("meta") or {}
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
            return
        cites = message.get("sources") or []
        if cites:
            body, margin = st.columns([5, 2], gap="large")
        else:
            body, margin = st.container(), None
        with body:
            st.markdown(message["content"] or "_No answer was generated._")
            if message.get("_hitl_pending"):
                st.caption(
                    "The graph is paused at its human-review interrupt."
                )
            elif meta.get("approval") == "approved":
                st.caption("Approved — the graph resumed and delivered this answer.")
            elif meta.get("approval") == "rejected":
                st.warning("Rejected — the graph resumed and discarded this answer.")
            if meta:
                render_meta(meta)
        if margin is not None:
            notes = "".join(
                f'<div class="note"><span class="note-n">{n}</span>{escape(c)}</div>'
                for n, c in enumerate(cites, start=1)
            )
            margin.markdown(
                f'<div class="margin-head">Where this came from</div>{notes}',
                unsafe_allow_html=True,
            )


def export_thread() -> str:
    lines = ["# Contexta conversation", ""]
    for message in st.session_state.messages_by_notebook.get(active_notebook, []):
        speaker = "You" if message["role"] == "user" else "Contexta"
        lines.extend([f"## {speaker}", "", message["content"], ""])
        if message.get("sources"):
            lines.extend(["**Sources:** " + "; ".join(message["sources"]), ""])
    lines.append(f"_Exported {datetime.now().astimezone().isoformat(timespec='minutes')}_")
    return "\n".join(lines)


def reset_conversation() -> None:
    nb = active_notebook
    st.session_state.messages_by_notebook[nb] = []
    st.session_state.thread_titles[nb] = "New conversation"
    # A new thread id gives the agent a clean memory for the new conversation.
    st.session_state.thread_epoch[nb] = st.session_state.thread_epoch.get(nb, 0) + 1
    st.session_state.pop("graph_result", None)
    st.toast("Started a new conversation.")


def empty_state(icon: str, head: str, body: str) -> None:
    st.markdown(
        f'<div class="empty"><div class="mark">{icon}</div>'
        f'<div class="head">{escape(head)}</div>'
        f'<div class="body">{escape(body)}</div></div>',
        unsafe_allow_html=True,
    )


@st.dialog("Rename conversation")
def rename_thread_dialog() -> None:
    new_title = st.text_input(
        "Title",
        value=st.session_state.thread_titles.get(active_notebook, ""),
        max_chars=80,
    )
    if st.button("Save name", type="primary", use_container_width=True):
        if new_title.strip():
            st.session_state.thread_titles[active_notebook] = new_title.strip()
            st.toast("Conversation renamed.")
        st.rerun()


@st.dialog("Create a notebook")
def create_notebook_dialog() -> None:
    st.caption("A notebook keeps related documents and conversations together.")
    with st.form("create-notebook-form"):
        name = st.text_input(
            "Notebook name", max_chars=60, placeholder="e.g. Climate policy research"
        )
        category = st.selectbox("Category", CATEGORIES)
        submitted = st.form_submit_button(
            "Create notebook", type="primary", use_container_width=True
        )
    if not submitted:
        return
    notebook_name = name.strip()
    existing = {nb["name"].casefold() for nb in st.session_state.notebooks}
    if not notebook_name:
        st.error("Enter a notebook name.")
        return
    if notebook_name.casefold() in existing:
        st.error("A notebook with that name already exists. Choose a different name.")
        return
    try:
        with st.spinner("Creating your notebook..."):
            store = ctx_graph.vector_store if ctx_graph is not None else get_vector_store()
            store.create_notebook(notebook_name)
    except Exception as exc:  # noqa: BLE001
        # ChromaDB persists across restarts. If the collection already exists
        # (e.g. after a Streamlit restart), load it into session_state instead
        # of erroring out.
        msg = str(exc)
        if "already exists" in msg.lower():
            try:
                store = ctx_graph.vector_store if ctx_graph is not None else get_vector_store()
                store.get_notebook(notebook_name)  # verify it exists
                st.session_state.notebooks.append({
                    "name": notebook_name,
                    "tags": [category],
                    "sources_count": 0,
                    "preview": "No documents yet. Add a PDF, PPTX, or TXT file to get started.",
                    "status": "Ready for sources",
                })
                st.session_state.sources_by_notebook[notebook_name] = []
                st.session_state.selected_sources_by_notebook[notebook_name] = []
                st.session_state.messages_by_notebook[notebook_name] = []
                st.session_state.thread_titles[notebook_name] = "New conversation"
                st.session_state.active_notebook_idx = len(st.session_state.notebooks) - 1
                st.session_state.current_view = "workspace"
                st.toast(f"Opened existing notebook “{notebook_name}”.")
                st.rerun()
            except Exception:
                st.error(f"Could not create the notebook: {exc}")
                return
        else:
            st.error(f"Could not create the notebook: {exc}")
            return

    st.session_state.notebooks.append({
        "name": notebook_name,
        "tags": [category],
        "sources_count": 0,
        "preview": "No documents yet. Add a PDF, PPTX, or TXT file to get started.",
        "status": "Ready for sources",
    })
    st.session_state.sources_by_notebook[notebook_name] = []
    st.session_state.selected_sources_by_notebook[notebook_name] = []
    st.session_state.messages_by_notebook[notebook_name] = []
    st.session_state.thread_titles[notebook_name] = "New conversation"
    st.session_state.active_notebook_idx = len(st.session_state.notebooks) - 1
    st.session_state.current_view = "workspace"
    st.session_state.workspace_section = "Sources"
    st.toast(f"Created “{notebook_name}”. Add your first document.")
    st.rerun()


# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
          <svg viewBox="0 0 32 32" width="30" height="30" aria-hidden="true">
            <g fill="none" stroke="#12141c" stroke-width="1.8">
              <path d="M7 8 16 15 25 8M7 8 9 23 16 15 23 24 25 8M9 23l14 1"/>
            </g>
            <g fill="#ffe14a" stroke="#12141c" stroke-width="1.8">
              <circle cx="7" cy="8" r="3"/><circle cx="25" cy="8" r="3"/>
              <circle cx="16" cy="15" r="3"/><circle cx="9" cy="23" r="3"/>
              <circle cx="23" cy="24" r="3"/>
            </g>
          </svg>
          <div>
            <div class="brand-name">contexta</div>
            <div class="brand-tag">Ask your documents anything</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("＋  New notebook", key="sb-new", use_container_width=True):
        create_notebook_dialog()

    st.button(
        "All notebooks",
        key="sb-library",
        on_click=_show_library,
        type="primary" if st.session_state.current_view == "library" else "secondary",
    )

    st.caption("Your notebooks")
    nb_query = ""
    if len(st.session_state.notebooks) > 6:
        nb_query = st.text_input(
            "Find a notebook",
            placeholder="Find a notebook",
            label_visibility="collapsed",
            key="sidebar-notebook-search",
        ).casefold().strip()
    if not st.session_state.notebooks:
        st.caption("No notebooks yet.")
    for idx, nb_item in enumerate(st.session_state.notebooks):
        if nb_query and nb_query not in nb_item["name"].casefold():
            continue
        is_active = (
            st.session_state.current_view == "workspace"
            and idx == st.session_state.active_notebook_idx
        )
        st.button(
            nb_item["name"],
            key=f"sidebar-nb-{(nb_item['tags'][0] if nb_item['tags'] else 'other').lower()}-{idx}",
            on_click=_open_notebook,
            args=(idx,),
            type="primary" if is_active else "secondary",
        )

# ---------------------------------------------------------------------------
# VIEW 1: LIBRARY
# ---------------------------------------------------------------------------
if st.session_state.current_view == "library":
    head_col, action_col = st.columns([7, 3], vertical_alignment="center")
    with head_col:
        total_sources = sum(
            len(st.session_state.sources_by_notebook.get(nb["name"], []))
            for nb in st.session_state.notebooks
        )
        st.markdown('<div class="page-title">Your shelf</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="page-sub">{len(st.session_state.notebooks)} notebooks · '
            f"{total_sources} documents</div>",
            unsafe_allow_html=True,
        )
    with action_col:
        if st.button("Create notebook", key="create-nb-btn", type="primary", use_container_width=True):
            create_notebook_dialog()

    # Delete selected notebooks
    if "delete_selection" not in st.session_state:
        st.session_state.delete_selection = set()
    if st.session_state.delete_selection:
        sel_names = [st.session_state.notebooks[i]["name"] for i in sorted(st.session_state.delete_selection)]
        d1, d2, d3 = st.columns([2, 6, 2])
        with d1:
            st.markdown(f"**{len(sel_names)} selected**")
        with d2:
            if st.button("Delete all", key="sel-all", use_container_width=True, type="primary"):
                st.session_state.delete_selection = {i for i in range(len(st.session_state.notebooks))}
                st.rerun()
        with d3:
            if st.button("Delete selected", key="del-sel", use_container_width=True, type="secondary"):
                _delete_selected_notebooks()
                st.session_state.delete_selection = set()
                st.rerun()

    if not st.session_state.notebooks:
        empty_state(
            "✳",
            "Start with a notebook",
            "Group related documents in a notebook, then ask questions and get "
            "answers with citations. Create your first one to begin.",
        )
    else:
        search_col, filter_col = st.columns([4, 6], vertical_alignment="center")
        with search_col:
            library_query = st.text_input(
                "Search notebooks",
                placeholder="Search by name, topic, or document",
                label_visibility="collapsed",
                key="library-search",
            ).casefold().strip()
        with filter_col:
            library_filter = st.pills(
                "Category",
                ["All", *CATEGORIES],
                default="All",
                label_visibility="collapsed",
                key="library-filter",
            ) or "All"

        visible = []
        for i, nb in enumerate(st.session_state.notebooks):
            names = st.session_state.sources_by_notebook.get(nb["name"], [])
            haystack = " ".join([nb["name"], nb["preview"], *nb["tags"], *names]).casefold()
            if (not library_query or library_query in haystack) and (
                library_filter == "All" or library_filter in nb["tags"]
            ):
                visible.append((i, nb))

        if not visible:
            st.info("No notebooks match. Clear the search or choose another category.")

        cols = st.columns(3, gap="medium")
        for pos, (i, nb) in enumerate(visible):
            n_src = len(st.session_state.sources_by_notebook.get(nb["name"], []))
            with cols[pos % 3]:
                is_sel = i in st.session_state.delete_selection
                sel = st.checkbox("Select", key=f"del-chk-{i}", value=is_sel, label_visibility="collapsed")
                if sel != is_sel:
                    if sel:
                        st.session_state.delete_selection.add(i)
                    else:
                        st.session_state.delete_selection.discard(i)
                with st.container(border=True, key=f"nbcard-{(nb['tags'][0] if nb['tags'] else 'other').lower()}-{i}"):
                    tags = "".join(f'<span class="tag">{escape(t)}</span>' for t in nb["tags"])
                    st.markdown(
                        f'<div class="nb-title">{escape(nb["name"])}</div>{tags}'
                        f'<span class="tag tag-status">{escape(nb["status"])}</span>'
                        f'<div class="nb-meta">{n_src} {"document" if n_src == 1 else "documents"}</div>'
                        f'<div class="nb-preview">{escape(nb["preview"])}</div>',
                        unsafe_allow_html=True,
                    )
                    b1, b2, b3 = st.columns(3)
                    b1.button(
                        "Open",
                        key=f"open-ws-{i}",
                        type="primary",
                        use_container_width=True,
                        on_click=_open_notebook,
                        args=(i,),
                    )
                    b2.button(
                        "Add documents",
                        key=f"manage-src-{i}",
                        use_container_width=True,
                        on_click=_open_notebook,
                        args=(i, "Sources"),
                    )
                    b3.button(
                        "Delete",
                        key=f"del-nb-{i}",
                        use_container_width=True,
                        on_click=_delete_single_notebook,
                        args=(i,),
                    )

# ---------------------------------------------------------------------------
# VIEW 2: WORKSPACE
# ---------------------------------------------------------------------------
else:
    if not active_notebook:
        empty_state("✳", "No notebook selected", "Create a notebook from the sidebar to get started.")
        st.stop()

    messages = st.session_state.messages_by_notebook.setdefault(active_notebook, [])
    title = st.session_state.thread_titles.setdefault(active_notebook, "New conversation")

    if st.session_state.get("llm_error") and ctx_graph is None:
        st.error(
            "The language model isn't set up, so chat and study tools are unavailable. "
            f"Details: {st.session_state.llm_error}. "
            "Check your provider settings in `.env` and restart the app."
        )

    head_col, action_col = st.columns([6, 4], vertical_alignment="center")
    with head_col:
        st.markdown(f'<div class="page-title">{escape(title)}</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="page-sub">{escape(active_notebook)} · '
            f"{len(selected_sources)} of {len(sources)} documents in use</div>",
            unsafe_allow_html=True,
        )
    with action_col:
        b_new, b_more = st.columns(2)
        with b_new:
            if st.button("New conversation", key="ws-new", use_container_width=True):
                reset_conversation()
                st.rerun()
        with b_more:
            with st.popover("More", use_container_width=True):
                if st.button("Rename conversation", key="ws-rename", use_container_width=True):
                    rename_thread_dialog()
                st.download_button(
                    "Export as Markdown",
                    data=export_thread(),
                    file_name=f"contexta-{active_notebook.lower().replace(' ', '-')}.md",
                    mime="text/markdown",
                    use_container_width=True,
                )

    section = (
        st.segmented_control(
            "Section",
            SECTIONS,
            selection_mode="single",
            key="workspace_section",
            label_visibility="collapsed",
        )
        or "Chat"
    )

    # ------------------------------------------------------------------ CHAT
    if section == "Chat":
        pending = any(m.get("_hitl_pending") for m in messages)

        if not messages:
            if not sources:
                empty_state(
                    "1",
                    "Add a document to begin",
                    "Upload a PDF, PPTX, or TXT file. Contexta indexes it so you can ask "
                    "grounded questions and see where answers come from. You can also "
                    "ask about study strategies or how Contexta works below.",
                )
                _, mid, _ = st.columns([2, 2, 2])
                mid.button(
                    "Add documents",
                    key="empty-add",
                    type="primary",
                    use_container_width=True,
                    on_click=_goto,
                    args=("Sources",),
                )
            elif not selected_sources:
                empty_state(
                    "2",
                    "Choose which documents to use",
                    "Select course materials for grounded answers, or ask a general "
                    "study question below.",
                )
                _, mid, _ = st.columns([2, 2, 2])
                mid.button(
                    "Choose documents",
                    key="empty-choose",
                    type="primary",
                    use_container_width=True,
                    on_click=_goto,
                    args=("Sources",),
                )
            else:
                empty_state(
                    "3",
                    "Ask your first question",
                    "Type below, or start with one of these.",
                )
                s_cols = st.columns(len(SUGGESTED_PROMPTS), gap="medium")
                for n, suggestion in enumerate(SUGGESTED_PROMPTS):
                    s_cols[n].button(
                        suggestion,
                        key=f"suggest-{n}",
                        use_container_width=True,
                        on_click=_queue_prompt,
                        args=(suggestion,),
                    )

        for message in messages:
            render_message(message)

        if pending:
            st.markdown(
                '<div class="approval"><strong>Workflow paused at human review.</strong> '
                "Approve to resume and deliver the answer, or reject to resume and discard it.</div>",
                unsafe_allow_html=True,
            )
            a1, a2, _ = st.columns([1, 1, 3])
            decision: Optional[bool] = None
            if a1.button("Approve & resume", key="hitl-approve", type="primary", use_container_width=True):
                decision = True
            if a2.button("Reject & resume", key="hitl-reject", use_container_width=True):
                decision = False
            if decision is not None:
                with st.spinner("Resuming the graph..."):
                    final = ctx_graph.resume(graph_thread, decision=decision)
                st.session_state.graph_result = final
                _finalize_pending_message(final, active_notebook)
                st.rerun()

        if pending:
            placeholder = "Approve or reject to resume the paused workflow"
        elif selected_sources:
            placeholder = "Ask about your course documents or chat about studying"
        elif sources:
            placeholder = "Ask a general question, or select documents for grounded answers"
        else:
            placeholder = "Ask about study strategies, or add documents for grounded answers"

        typed = st.chat_input(
            placeholder,
            disabled=(pending or ctx_graph is None),
        )
        prompt = typed or st.session_state.pop("queued_prompt", None)

        if prompt and ctx_graph is not None:
            messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            result = None
            with st.chat_message("assistant"):
                with st.spinner("Working on your question..."):
                    try:
                        result = ctx_graph.run(
                            query=prompt,
                            notebook_id=active_notebook,
                            thread_id=graph_thread,
                            document_summaries=list(selected_sources),
                        )
                    except Exception as exc:  # noqa: BLE001
                        messages.append({
                            "role": "assistant",
                            "content": f"I couldn't answer that: {exc}. Try again, or rephrase your question.",
                            "sources": [],
                            "meta": None,
                        })
            if result is not None:
                st.session_state.graph_result = result
                messages.append(
                    _assistant_message(result, pending=result.get("approval_status") == "pending")
                )
            st.rerun()

    # --------------------------------------------------------------- SOURCES
    elif section == "Sources":
        left, right = st.columns([5, 6], gap="large")

        with left:
            with st.container(border=True):
                st.markdown("#### Add documents")
                st.caption("PDF, PPTX, or TXT. Indexing makes the contents searchable.")
                uploaded_files = st.file_uploader(
                    "Choose files",
                    type=["pdf", "pptx", "txt"],
                    accept_multiple_files=True,
                    key=f"upload-{active_notebook}",
                    label_visibility="collapsed",
                )
                pending_files = [f for f in uploaded_files or [] if f.name not in sources]
                n_files = len(pending_files)
                label = f"Index {n_files} {'document' if n_files == 1 else 'documents'}"
                if pending_files and st.button(
                    label,
                    key=f"index-files-{active_notebook}",
                    type="primary",
                    use_container_width=True,
                ):
                    added, failed, total_chunks = [], [], 0
                    try:
                        with st.spinner("Preparing the document indexer..."):
                            if ctx_graph is not None:
                                vector_store = ctx_graph.vector_store
                                embedding_model = ctx_graph.embedding_model
                            else:
                                vector_store, embedding_model = get_ingestion_resources()
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"Could not prepare document indexing: {exc}")
                    else:
                        noun = "document" if n_files == 1 else "documents"
                        progress = st.progress(0, text=f"Starting to index {n_files} {noun}...")
                        for n, uploaded in enumerate(pending_files, start=1):
                            try:
                                with st.spinner(f"Indexing {uploaded.name} ({n} of {n_files})..."):
                                    result = ingest_uploaded_document(
                                        file_name=uploaded.name,
                                        file_content=uploaded.getvalue(),
                                        notebook_id=active_notebook,
                                        vector_store=vector_store,
                                        embedding_model=embedding_model,
                                    )
                                added.append(uploaded.name)
                                total_chunks += result["chunk_count"]
                            except Exception as exc:  # noqa: BLE001
                                failed.append(uploaded.name)
                                st.error(f"Could not index {uploaded.name}: {exc}")
                            progress.progress(n / n_files, text=f"Processed {n} of {n_files} {noun}")
                        progress.empty()

                        if added:
                            sources.extend(added)
                            for nb in st.session_state.notebooks:
                                if nb["name"] == active_notebook:
                                    nb["sources_count"] = len(sources)
                                    nb["status"] = "Documents indexed"
                                    nb["preview"] = f"{len(sources)} indexed: " + ", ".join(sources[:3])
                            st.session_state.selected_sources_by_notebook[active_notebook] = list(
                                dict.fromkeys([*selected_sources, *added])
                            )
                            st.toast(
                                f"Indexed {len(added)} {'document' if len(added) == 1 else 'documents'} "
                                f"({total_chunks} searchable chunks). Ready to ask questions."
                            )
                        if failed:
                            st.warning(
                                f"{len(failed)} failed. They stay in the uploader so you can retry."
                            )
                        elif added:
                            st.rerun()

        with right:
            with st.container(border=True):
                st.markdown("#### Documents in this notebook")
                if not sources:
                    st.caption("Nothing indexed yet. Add a document on the left.")
                else:
                    st.caption("Tick the documents to include when you ask questions.")
                    current = set(selected_sources)
                    new_selection = []
                    for src in list(sources):
                        c_name, c_rm = st.columns([9, 1], vertical_alignment="center")
                        if c_name.checkbox(
                            src,
                            value=src in current,
                            key=f"inc|{active_notebook}|{src}",
                        ):
                            new_selection.append(src)
                        if c_rm.button("✕", key=f"rm|{active_notebook}|{src}", help=f"Remove {src}"):
                            sources.remove(src)
                            st.session_state.selected_sources_by_notebook[active_notebook] = [
                                s for s in new_selection if s != src
                            ]
                            st.toast(f"Removed {src}.")
                            st.rerun()
                    st.session_state.selected_sources_by_notebook[active_notebook] = new_selection
                    if new_selection:
                        st.button(
                            "Start asking questions",
                            key="sources-to-chat",
                            type="primary",
                            use_container_width=True,
                            on_click=_goto,
                            args=("Chat",),
                        )

    # ----------------------------------------------------------- STUDY TOOLS
    elif section == "Study tools":
        if not sources:
            empty_state(
                "✦",
                "Study tools need a document",
                "Index a document first, then create summaries, quizzes, flashcards, or comparisons.",
            )
            _, mid, _ = st.columns([2, 2, 2])
            mid.button(
                "Add documents",
                key="study-add",
                type="primary",
                use_container_width=True,
                on_click=_goto,
                args=("Sources",),
            )
        elif ctx_graph is None:
            st.warning(
                "Study tools need a language model. Check your provider settings and restart the app."
            )
        else:
            study_sources = st.multiselect(
                "Documents to work with",
                options=sources,
                default=selected_sources or list(sources),
                help="Pick one document for summaries, quizzes, and flashcards. "
                "Pick two or more to compare.",
            )
            study_outputs = st.session_state.study_outputs_by_notebook.setdefault(active_notebook, {})

            def _document_text(source: str) -> str:
                docs = load_notebook_documents(
                    vector_store=ctx_graph.vector_store,
                    notebook_id=active_notebook,
                    document_names=[source],
                )
                text = docs.get(source)
                if not text:
                    raise ValueError(f"No indexed text found for {source}.")
                return text

            if not study_sources:
                st.info("Choose at least one document to get started.")
            else:
                t_sum, t_quiz, t_cards, t_cmp = st.tabs(["Summary", "Quiz", "Flashcards", "Compare"])

                with t_sum:
                    summary_source = st.selectbox(
                        "Document to summarize",
                        options=study_sources,
                        key=f"study-summary-source-{active_notebook}",
                    )
                    summary_key = f"summary|{summary_source}"
                    if st.button("Generate summary", key=f"study-summary-run-{active_notebook}", type="primary"):
                        progress = st.progress(0, text="Loading indexed document...")

                        def update_summary_progress(phase: str, completed: int, total: int) -> None:
                            if phase == "summarizing" and total:
                                progress.progress(
                                    0.9 * completed / total,
                                    text=f"Summarizing section {completed} of {total}...",
                                )
                            else:
                                progress.progress(0.95, text="Combining section summaries...")

                        try:
                            study_outputs[summary_key] = DocumentSummarizer(
                                ctx_graph.llm_client
                            ).summarize_document(
                                _document_text(summary_source),
                                progress_callback=update_summary_progress,
                            )
                        except Exception as exc:  # noqa: BLE001
                            st.error(f"Could not generate the summary: {exc}")
                        finally:
                            progress.empty()
                    if summary_key in study_outputs:
                        with st.container(border=True):
                            st.markdown(study_outputs[summary_key])

                with t_quiz:
                    quiz_source = st.selectbox(
                        "Document for quiz",
                        options=study_sources,
                        key=f"study-quiz-source-{active_notebook}",
                    )
                    quiz_type_label = st.selectbox(
                        "Question type",
                        options=["Multiple choice", "True/False"],
                        key=f"study-quiz-type-{active_notebook}",
                    )
                    quiz_type = (
                        "true_false"
                        if quiz_type_label == "True/False"
                        else "multiple_choice"
                    )
                    num_questions = st.slider(
                        "Number of questions", 3, 10, 5, key=f"study-quiz-count-{active_notebook}"
                    )
                    quiz_key = (
                        f"quiz|{quiz_source}|{quiz_type}|{num_questions}"
                    )
                    answer_prefix = (
                        f"study-quiz-answer-{active_notebook}-"
                        f"{quiz_source}-{quiz_type}-{num_questions}"
                    )
                    if st.button("Generate quiz", key=f"study-quiz-run-{active_notebook}", type="primary"):
                        try:
                            with st.spinner("Creating your quiz..."):
                                study_outputs[quiz_key] = QuizGenerator(
                                    ctx_graph.llm_client
                                ).generate_quiz(
                                    _document_text(quiz_source),
                                    num_questions=num_questions,
                                    question_type=quiz_type,
                                )
                            for index in range(num_questions):
                                st.session_state.pop(f"{answer_prefix}-{index}", None)
                            st.session_state.pop(f"{quiz_key}|score", None)
                        except Exception as exc:  # noqa: BLE001
                            st.error(f"Could not generate the quiz: {exc}")

                    quiz_questions = study_outputs.get(quiz_key)
                    if quiz_questions:
                        for index, question in enumerate(quiz_questions):
                            with st.container(border=True):
                                st.markdown(f"**{index + 1}. {question['question']}**")
                                st.radio(
                                    "Choose one answer",
                                    options=question["options"],
                                    index=None,
                                    key=f"{answer_prefix}-{index}",
                                    label_visibility="collapsed",
                                )
                        if st.button("Check answers", key=f"{quiz_key}|check", type="primary"):
                            answers = [
                                st.session_state.get(f"{answer_prefix}-{i}")
                                for i in range(len(quiz_questions))
                            ]
                            if any(a is None for a in answers):
                                st.warning("Answer every question before checking.")
                            else:
                                st.session_state[f"{quiz_key}|score"] = sum(
                                    a == q["correct_answer"] for a, q in zip(answers, quiz_questions)
                                )
                        score = st.session_state.get(f"{quiz_key}|score")
                        if score is not None:
                            st.success(f"Your score: {score} / {len(quiz_questions)}")
                            with st.expander("Review answers"):
                                for index, question in enumerate(quiz_questions, start=1):
                                    st.markdown(f"**{index}. {question['correct_answer']}**")
                                    st.caption(question["explanation"])

                with t_cards:
                    card_source = st.selectbox(
                        "Document for flashcards",
                        options=study_sources,
                        key=f"study-flashcard-source-{active_notebook}",
                    )
                    num_cards = st.slider(
                        "Number of flashcards", 3, 20, 10, key=f"study-flashcard-count-{active_notebook}"
                    )
                    card_key = f"flashcards|{card_source}|{num_cards}"
                    if st.button("Generate flashcards", key=f"study-flashcards-run-{active_notebook}", type="primary"):
                        try:
                            with st.spinner("Creating your flashcards..."):
                                study_outputs[card_key] = FlashcardGenerator(
                                    ctx_graph.llm_client
                                ).generate_flashcards(
                                    _document_text(card_source), num_flashcards=num_cards
                                )
                        except Exception as exc:  # noqa: BLE001
                            st.error(f"Could not generate flashcards: {exc}")
                    for index, card in enumerate(study_outputs.get(card_key, []), start=1):
                        with st.expander(f"Card {index}: {card['question']}"):
                            st.write(card["answer"])

                with t_cmp:
                    if len(study_sources) < 2:
                        st.info("Choose at least two documents above to compare them.")
                    else:
                        cmp_key = "comparison|" + "|".join(sorted(study_sources))
                        if st.button("Compare documents", key=f"study-compare-run-{active_notebook}", type="primary"):
                            try:
                                with st.spinner("Comparing documents..."):
                                    docs = load_notebook_documents(
                                        vector_store=ctx_graph.vector_store,
                                        notebook_id=active_notebook,
                                        document_names=study_sources,
                                    )
                                    study_outputs[cmp_key] = DocumentComparator(
                                        ctx_graph.llm_client
                                    ).compare_documents(docs)
                            except Exception as exc:  # noqa: BLE001
                                st.error(f"Could not compare documents: {exc}")
                        comparison = study_outputs.get(cmp_key)
                        if comparison:
                            st.markdown("#### Overview")
                            st.write(comparison["summary"])
                            col_s, col_d = st.columns(2)
                            with col_s:
                                st.markdown("#### Similarities")
                                for item in comparison["similarities"] or []:
                                    st.markdown(f"- {item}")
                                if not comparison["similarities"]:
                                    st.caption("No similarities identified.")
                            with col_d:
                                st.markdown("#### Differences")
                                for item in comparison["differences"] or []:
                                    st.markdown(f"- {item}")
                                if not comparison["differences"]:
                                    st.caption("No differences identified.")
                            st.markdown("#### Unique to each document")
                            for name, points in comparison["unique_points"].items():
                                with st.expander(name):
                                    if points:
                                        for point in points:
                                            st.markdown(f"- {point}")
                                    else:
                                        st.caption("None identified.")

    # ----------------------------------------------------------- KNOWLEDGE MAP
    else:
        st.markdown("#### Knowledge map")
        st.caption(
            "Explore how concepts connect across your indexed documents. "
            "Build the map from your selected sources."
        )

        km_data = st.session_state.knowledge_map_data.get(active_notebook, {})
        nodes = km_data.get("nodes", [])
        edges = km_data.get("edges", [])
        built = km_data.get("built", False)

        col_build, col_clear = st.columns([3, 1])
        with col_build:
            if st.button(
                "Build knowledge map",
                key=f"km-build-{active_notebook}",
                type="primary",
                use_container_width=True,
                disabled=ctx_graph is None or not selected_sources,
            ):
                try:
                    with st.spinner("Extracting concepts and relationships..."):
                        km_nodes, km_edges = build_knowledge_map(
                            llm_client=ctx_graph.llm_client,
                            vector_store=ctx_graph.vector_store,
                            notebook_id=active_notebook,
                            document_names=selected_sources,
                            max_concepts=40,
                        )
                    st.session_state.knowledge_map_data[active_notebook] = {
                        "nodes": km_nodes,
                        "edges": km_edges,
                        "built": True,
                    }
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Could not build knowledge map: {exc}")
        with col_clear:
            if st.button(
                "Clear",
                key=f"km-clear-{active_notebook}",
                use_container_width=True,
            ):
                st.session_state.knowledge_map_data.pop(active_notebook, None)
                st.rerun()

        if not selected_sources:
            st.info("Select at least one document in Sources to build the map.")
        elif not built:
            st.info("Click “Build knowledge map” to generate the graph.")
        else:
            st.markdown(
                f"**{len(nodes)} concepts** · "
                f"**{len(edges)} relationships**"
            )

            # Render interactive vis-network graph
            nodes_js = json.dumps(nodes)
            edges_js = json.dumps(edges)

            html = f"""
            <!DOCTYPE html>
            <html>
            <head>
              <script type="text/javascript" src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
              <style>
                #network {{
                  width: 100%;
                  height: 500px;
                  border: 1px solid #e2e8f0;
                  border-radius: 8px;
                }}
              </style>
            </head>
            <body>
              <div id="network"></div>
              <script>
                var nodes = new vis.DataSet({nodes_js});
                var edges = new vis.DataSet({edges_js});
                var container = document.getElementById("network");
                var data = {{ nodes: nodes, edges: edges }};
                var options = {{
                  nodes: {{
                    shape: "dot",
                    size: 16,
                    font: {{ size: 14, color: "#1e293b" }},
                    borderWidth: 2,
                    shadow: true
                  }},
                  edges: {{
                    font: {{ size: 11, color: "#64748b", align: "middle" }},
                    arrows: {{ to: {{ enabled: false }} }},
                    color: {{ inherit: false }},
                    smooth: {{ type: "horizontal" }}
                  }},
                  physics: {{
                    enabled: true,
                    solver: "forceAtlas2Based",
                    stabilization: true
                  }},
                  interaction: {{
                    hover: true,
                    selectable: true,
                    navigationButtons: true,
                    keyboard: true
                  }},
                  groups: {{
                    Person: {{ color: {{ background: "#3b82f6", border: "#2563eb" }} }},
                    Technology: {{ color: {{ background: "#10b981", border: "#059669" }} }},
                    Concept: {{ color: {{ background: "#6366f1", border: "#4f46e5" }} }},
                    Organization: {{ color: {{ background: "#f59e0b", border: "#d97706" }} }},
                    Method: {{ color: {{ background: "#ec4899", border: "#db2777" }} }},
                    Metric: {{ color: {{ background: "#ef4444", border: "#dc2626" }} }}
                  }}
                }};
                var network = new vis.Network(container, data, options);
                network.on("click", function (params) {{
                  if (params.nodes.length > 0) {{
                    var nodeId = params.nodes[0];
                    var node = nodes.get(nodeId);
                    if (node) {{
                      window.parent.postMessage({{type: "nodeSelected", nodeId: nodeId, label: node.label}}, "*");
                    }}
                  }}
                }});
              </script>
            </body>
            </html>
            """

            components.html(html, height=540)

            # Node details inspector
            if nodes:
                st.markdown("#### Concept details")
                node_labels = [n["label"] for n in nodes]
                selected_label = st.selectbox(
                    "Select a concept",
                    options=node_labels,
                    key=f"km-node-select-{active_notebook}",
                )
                if selected_label:
                    node = next((n for n in nodes if n["label"] == selected_label), None)
                    if node:
                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown(f"**Label:** {node['label']}")
                            st.markdown(f"**Group:** {node['group']}")
                        with col2:
                            related = [
                                e for e in edges
                                if e["from"] == node["id"] or e["to"] == node["id"]
                            ]
                            st.markdown(f"**Connections:** {len(related)}")
                            for e in related[:5]:
                                other = e["to"] if e["from"] == node["id"] else e["from"]
                                other_label = next(
                                    (n["label"] for n in nodes if n["id"] == other),
                                    other,
                                )
                                st.markdown(f"- {e['label']} → {other_label}")
