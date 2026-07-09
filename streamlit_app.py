"""
Multi-Agent Research Assistant — Streamlit UI

WHY THIS FILE'S STRUCTURE:
- First message in a session -> full pipeline (router -> agents -> compiler),
  creates a new SQLite session
- Every subsequent message -> treated as a follow-up automatically,
  using the fast retrieval-only path
- Sidebar lists past sessions (from SQLite) so conversations persist
  across app restarts, per the project's requirements
"""

import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from db.chat_db import (
    init_db,
    create_session,
    add_message,
    get_history,
    list_sessions,
    delete_session,
)

st.set_page_config(
    page_title="Research Assistant",
    page_icon="🔬",
    layout="wide",
)

# ── Initialize database once ───────────────────────────────────────────────
init_db()

# ── Custom styling ──────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #6366f1, #8b5cf6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .route-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .route-doc { background: #fef3c7; color: #92400e; }
    .route-web { background: #dbeafe; color: #1e40af; }
    .route-both { background: #dcfce7; color: #166534; }
</style>
""", unsafe_allow_html=True)


# ── Session state initialization ────────────────────────────────────────────
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []  # [{"role", "content", "route_decision"}]
if "document_path" not in st.session_state:
    st.session_state.document_path = None
if "has_document" not in st.session_state:
    st.session_state.has_document = False
if "route_decision" not in st.session_state:
    st.session_state.route_decision = None


def start_new_chat():
    """Resets session state for a brand new conversation."""
    st.session_state.session_id = None
    st.session_state.messages = []
    st.session_state.document_path = None
    st.session_state.has_document = False
    st.session_state.route_decision = None


def load_session(session_id: str):
    """Loads a past session's history into the current view."""
    st.session_state.session_id = session_id
    history = get_history(session_id)
    st.session_state.messages = history
    # Note: route_decision and document indexes are NOT restored across
    # app restarts (FAISS indexes are in-memory only) — see README caveat.


# ── Sidebar: API keys + chat history ────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    google_key = st.text_input("Google (Gemini) API Key", value=os.getenv("GOOGLE_API_KEY", ""), type="password")
    tavily_key = st.text_input("Tavily API Key", value=os.getenv("TAVILY_API_KEY", ""), type="password")
    if google_key:
        os.environ["GOOGLE_API_KEY"] = google_key
    if tavily_key:
        os.environ["TAVILY_API_KEY"] = tavily_key

    st.markdown("---")
    if st.button("➕ New Chat", use_container_width=True):
        start_new_chat()
        st.rerun()

    st.markdown("### 🕑 Chat History")
    sessions = list_sessions()
    if not sessions:
        st.caption("No past conversations yet.")
    for s in sessions:
        label = s["title"][:35] + ("..." if len(s["title"]) > 35 else "")
        col1, col2 = st.columns([5, 1])
        with col1:
            if st.button(f"💬 {label}", key=f"load_{s['session_id']}", use_container_width=True):
                load_session(s["session_id"])
                st.rerun()
        with col2:
            if st.button("🗑️", key=f"del_{s['session_id']}"):
                delete_session(s["session_id"])
                if st.session_state.session_id == s["session_id"]:
                    start_new_chat()
                st.rerun()


# ── Main header ───────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🔬 Multi-Agent Research Assistant</div>', unsafe_allow_html=True)
st.caption("Ask a question, optionally upload a document — the assistant decides how to research it.")

# ── File upload (only before the first message) ────────────────────────────
if st.session_state.session_id is None:
    uploaded_file = st.file_uploader(
        "📎 Upload a document (optional) — PPTX, PDF, or DOCX",
        type=["pptx", "pdf", "docx"],
    )
    if uploaded_file is not None:
        os.makedirs("uploads", exist_ok=True)
        save_path = os.path.join("uploads", uploaded_file.name)
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.session_state.document_path = save_path
        st.session_state.has_document = True
        st.success(f"✅ {uploaded_file.name} ready — will be used if relevant to your question.")

# ── Display chat history ────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("route_decision"):
            badge_class = {
                "doc_only": "route-doc",
                "web_only": "route-web",
                "both": "route-both",
            }.get(msg["route_decision"], "route-both")
            st.markdown(
                f'<span class="route-badge {badge_class}">📍 {msg["route_decision"]}</span>',
                unsafe_allow_html=True,
            )
        st.markdown(msg["content"])

# ── Chat input ───────────────────────────────────────────────────────────────
user_query = st.chat_input("Ask your research question...")

if user_query:
    if not os.environ.get("GOOGLE_API_KEY"):
        st.error("⚠️ Please enter your Google (Gemini) API key in the sidebar.")
        st.stop()

    # Show the user's message immediately
    with st.chat_message("user"):
        st.markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})

    is_first_question = st.session_state.session_id is None

    from graph.orchestrator import run_research

    with st.chat_message("assistant"):
        with st.spinner("🔍 Researching..." if is_first_question else "💭 Thinking..."):
            from graph.orchestrator import run_research

            if is_first_question:
                # Create a persistent session now that we have the first question
                title = user_query[:60]
                doc_name = (
                    os.path.basename(st.session_state.document_path)
                    if st.session_state.has_document else None
                )
                session_id = create_session(title=title, document_name=doc_name)
                st.session_state.session_id = session_id

                result = run_research(
                    query=user_query,
                    session_id=session_id,
                    is_followup=False,
                    has_document=st.session_state.has_document,
                    document_path=st.session_state.document_path,
                )
                st.session_state.route_decision = result.get("route_decision")

            else:
                history_for_context = get_history(st.session_state.session_id)
                result = run_research(
                    query=user_query,
                    session_id=st.session_state.session_id,
                    is_followup=True,
                    route_decision=st.session_state.route_decision,
                    chat_history=history_for_context,
                )

            answer = result.get("final_report", "Sorry, no answer was generated.")
            route = result.get("route_decision")

            if route:
                badge_class = {
                    "doc_only": "route-doc",
                    "web_only": "route-web",
                    "both": "route-both",
                }.get(route, "route-both")
                st.markdown(
                    f'<span class="route-badge {badge_class}">📍 {route}</span>',
                    unsafe_allow_html=True,
                )

            st.markdown(answer)

    # Persist both turns to SQLite and session state
    add_message(st.session_state.session_id, "user", user_query)
    add_message(
        st.session_state.session_id, "assistant", answer,
        route_decision=result.get("route_decision"),
    )
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "route_decision": result.get("route_decision"),
    })

    st.download_button(
        "⬇️ Download this answer (.md)",
        data=answer,
        file_name="research_answer.md",
        mime="text/markdown",
    )
