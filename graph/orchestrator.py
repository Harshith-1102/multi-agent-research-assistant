"""
LangGraph Orchestrator
Wires all 6 agents into a graph, and handles the follow-up question
shortcut path.

WHY THIS FILE EXISTS:
Every agent we built works in isolation — this file is what actually
connects them into a running pipeline, defining execution order and
how data flows between them via the shared ResearchState.

WHY FOLLOW-UPS TAKE A DIFFERENT PATH:
Re-running the full pipeline (router → search/doc → summarize →
fact-check → compile) for every follow-up question would be slow and
expensive — and pointless, since the web/document data was already
gathered and embedded. For follow-ups, we skip straight to retrieving
from the EXISTING FAISS indexes and answering using conversation
history for context.
"""

import os
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

from graph.state import ResearchState
from agents.router_agent import router_agent
from agents.document_agent import document_agent
from agents.search_agent import search_agent
from agents.summarizer_agent import summarizer_agent
from agents.factcheck_agent import factcheck_agent
from agents.compiler_agent import compiler_agent
from tools.rag_tool import reset_indexes, retrieve_context


# ── Follow-up answer prompt (used outside the main graph) ─────────────────
FOLLOWUP_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a helpful research assistant continuing an ongoing conversation. "
        "Use the conversation history and the retrieved context below to answer "
        "the user's follow-up question. Cite sources inline using the format "
        "(Source: [location]) exactly as given in the retrieved context. "
        "If the retrieved context doesn't contain the answer, say so honestly "
        "rather than guessing."
    )),
    ("human", (
        "Conversation history:\n{history}\n\n"
        "Retrieved context:\n{context}\n\n"
        "Follow-up question: {query}"
    )),
])


def build_graph():
    """
    Builds and compiles the LangGraph pipeline for FIRST-time questions
    (i.e. when is_followup is False).

    Flow:
        router → [document_agent, search_agent] → summarizer → factcheck → compiler → END

    Document and Search agents both run after the router (each one checks
    internally whether it should actually do work, based on route_decision).
    """
    graph = StateGraph(ResearchState)

    graph.add_node("router", router_agent)
    graph.add_node("document", document_agent)
    graph.add_node("search", search_agent)
    graph.add_node("summarize", summarizer_agent)
    graph.add_node("factcheck", factcheck_agent)
    graph.add_node("compile", compiler_agent)

    graph.set_entry_point("router")

    # Router fans out to both — each agent internally no-ops if not needed
    graph.add_edge("router", "document")
    graph.add_edge("router", "search")

    # Both converge into the summarizer
    graph.add_edge("document", "summarize")
    graph.add_edge("search", "summarize")

    graph.add_edge("summarize", "factcheck")
    graph.add_edge("factcheck", "compile")
    graph.add_edge("compile", END)

    return graph.compile()


def _answer_followup(query: str, route_decision: str, chat_history: list) -> dict:
    """
    Handles a follow-up question WITHOUT running the full pipeline.
    Retrieves from the already-built FAISS index/indexes and answers
    using conversation history for context.
    """
    print("\n⚡ [Follow-up Mode] Skipping full pipeline, using existing indexes...")

    source_map = {"doc_only": "doc", "web_only": "web", "both": "both"}
    rag_source = source_map.get(route_decision, "both")

    retrieved_chunks = retrieve_context(query, source=rag_source, k=5)
    print(f"   Retrieved {len(retrieved_chunks)} chunks for follow-up.")

    context_str = "\n\n".join(
        f"[Source: {c['location']}]\n{c['text']}" for c in retrieved_chunks
    ) or "No additional context retrieved."

    history_str = "\n".join(
        f"{turn['role'].upper()}: {turn['content']}" for turn in chat_history
    ) or "No prior conversation."

    llm = ChatGoogleGenerativeAI(
        model=os.getenv("LLM_MODEL", "gemini-2.5-flash"),
        temperature=0.3,
    )

    try:
        answer = llm.invoke(
            FOLLOWUP_PROMPT.format_messages(
                history=history_str[:3000],
                context=context_str[:3000],
                query=query,
            )
        ).content.strip()
    except Exception as e:
        print(f"   ✗ Follow-up answer generation failed: {e}")
        answer = f"Sorry, I couldn't generate an answer due to an error: {e}"

    return {
        "final_report": answer,
        "rag_context": context_str,
        "current_step": ["followup_complete"],
    }


def run_research(
    query: str,
    session_id: str,
    is_followup: bool = False,
    has_document: bool = False,
    document_path: str = None,
    route_decision: str = None,
    chat_history: list = None,
) -> dict:
    """
    Main entry point for running a research query.

    Args:
        query: the user's question
        session_id: links this run to a persistent chat session
        is_followup: True = use the fast follow-up path, False = run full pipeline
        has_document: whether a document was uploaded this session
        document_path: path to the uploaded document, if any
        route_decision: required for follow-ups (reuses the original routing decision)
        chat_history: required for follow-ups (prior conversation turns)

    Returns:
        Final state dict containing the report and all intermediate results
    """
    chat_history = chat_history or []

    # ── Follow-up path: skip the full pipeline ──────────────────────────
    if is_followup:
        result = _answer_followup(query, route_decision or "both", chat_history)
        return {
            "query": query,
            "session_id": session_id,
            "final_report": result["final_report"],
            "rag_context": result["rag_context"],
            "current_step": result["current_step"],
            "route_decision": route_decision,
        }

    # ── First-question path: run the full pipeline ──────────────────────
    # Fresh conversation -> reset indexes so old sessions don't bleed in
    reset_indexes()

    app = build_graph()

    initial_state: ResearchState = {
        "query": query,
        "session_id": session_id,
        "has_document": has_document,
        "document_path": document_path,
        "is_followup": False,
        "route_decision": None,
        "route_reason": None,
        "document_chunks": [],
        "search_results": [],
        "search_queries": [],
        "summaries": [],
        "verified_facts": [],
        "flagged_claims": [],
        "rag_context": None,
        "final_report": None,
        "chat_history": chat_history,
        "current_step": ["starting"],
        "errors": [],
    }

    print(f"\n{'='*60}")
    print(f"🚀 Starting Research Pipeline")
    print(f"Query: {query}")
    print(f"{'='*60}")

    final_state = app.invoke(initial_state)

    print(f"\n{'='*60}")
    print(f"✅ Research Complete!")
    print(f"{'='*60}\n")

    return final_state
