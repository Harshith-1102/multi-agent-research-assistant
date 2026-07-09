"""
Shared state that flows through the entire agent graph.

WHY THIS FILE EXISTS:
LangGraph passes ONE shared object between every agent in the pipeline.
Each agent reads only the fields it needs, does its job, and returns a
dict of updates that get merged back into this shared object.

Without this file, agents would have no agreed-upon way to pass data
to each other — this is the single source of truth for what data
exists at any point in the pipeline.
"""

from typing import TypedDict, Annotated, List, Optional, Literal
from operator import add


class ResearchState(TypedDict):
    # ── Input (set once, at the start) ─────────────────────────
    query: str
    # The current question being asked (first question OR a follow-up)

    session_id: str
    # Links this run to a persistent conversation thread in SQLite

    has_document: bool
    # True if the user uploaded a PPT/PDF/DOCX this session

    document_path: Optional[str]
    # Filesystem path to the uploaded document (None if no document)

    is_followup: bool
    # True = skip the full pipeline, just retrieve + answer using history
    # False = run the full pipeline (router → search/doc → summarize → ...)

    # ── Router Agent output ────────────────────────────────────
    route_decision: Optional[Literal["doc_only", "web_only", "both"]]
    # The router's decision on which agents should run

    route_reason: Optional[str]
    # Why the router made that decision (shown to user for transparency)

    # ── Document Agent output ──────────────────────────────────
    document_chunks: Annotated[List[dict], add]
    # Parsed + chunked text from the uploaded file
    # Each item: {"text": str, "source_type": "ppt"|"pdf"|"docx", "location": str}
    # e.g. {"text": "...", "source_type": "ppt", "location": "Slide 4"}

    # ── Search Agent output ────────────────────────────────────
    search_results: Annotated[List[dict], add]
    # Raw results from Tavily: [{"url", "title", "content", "score"}]

    search_queries: Annotated[List[str], add]
    # The sub-queries actually sent to Tavily

    # ── Summarizer Agent output ────────────────────────────────
    summaries: Annotated[List[dict], add]
    # Each item: {"text": str, "source_type": "web"|"ppt"|"pdf"|"docx", "location": str}
    # "location" = URL for web sources, slide/page number for documents

    # ── Fact-Checker Agent output ──────────────────────────────
    verified_facts: Annotated[List[str], add]
    flagged_claims: Annotated[List[str], add]

    # ── RAG retrieval (used by Compiler) ───────────────────────
    rag_context: Optional[str]
    # Top-k retrieved chunks, joined into one string for the final prompt

    # ── Compiler Agent output ──────────────────────────────────
    final_report: Optional[str]
    # The finished markdown report with inline source citations

    # ── Chat history (for follow-ups) ──────────────────────────
    chat_history: Annotated[List[dict], add]
    # Prior turns in this conversation: [{"role": "user"|"assistant", "content": str}]
    # Loaded from SQLite at the start of a follow-up question

    # ── Control / debugging ────────────────────────────────────
    current_step: Annotated[List[str], add]
    # Which node(s) have run so far — a LIST because document_agent and
    # search_agent run concurrently after the router, and both write to
    # this field. Using Annotated[..., add] lets LangGraph merge both
    # writes by appending, instead of raising a conflict error since
    # two parallel nodes can't both safely overwrite a plain string field
    # in the same step.

    errors: Annotated[List[str], add]
    # Any errors encountered, collected rather than crashing the pipeline
