"""
Router Agent
Decides which downstream agents should run for the current question:
doc_only, web_only, or both.

WHY THIS AGENT EXISTS:
Without this, we'd have to always run both Document and Search agents
for every question — wasteful when a document isn't even relevant, and
slow. The Router makes an upfront decision so we only do the work that's
actually needed. This is what makes the system "agentic" rather than a
fixed, always-the-same pipeline.

DECISION LOGIC:
1. No document uploaded at all → trivially "web_only" (nothing to route)
2. Document exists → ask Gemini to read the question and the document's
   general topic, then decide the best route.
"""

import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from graph.state import ResearchState


ROUTE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a routing agent for a research assistant. "
        "The user has uploaded a document, and also has access to live web search. "
        "Given their question, decide which source(s) should be used to answer it.\n\n"
        "Respond with EXACTLY one of these three words on the first line:\n"
        "doc_only   — the question is clearly about the uploaded document's content\n"
        "web_only   — the question needs current/external info unrelated to the document\n"
        "both       — the question could benefit from combining the document with external context\n\n"
        "On the second line, give a one-sentence reason for your choice.\n\n"
        "Format your response EXACTLY like this:\n"
        "doc_only\n"
        "Reason: the question directly references content likely in the uploaded file."
    )),
    ("human", "Question: {query}"),
])


def router_agent(state: ResearchState) -> dict:
    """
    Decides the routing path for the current question.

    If no document is present, skips the LLM call entirely (no ambiguity
    to resolve — web_only is the only sensible choice).
    """
    print("\n🧭 [Router Agent] Running...")

    # Case 1: no document uploaded this session — trivial decision, no LLM needed
    if not state.get("has_document", False):
        print("   No document uploaded → routing to web_only")
        return {
            "route_decision": "web_only",
            "route_reason": "No document was uploaded, so web search is the only available source.",
            "current_step": ["routing_complete"],
        }

    # Case 2: document exists — ask Gemini to decide
    llm = ChatGoogleGenerativeAI(
        model=os.getenv("LLM_MODEL", "gemini-2.5-flash"),
        temperature=0.0,  # deterministic routing — we don't want random decisions
    )

    try:
        response = llm.invoke(
            ROUTE_PROMPT.format_messages(query=state["query"])
        ).content.strip()

        lines = response.split("\n")
        decision = lines[0].strip().lower()
        reason = lines[1].replace("Reason:", "").strip() if len(lines) > 1 else "No reason provided."

        # Validate the decision — fall back safely if Gemini returns something unexpected
        if decision not in ("doc_only", "web_only", "both"):
            print(f"   ⚠ Unexpected route '{decision}', defaulting to 'both'")
            decision = "both"
            reason = "Routing response was unclear, defaulting to using all available sources."

        print(f"   Decision: {decision}")
        print(f"   Reason: {reason}")

        return {
            "route_decision": decision,
            "route_reason": reason,
            "current_step": ["routing_complete"],
        }

    except Exception as e:
        # If routing fails for any reason, fall back to "both" — safest default,
        # since it means we don't accidentally skip a source the user needed.
        print(f"   ✗ Router error: {e} — defaulting to 'both'")
        return {
            "route_decision": "both",
            "route_reason": f"Routing failed ({str(e)}), defaulting to using all available sources.",
            "current_step": ["routing_complete"],
            "errors": [str(e)],
        }
