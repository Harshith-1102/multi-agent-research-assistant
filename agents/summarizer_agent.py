"""
Summarizer Agent
Condenses raw web results and document chunks into clean, question-relevant
summaries — each tagged with its source.

WHY THIS AGENT EXISTS:
Raw web results and document chunks are noisy and not focused on the
actual question. This agent extracts just the relevant facts from each
source and produces a short summary.

WHY SOURCE TAGGING HAPPENS HERE:
This is the point where we attach {source_type, location} to every piece
of extracted information. That tag then travels through Fact-Checking and
into the Compiler, which is what lets the final report say "According to
Slide 4" or "According to [url]" instead of giving unsourced claims.
"""

import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from graph.state import ResearchState


SUMMARIZE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a precise research summarizer. "
        "Given a research question and a piece of source content, extract ONLY "
        "the facts, figures, and claims relevant to answering the question. "
        "Be concise (2-4 sentences). Do NOT add opinions or interpretation. "
        "If the content has nothing relevant to the question, respond with exactly: NOT_RELEVANT"
    )),
    ("human", (
        "Research question: {query}\n\n"
        "Source content:\n{content}"
    )),
])


def _summarize_one(llm, query: str, content: str) -> str:
    """Helper: summarizes a single piece of content, capped to avoid huge token usage."""
    result = llm.invoke(
        SUMMARIZE_PROMPT.format_messages(
            query=query,
            content=content[:2000],  # cap input length
        )
    ).content.strip()
    return result


def summarizer_agent(state: ResearchState) -> dict:
    """
    Summarizes both web search results and document chunks (whichever are
    present), tagging each summary with its source for later citation.
    """
    print("\n📝 [Summarizer Agent] Running...")

    llm = ChatGoogleGenerativeAI(
        model=os.getenv("LLM_MODEL", "gemini-2.5-flash"),
        temperature=0.1,
    )

    summaries = []
    query = state["query"]

    # ── Summarize web search results ────────────────────────────────────
    web_results = state.get("search_results", [])
    for i, result in enumerate(web_results):
        content = result.get("content", "")
        if not content.strip():
            continue

        try:
            summary_text = _summarize_one(llm, query, content)

            if summary_text == "NOT_RELEVANT":
                print(f"   - Web source {i+1}: not relevant, skipped")
                continue

            summaries.append({
                "text": summary_text,
                "source_type": "web",
                "location": result.get("url", "Unknown URL"),
            })
            print(f"   ✓ Summarized web source {i+1}/{len(web_results)}")

        except Exception as e:
            print(f"   ✗ Error summarizing web source {i+1}: {e}")
            continue

    # ── Summarize document chunks ───────────────────────────────────────
    doc_chunks = state.get("document_chunks", [])
    for i, chunk in enumerate(doc_chunks):
        content = chunk.get("text", "")
        if not content.strip():
            continue

        try:
            summary_text = _summarize_one(llm, query, content)

            if summary_text == "NOT_RELEVANT":
                print(f"   - Document chunk {i+1} ({chunk.get('location')}): not relevant, skipped")
                continue

            summaries.append({
                "text": summary_text,
                "source_type": chunk.get("source_type", "doc"),
                "location": chunk.get("location", "Unknown location"),
            })
            print(f"   ✓ Summarized document chunk {i+1}/{len(doc_chunks)} ({chunk.get('location')})")

        except Exception as e:
            print(f"   ✗ Error summarizing document chunk {i+1}: {e}")
            continue

    print(f"   Total relevant summaries: {len(summaries)}")

    return {
        "summaries": summaries,
        "current_step": ["summarization_complete"],
    }
