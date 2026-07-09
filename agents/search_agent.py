"""
Search Agent
Generates targeted sub-queries from the user's question and fetches
web results via Tavily.

WHY THIS AGENT EXISTS:
This is the web-side counterpart to the Document Agent — it runs when
the Router Agent decides "web_only" or "both". A single broad question
often misses good search results, so we ask Gemini to break it into
2-3 sharper sub-queries first, then search each one separately.

WHY WE CHECK route_decision FIRST:
If the Router decided "doc_only", running a web search would be wasted
time and API cost — this agent should do nothing in that case.
"""

import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from graph.state import ResearchState
from tools.web_search import tavily_search


SUBQUERY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a research strategist. Given a research question, "
        "generate 3 distinct, targeted search queries that together would "
        "gather comprehensive information to answer it. "
        "Return ONLY the 3 queries, one per line, no numbering or bullets."
    )),
    ("human", "Research question: {query}"),
])


def search_agent(state: ResearchState) -> dict:
    """
    Generates sub-queries and searches the web for each, if the Router
    decided this agent should run.
    """
    print("\n🔍 [Search Agent] Running...")

    # Skip entirely if the Router decided web search isn't needed
    route = state.get("route_decision")
    if route == "doc_only":
        print("   Router decided 'doc_only' — skipping web search.")
        return {
            "current_step": ["search_skipped"],
        }

    llm = ChatGoogleGenerativeAI(
        model=os.getenv("LLM_MODEL", "gemini-2.5-flash"),
        temperature=0.2,
    )

    # Step 1: Generate sub-queries
    try:
        sub_queries_text = llm.invoke(
            SUBQUERY_PROMPT.format_messages(query=state["query"])
        ).content.strip()

        sub_queries = [q.strip() for q in sub_queries_text.split("\n") if q.strip()][:3]

        # Safety net: if parsing somehow returns nothing, fall back to the
        # original question itself so we still attempt a search
        if not sub_queries:
            sub_queries = [state["query"]]

    except Exception as e:
        print(f"   ⚠ Sub-query generation failed: {e} — using original question only")
        sub_queries = [state["query"]]

    print(f"   Sub-queries: {sub_queries}")

    # Step 2: Search each sub-query
    all_results = []
    for q in sub_queries:
        results = tavily_search(q, max_results=4)
        all_results.extend(results)

    # Step 3: Deduplicate by URL — different sub-queries can return the same page
    seen_urls = set()
    unique_results = []
    for r in all_results:
        if r["url"] and r["url"] not in seen_urls:
            seen_urls.add(r["url"])
            unique_results.append(r)

    print(f"   Found {len(unique_results)} unique sources.")

    if not unique_results:
        print("   ⚠ No search results found.")

    return {
        "search_queries": sub_queries,
        "search_results": unique_results,
        "current_step": ["search_complete"],
    }
