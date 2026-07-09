"""
Fact-Checker Agent
Cross-references all summaries (web + document) to separate verified
facts from unverified or contradictory claims.

WHY THIS AGENT EXISTS:
The Summarizer gives us individual facts per source, but doesn't tell us
whether those facts AGREE with each other. This agent looks across all
summaries together:
  - If multiple sources agree on something -> verified fact
  - If a claim appears in only one source, or contradicts another
    source -> flagged claim

WHY THIS MATTERS FOR THE HYBRID DOC+WEB SETUP:
If the uploaded PPT says one thing and a web article says something
different, this is exactly where that contradiction gets caught and
surfaced to the user — instead of silently trusting one source over
the other.
"""

import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from graph.state import ResearchState


FACTCHECK_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a rigorous fact-checker. You will receive several source summaries, "
        "each tagged with where it came from (a web URL, or a slide/page number from an "
        "uploaded document). Your job:\n\n"
        "1. Identify claims that are CONFIRMED by multiple sources (verified facts)\n"
        "2. Identify claims that appear in only ONE source, OR that CONTRADICT another "
        "source (flagged claims) — if two sources disagree, flag BOTH versions and note the conflict\n\n"
        "Return your response in EXACTLY this format:\n\n"
        "VERIFIED FACTS:\n"
        "• [fact 1]\n"
        "• [fact 2]\n\n"
        "FLAGGED CLAIMS:\n"
        "• [claim] — Reason: [why flagged, e.g. 'only one source' or 'contradicts web source']\n\n"
        "If there are no items for a section, write 'None' under that heading. "
        "Be specific — extract actual factual claims, not vague statements."
    )),
    ("human", (
        "Research question: {query}\n\n"
        "Source summaries:\n{summaries}"
    )),
])


def _format_summaries_for_prompt(summaries: list) -> str:
    """
    Formats each summary with its source tag so the LLM can see exactly
    where each fact came from when deciding agreement vs. contradiction.
    """
    lines = []
    for s in summaries:
        source_label = (
            f"[Web: {s['location']}]" if s["source_type"] == "web"
            else f"[{s['source_type'].upper()}: {s['location']}]"
        )
        lines.append(f"{source_label} {s['text']}")
    return "\n\n".join(lines)


def factcheck_agent(state: ResearchState) -> dict:
    """
    Analyses all summaries together and separates verified facts from
    flagged/contradictory claims.
    """
    print("\n✅ [Fact-Checker Agent] Running...")

    summaries = state.get("summaries", [])

    if not summaries:
        print("   No summaries available — nothing to fact-check.")
        return {
            "verified_facts": [],
            "flagged_claims": [],
            "current_step": ["factcheck_complete"],
        }

    llm = ChatGoogleGenerativeAI(
        model=os.getenv("LLM_MODEL", "gemini-2.5-flash"),
        temperature=0.0,  # deterministic — fact-checking shouldn't be creative
    )

    formatted_summaries = _format_summaries_for_prompt(summaries)

    try:
        response = llm.invoke(
            FACTCHECK_PROMPT.format_messages(
                query=state["query"],
                summaries=formatted_summaries[:6000],  # cap context size
            )
        ).content.strip()

        verified_facts, flagged_claims = _parse_factcheck_response(response)

        print(f"   ✓ Verified facts: {len(verified_facts)}")
        print(f"   ⚠ Flagged claims: {len(flagged_claims)}")

        return {
            "verified_facts": verified_facts,
            "flagged_claims": flagged_claims,
            "current_step": ["factcheck_complete"],
        }

    except Exception as e:
        print(f"   ✗ Fact-check error: {e}")
        return {
            "verified_facts": [],
            "flagged_claims": [],
            "current_step": ["factcheck_error"],
            "errors": [str(e)],
        }


def _parse_factcheck_response(response: str) -> tuple:
    """
    Parses the LLM's structured response into two clean lists.
    Separated into its own function so it's easy to test independently
    of the actual LLM call.
    """
    verified_facts = []
    flagged_claims = []
    current_section = None

    for line in response.split("\n"):
        line = line.strip()

        if "VERIFIED FACTS" in line.upper():
            current_section = "verified"
            continue
        elif "FLAGGED CLAIMS" in line.upper():
            current_section = "flagged"
            continue

        if line.lower() == "none" or not line:
            continue

        if line.startswith("•") or line.startswith("-"):
            cleaned = line.lstrip("•-").strip()
            if current_section == "verified":
                verified_facts.append(cleaned)
            elif current_section == "flagged":
                flagged_claims.append(cleaned)

    return verified_facts, flagged_claims
