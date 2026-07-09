"""
Compiler Agent
Retrieves the most relevant context via RAG and writes the final
markdown report — with every claim cited to its source.

WHY THIS AGENT EXISTS:
This is the last step in the pipeline. Verified facts and flagged claims
tell us WHAT we know, but we still need a coherent, readable report.
This agent also performs the RAG retrieval step — pulling the most
relevant chunks from the web and/or document FAISS indexes (the one
place embeddings matter, as opposed to Tavily's separate web ranking).

WHY IT RESPECTS route_decision:
If the Router decided "doc_only", there's no point retrieving from the
web index (it may not even be built). Using the same routing decision
here keeps every agent's behavior consistent.

WHY EVERY CLAIM IS CITED:
This is what fulfills the original ask — instead of giving a bare
answer, the report says "According to Slide 4..." or "According to
[url]...", so the user can verify or dig deeper into any claim.
"""

import os
from datetime import datetime
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from graph.state import ResearchState
from tools.rag_tool import retrieve_context


COMPILE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are an expert research analyst and technical writer. "
        "Using the provided verified facts, flagged claims, and retrieved context, "
        "write a clear, well-structured research report in Markdown.\n\n"
        "CRITICAL RULE: every factual claim in your report MUST include an inline "
        "citation showing where it came from, in this format: "
        "(Source: Slide 4) or (Source: example.com) or (Source: Page 2).\n"
        "Use the source location exactly as given in the input — do not invent sources.\n\n"
        "Follow this structure:\n"
        "# [Research Title]\n"
        "> **Summary:** One-sentence answer to the question.\n\n"
        "## Key Findings\n"
        "[Bullet points of verified facts, each with a source citation]\n\n"
        "## Detailed Analysis\n"
        "[2-3 paragraphs of analysis, every claim cited]\n\n"
        "## Claims Requiring Further Verification\n"
        "[Flagged claims, each with a source citation and the reason it was flagged]\n\n"
        "## Sources Consulted\n"
        "[List every unique source location used above]\n\n"
        "## Conclusion\n"
        "[Concise conclusion answering the original question]\n\n"
        "Do NOT invent information not present in the provided context."
    )),
    ("human", (
        "Research question: {query}\n\n"
        "VERIFIED FACTS:\n{verified_facts}\n\n"
        "FLAGGED CLAIMS:\n{flagged_claims}\n\n"
        "RETRIEVED CONTEXT (with sources):\n{rag_context}"
    )),
])


def _format_rag_context(chunks: list) -> str:
    """
    Formats retrieved RAG chunks with their source tags visible to the LLM,
    so it can cite them correctly in the report.
    """
    if not chunks:
        return "No additional context retrieved."

    lines = []
    for c in chunks:
        lines.append(f"[Source: {c['location']}]\n{c['text']}")
    return "\n\n".join(lines)


def compiler_agent(state: ResearchState) -> dict:
    """
    Retrieves relevant RAG context (respecting the Router's decision) and
    generates the final cited markdown report.
    """
    print("\n📄 [Compiler Agent] Running...")

    llm = ChatGoogleGenerativeAI(
        model=os.getenv("LLM_MODEL", "gemini-2.5-flash"),
        temperature=0.3,
    )

    # Step 1: Retrieve RAG context from the appropriate index/indexes
    route = state.get("route_decision", "both")
    # Map our route_decision values to rag_tool's expected source values
    source_map = {"doc_only": "doc", "web_only": "web", "both": "both"}
    rag_source = source_map.get(route, "both")

    try:
        retrieved_chunks = retrieve_context(state["query"], source=rag_source, k=5)
        print(f"   Retrieved {len(retrieved_chunks)} chunks from '{rag_source}' index/indexes.")
    except Exception as e:
        print(f"   ⚠ RAG retrieval failed: {e}")
        retrieved_chunks = []

    rag_context_str = _format_rag_context(retrieved_chunks)

    # Step 2: Prepare inputs for the prompt
    verified_facts = "\n".join(
        f"• {f}" for f in state.get("verified_facts", [])
    ) or "No verified facts found."

    flagged_claims = "\n".join(
        f"• {c}" for c in state.get("flagged_claims", [])
    ) or "No flagged claims."

    # Step 3: Generate the report
    try:
        report = llm.invoke(
            COMPILE_PROMPT.format_messages(
                query=state["query"],
                verified_facts=verified_facts,
                flagged_claims=flagged_claims,
                rag_context=rag_context_str[:4000],  # cap context size
            )
        ).content.strip()

        # Save report to disk for record-keeping
        reports_dir = os.getenv("REPORTS_DIR", "./outputs")
        os.makedirs(reports_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(reports_dir, f"report_{timestamp}.md")
        with open(filepath, "w") as f:
            f.write(report)
        print(f"   ✓ Report saved to {filepath}")

        return {
            "rag_context": rag_context_str,
            "final_report": report,
            "current_step": ["complete"],
        }

    except Exception as e:
        print(f"   ✗ Compiler error: {e}")
        return {
            "final_report": f"Report generation failed: {str(e)}",
            "current_step": ["error"],
            "errors": [str(e)],
        }
