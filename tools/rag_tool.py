"""
RAG Tool — FAISS vector stores for web and document content.

WHY THIS FILE EXISTS:
This is where embeddings + similarity search actually happen (the step
we discussed that's separate from web search ranking). It converts text
into vectors, stores them, and retrieves the most relevant pieces when
the Compiler Agent needs context to write the final report.

WHY TWO SEPARATE INDEXES (web vs. document):
Keeping web content and uploaded-document content in separate FAISS
indexes lets us:
  1. Search only the relevant one based on the Router Agent's decision
     (doc_only / web_only / both)
  2. Always know which index a retrieved chunk came from, which feeds
     directly into source citations in the final report
"""

import os
from typing import List, Dict, Optional


# Module-level stores — one per source type, built fresh each research session
_web_vectorstore = None
_doc_vectorstore = None
_embeddings = None


def _get_embeddings():
    """
    Lazily creates the Gemini embeddings client (only once, reused after).
    Lazy creation means this file can be imported without immediately
    requiring an API key — the key is only needed when embedding actually happens.
    """
    global _embeddings
    if _embeddings is None:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        _embeddings = GoogleGenerativeAIEmbeddings(
            model=os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
        )
    return _embeddings


def _chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[str]:
    """
    Splits long text into smaller overlapping chunks before embedding.
    WHY: embedding a 10-page document as ONE vector loses detail — chunking
    lets us retrieve just the specific relevant paragraph instead of everything.
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_text(text)


def build_web_index(summaries: List[Dict]) -> None:
    """
    Builds the FAISS index for web search content.

    Args:
        summaries: list of dicts like {"text": str, "location": str (url)}
    """
    global _web_vectorstore
    from langchain_community.vectorstores import FAISS
    from langchain_core.documents import Document

    docs = []
    for item in summaries:
        chunks = _chunk_text(item["text"])
        for chunk in chunks:
            docs.append(Document(
                page_content=chunk,
                metadata={"source_type": "web", "location": item.get("location", "")},
            ))

    if docs:
        _web_vectorstore = FAISS.from_documents(docs, _get_embeddings())


def build_doc_index(chunks: List[Dict]) -> None:
    """
    Builds the FAISS index for uploaded document content (PPT/PDF/DOCX).

    Args:
        chunks: list of dicts like {"text": str, "source_type": str, "location": str}
    """
    global _doc_vectorstore
    from langchain_community.vectorstores import FAISS
    from langchain_core.documents import Document

    docs = []
    for item in chunks:
        sub_chunks = _chunk_text(item["text"])
        for chunk in sub_chunks:
            docs.append(Document(
                page_content=chunk,
                metadata={
                    "source_type": item.get("source_type", "doc"),
                    "location": item.get("location", ""),
                },
            ))

    if docs:
        _doc_vectorstore = FAISS.from_documents(docs, _get_embeddings())


def retrieve_context(query: str, source: str = "both", k: int = 5) -> List[Dict]:
    """
    Retrieves the top-k most relevant chunks for a query.

    Args:
        query: the user's question
        source: "web", "doc", or "both" — which index(es) to search.
                This is set by the Router Agent's decision.
        k: how many chunks to retrieve per index

    Returns:
        List of dicts: [{"text": str, "source_type": str, "location": str}, ...]
        Sorted roughly by relevance (FAISS default ordering).
    """
    results = []

    if source in ("web", "both") and _web_vectorstore is not None:
        web_hits = _web_vectorstore.similarity_search(query, k=k)
        for doc in web_hits:
            results.append({
                "text": doc.page_content,
                "source_type": doc.metadata.get("source_type", "web"),
                "location": doc.metadata.get("location", ""),
            })

    if source in ("doc", "both") and _doc_vectorstore is not None:
        doc_hits = _doc_vectorstore.similarity_search(query, k=k)
        for doc in doc_hits:
            results.append({
                "text": doc.page_content,
                "source_type": doc.metadata.get("source_type", "doc"),
                "location": doc.metadata.get("location", ""),
            })

    return results


def reset_indexes() -> None:
    """
    Clears both vector stores. Call this at the start of a NEW conversation
    (not for follow-ups, which should reuse the existing indexes).
    """
    global _web_vectorstore, _doc_vectorstore
    _web_vectorstore = None
    _doc_vectorstore = None


def has_web_index() -> bool:
    """Lets the orchestrator check if web content has been indexed yet."""
    return _web_vectorstore is not None


def has_doc_index() -> bool:
    """Lets the orchestrator check if document content has been indexed yet."""
    return _doc_vectorstore is not None
