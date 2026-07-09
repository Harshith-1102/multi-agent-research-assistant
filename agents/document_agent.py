"""
Document Agent
Parses the uploaded PPT/PDF/DOCX and builds the document FAISS index.

WHY THIS AGENT EXISTS:
This agent connects two tools we already built: document_parser.py
(extracts text) and rag_tool.py (embeds + stores it). It's the agent
that runs when the Router Agent decides "doc_only" or "both".

WHY WE CHECK has_doc_index() FIRST:
Parsing and embedding a document costs time and (for embeddings) money.
If the user already uploaded a document earlier in this session and is
now asking a FOLLOW-UP question, we should NOT re-parse and re-embed the
same file again — the index already exists and can just be reused.
"""

from graph.state import ResearchState
from tools.document_parser import parse_document
from tools.rag_tool import build_doc_index, has_doc_index


def document_agent(state: ResearchState) -> dict:
    """
    Parses the uploaded document (if not already done) and builds
    the FAISS index for it.
    """
    print("\n📄 [Document Agent] Running...")

    # Case 1: no document was uploaded — nothing to do
    if not state.get("has_document", False) or not state.get("document_path"):
        print("   No document available — skipping.")
        return {
            "current_step": ["document_processing_skipped"],
        }

    # Case 2: document already indexed earlier this session (e.g. a follow-up
    # question) — don't waste time/money re-parsing and re-embedding it
    if has_doc_index():
        print("   Document already indexed this session — reusing existing index.")
        return {
            "current_step": ["document_processing_skipped_already_indexed"],
        }

    # Case 3: parse the document for the first time
    document_path = state["document_path"]

    try:
        chunks = parse_document(document_path)
        print(f"   Extracted {len(chunks)} chunks from {document_path}")

        if not chunks:
            print("   ⚠ No extractable text found in document.")
            return {
                "document_chunks": [],
                "current_step": ["document_processing_complete_empty"],
                "errors": [f"No text could be extracted from {document_path}"],
            }

        # Build the FAISS index from the parsed chunks
        build_doc_index(chunks)
        print(f"   ✓ Document index built with {len(chunks)} chunks.")

        return {
            "document_chunks": chunks,
            "current_step": ["document_processing_complete"],
        }

    except ValueError as e:
        # Raised by parse_document() for unsupported file types
        print(f"   ✗ Unsupported file type: {e}")
        return {
            "document_chunks": [],
            "current_step": ["document_processing_error"],
            "errors": [str(e)],
        }

    except Exception as e:
        print(f"   ✗ Document processing error: {e}")
        return {
            "document_chunks": [],
            "current_step": ["document_processing_error"],
            "errors": [str(e)],
        }
