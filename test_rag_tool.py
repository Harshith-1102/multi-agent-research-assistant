"""
Run this on YOUR machine (where faiss-cpu, langchain, and your Google (Gemini) key
are available) to verify rag_tool.py works correctly end-to-end.

Usage:
    python test_rag_tool.py

Make sure your .env has GOOGLE_API_KEY set, and you've run:
    pip install faiss-cpu langchain langchain-google-genai langchain-community langchain-text-splitters
"""

from dotenv import load_dotenv
load_dotenv()

from tools.rag_tool import (
    build_web_index,
    build_doc_index,
    retrieve_context,
    reset_indexes,
    has_web_index,
    has_doc_index,
)

print("=== Test 1: Fresh state ===")
reset_indexes()
assert not has_web_index()
assert not has_doc_index()
print("✅ Passed\n")

print("=== Test 2: Build web index ===")
web_summaries = [
    {"text": "Quantum computers use qubits instead of classical bits to perform computations.", "location": "https://example.com/quantum-basics"},
    {"text": "Google announced a quantum chip with significantly reduced error rates in 2024.", "location": "https://example.com/google-quantum"},
]
build_web_index(web_summaries)
assert has_web_index()
print("✅ Web index built\n")

print("=== Test 3: Build document index ===")
doc_chunks = [
    {"text": "Our Q3 revenue grew 12% year over year, driven by strong product adoption.", "source_type": "ppt", "location": "Slide 4"},
    {"text": "The competitive landscape shows three major players in this market segment.", "source_type": "ppt", "location": "Slide 7"},
]
build_doc_index(doc_chunks)
assert has_doc_index()
print("✅ Document index built\n")

print("=== Test 4: Retrieve from web only ===")
results = retrieve_context("What did Google announce about quantum computing?", source="web", k=2)
print(f"Retrieved {len(results)} chunks from web index:")
for r in results:
    print(f"  [{r['source_type']}] ({r['location']}) {r['text'][:60]}...")
assert len(results) > 0
assert all(r["source_type"] == "web" for r in results)
print("✅ Passed\n")

print("=== Test 5: Retrieve from doc only ===")
results = retrieve_context("What was the revenue growth?", source="doc", k=2)
print(f"Retrieved {len(results)} chunks from doc index:")
for r in results:
    print(f"  [{r['source_type']}] ({r['location']}) {r['text'][:60]}...")
assert len(results) > 0
assert all(r["source_type"] == "ppt" for r in results)
print("✅ Passed\n")

print("=== Test 6: Retrieve from both ===")
results = retrieve_context("Tell me about the company and quantum computing", source="both", k=2)
print(f"Retrieved {len(results)} chunks from both indexes:")
for r in results:
    print(f"  [{r['source_type']}] ({r['location']}) {r['text'][:60]}...")
assert len(results) > 0
print("✅ Passed\n")

print("🎉 ALL TESTS PASSED — rag_tool.py works correctly!")
