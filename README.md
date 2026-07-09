# 🔬 Multi-Agent Research Assistant (v2)

An autonomous research system that combines **live web search** with **your own uploaded documents** (PPTX/PDF/DOCX), uses a **Router Agent** to decide which sources to consult per question, cross-references claims for accuracy, and supports **persistent multi-turn conversations**.

---

## 🗺️ Architecture

```
First question + (optional) document upload
            │
            ▼
   ┌─────────────────┐
   │  Router Agent     │ ← auto-decides: doc_only / web_only / both
   └─────────────────┘
            │
    ┌───────┴────────┐
    ▼                ▼
Document Agent   Search Agent
(PPT/PDF/DOCX)   (Tavily web search)
    │                │
    └───────┬────────┘
            ▼
     Summarizer Agent      (tags every fact with its source)
            ▼
     Fact-Checker Agent    (cross-references claims, flags contradictions)
            ▼
     Compiler Agent        (RAG retrieval + cited final report)
            ▼
       Final Report (saved to SQLite + outputs/)
            ▼
  ┌─────────────────────────┐
  │  Follow-up question?      │
  │  → Skip full pipeline      │
  │  → Retrieve from FAISS     │
  │  → Answer using chat history│
  └─────────────────────────┘
```

| Agent | Role |
|---|---|
| 🧭 **Router** | Decides which source(s) to use per question |
| 📄 **Document Agent** | Parses PPTX/PDF/DOCX, builds a FAISS index |
| 🔍 **Search Agent** | Generates sub-queries, searches the web via Tavily |
| 📝 **Summarizer** | Extracts relevant facts, tags each with its source |
| ✅ **Fact-Checker** | Cross-references claims, flags contradictions |
| 📄 **Compiler** | RAG retrieval + final report with inline citations |

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set up API keys

```bash
cp .env.example .env
```

Edit `.env`:
```
GOOGLE_API_KEY=AIza...
TAVILY_API_KEY=tvly-...
```

Get keys: [Google Gemini](https://aistudio.google.com/apikey) (free) · [Tavily](https://tavily.com) (free tier: 1000 searches/month)

### 3. Run

```bash
streamlit run streamlit_app.py
```

---

## 💡 How to use it

1. **(Optional)** Upload a PPTX, PDF, or DOCX file
2. Ask your question
3. The Router Agent decides automatically whether to use your document, the web, or both — you'll see a badge (`📍 doc_only` / `📍 web_only` / `📍 both`) showing its decision
4. Ask follow-up questions in the same chat — these are answered quickly using the already-indexed content + conversation history, without re-running the full pipeline
5. Past conversations appear in the sidebar and persist across app restarts

---

## ⚠️ Known limitation: FAISS indexes are in-memory only

Chat **text** history is saved permanently in SQLite (`chat_history.db`) and will survive an app restart. However, the **FAISS vector indexes** (used for retrieval) live in memory and are lost on restart.

**Practical effect:** if you restart the app and reopen an old conversation from the sidebar, you can read the old messages, but asking a *new* follow-up on that old session won't have the original document/web content to retrieve from until you start a new conversation with that document re-uploaded.

**Why we built it this way:** persisting FAISS indexes to disk per-session is a reasonable v3 upgrade, but adds real complexity (index serialization, storage management per session). We prioritized the multi-agent routing and citation features first, per project scope.

---

## 📁 Project Structure

```
research_assistant_v2/
├── agents/
│   ├── router_agent.py        # Decides doc_only / web_only / both
│   ├── document_agent.py      # Parses uploaded files, builds doc FAISS index
│   ├── search_agent.py        # Web search via Tavily
│   ├── summarizer_agent.py    # Tags facts with their source
│   ├── factcheck_agent.py     # Cross-references claims
│   └── compiler_agent.py      # RAG retrieval + cited report generation
├── tools/
│   ├── document_parser.py     # PPTX/PDF/DOCX → text chunks with location tags
│   ├── web_search.py          # Tavily API wrapper
│   └── rag_tool.py            # Dual FAISS indexes (web + doc) + retrieval
├── graph/
│   ├── state.py                # Shared LangGraph state schema
│   └── orchestrator.py        # Wires agents together + follow-up shortcut
├── db/
│   └── chat_db.py              # SQLite persistent chat history
├── streamlit_app.py            # Web UI
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🛠️ Tech Stack

- **LangGraph** — multi-agent orchestration
- **Google Gemini (gemini-1.5-flash)** — every agent's reasoning
- **Tavily** — AI-optimized web search
- **FAISS** — local vector database for RAG
- **python-pptx / pypdf / python-docx** — multi-format document parsing
- **SQLite** — persistent chat history
- **Streamlit** — web interface

---

## ☁️ Deploy on Streamlit Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io) → New app
3. Main file: `streamlit_app.py`
4. Add secrets in **Settings → Secrets**:
   ```toml
   GOOGLE_API_KEY = "AIza..."
   TAVILY_API_KEY = "tvly-..."
   ```
5. Deploy ✅

---

## 📜 License

MIT — free to use, modify, and distribute.
