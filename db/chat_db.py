"""
SQLite-backed chat history storage.

WHY THIS FILE EXISTS:
Chat history needs to be PERSISTENT — it must survive an app restart or
browser refresh. SQLite stores everything in a single local file with
no server setup required, making it the right tool for this project's scale.

WHERE THIS IS USED:
- streamlit_app.py: calls these functions whenever a user sends a message
- graph/orchestrator.py: calls get_history() to give Gemini context
  when answering follow-up questions
"""

import sqlite3
import os
import uuid
from datetime import datetime
from typing import List, Dict, Optional

# Database file lives at the project root
DB_PATH = os.path.join(os.path.dirname(__file__), "..", "chat_history.db")


def init_db() -> None:
    """
    Creates the database file and required tables if they don't exist.
    Call this ONCE when the app starts up.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # One row per conversation thread
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            title TEXT,
            document_name TEXT,
            created_at TEXT
        )
    """)

    # One row per message within a conversation
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            role TEXT,
            content TEXT,
            route_decision TEXT,
            created_at TEXT,
            FOREIGN KEY (session_id) REFERENCES sessions (session_id)
        )
    """)

    conn.commit()
    conn.close()


def create_session(title: str, document_name: Optional[str] = None) -> str:
    """
    Starts a new conversation thread.
    Called when the user asks their FIRST question (not a follow-up).

    Returns: the new session_id (a UUID string)
    """
    session_id = str(uuid.uuid4())
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO sessions (session_id, title, document_name, created_at) VALUES (?, ?, ?, ?)",
        (session_id, title, document_name, datetime.now().isoformat()),
    )
    conn.commit()
    conn.close()
    return session_id


def add_message(
    session_id: str,
    role: str,
    content: str,
    route_decision: Optional[str] = None,
) -> None:
    """
    Saves one message to a session — called after every user question
    AND after every assistant answer.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO messages (session_id, role, content, route_decision, created_at) VALUES (?, ?, ?, ?, ?)",
        (session_id, role, content, route_decision, datetime.now().isoformat()),
    )
    conn.commit()
    conn.close()


def get_history(session_id: str) -> List[Dict]:
    """
    Retrieves all messages for a session, oldest first.
    Used by the orchestrator to give Gemini conversation context
    when answering a follow-up question.

    Returns: [{"role": "user", "content": "..."}, ...]
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id ASC",
        (session_id,),
    )
    rows = cursor.fetchall()
    conn.close()
    return [{"role": r[0], "content": r[1]} for r in rows]


def list_sessions() -> List[Dict]:
    """
    Returns all past conversation threads, most recent first.
    Used to populate a "chat history" sidebar in Streamlit.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT session_id, title, document_name, created_at FROM sessions ORDER BY created_at DESC"
    )
    rows = cursor.fetchall()
    conn.close()
    return [
        {"session_id": r[0], "title": r[1], "document_name": r[2], "created_at": r[3]}
        for r in rows
    ]


def delete_session(session_id: str) -> None:
    """Deletes a session and all its messages. Used by a 'clear chat' button."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
    cursor.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
    conn.commit()
    conn.close()
