"""Conversation + AgentCore session management.

Conversations live in Streamlit session state (a dict of chat id -> messages).
Each conversation tracks its own AgentCore session id so the Runtime session is
preserved across messages. A local file persists chat_id -> session_id so the
mapping survives a Streamlit restart.

Per Streamlit guidance, all per-user data lives in ``st.session_state`` (never
module-level mutable state, which would be shared across all users).
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

# Local persistence file for chat_id -> AgentCore session id mapping.
SESSION_MAP_FILE = Path.home() / ".agentcore_session_map.json"


def new_chat_id() -> str:
    return uuid.uuid4().hex


def _load_session_map() -> dict[str, str]:
    if not SESSION_MAP_FILE.exists():
        return {}
    try:
        return json.loads(SESSION_MAP_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _save_session_map(mapping: dict[str, str]) -> None:
    tmp = SESSION_MAP_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    try:
        import os

        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(SESSION_MAP_FILE)
    try:
        os.chmod(SESSION_MAP_FILE, 0o600)
    except OSError:
        pass


def initialize_session_state() -> None:
    """Initialize all session-state keys in one clear place."""
    import streamlit as st

    st.session_state.setdefault("chats", {})            # chat_id -> [messages]
    st.session_state.setdefault("current_chat_id", None)
    st.session_state.setdefault("agentcore_session_id", None)
    st.session_state.setdefault("authenticated", False)
    st.session_state.setdefault("auth_error", None)
    st.session_state.setdefault("pending_prompt", None)  # for retry / suggestions


def get_current_chat_id() -> str | None:
    import streamlit as st
    return st.session_state.get("current_chat_id")


def current_messages() -> list[dict[str, Any]]:
    import streamlit as st
    chat_id = st.session_state.get("current_chat_id")
    if chat_id is None:
        return []
    return st.session_state.setdefault("chats", {}).setdefault(chat_id, [])


def agentcore_session_id() -> str | None:
    import streamlit as st
    return st.session_state.get("agentcore_session_id")


def set_agentcore_session_id(session_id: str) -> None:
    import streamlit as st

    st.session_state["agentcore_session_id"] = session_id
    chat_id = st.session_state.get("current_chat_id")
    if chat_id is None:
        return
    mapping = _load_session_map()
    mapping[chat_id] = session_id
    _save_session_map(mapping)


def restore_agentcore_session_id() -> str | None:
    """Restore the AgentCore session id for the current chat, if persisted."""
    import streamlit as st

    chat_id = st.session_state.get("current_chat_id")
    if chat_id is None:
        return None
    mapping = _load_session_map()
    session_id = mapping.get(chat_id)
    if session_id:
        st.session_state["agentcore_session_id"] = session_id
    return session_id


def new_chat() -> None:
    """Start a fresh conversation (and a fresh AgentCore session id)."""
    import streamlit as st

    chats = st.session_state.setdefault("chats", {})
    current = st.session_state.get("current_chat_id")
    if current is not None and chats.get(current):
        # Current chat has content: start a new one.
        st.session_state["current_chat_id"] = new_chat_id()
    # Ensure a current chat always exists.
    if st.session_state.get("current_chat_id") is None:
        st.session_state["current_chat_id"] = new_chat_id()
    chats.setdefault(st.session_state["current_chat_id"], [])
    st.session_state["agentcore_session_id"] = None
    st.session_state["pending_prompt"] = None


def open_chat(chat_id: str) -> None:
    """Switch to an existing conversation and restore its AgentCore session id."""
    import streamlit as st

    st.session_state["current_chat_id"] = chat_id
    st.session_state["agentcore_session_id"] = None
    st.session_state["pending_prompt"] = None
    restore_agentcore_session_id()


def append_user_message(content: str) -> str:
    """Append a user message to the current chat; return its stable id."""
    import streamlit as st

    chat_id = st.session_state.get("current_chat_id")
    if chat_id is None:
        new_chat()
        chat_id = st.session_state["current_chat_id"]
    message_id = uuid.uuid4().hex
    st.session_state["chats"].setdefault(chat_id, []).append(
        {"id": message_id, "role": "user", "content": content}
    )
    # Move this chat to the front so it's listed most-recent-first.
    chats = st.session_state["chats"]
    chats[chat_id] = chats.pop(chat_id)
    st.session_state["agentcore_session_id"] = restore_agentcore_session_id()
    return message_id


def append_assistant_message(
    content: str,
    steps: list[dict[str, str]] | None = None,
    seconds: float | None = None,
    message_id: str | None = None,
    blocks: list[dict[str, str]] | None = None,
) -> str:
    import streamlit as st

    chat_id = st.session_state.get("current_chat_id")
    if chat_id is None:
        new_chat()
        chat_id = st.session_state["current_chat_id"]
    if message_id is None:
        message_id = uuid.uuid4().hex
    message: dict[str, Any] = {"id": message_id, "role": "assistant", "content": content}
    if steps:
        message["steps"] = steps
    if blocks:
        message["blocks"] = blocks
    if seconds is not None:
        message["seconds"] = seconds
    st.session_state["chats"].setdefault(chat_id, []).append(message)
    chats = st.session_state["chats"]
    chats[chat_id] = chats.pop(chat_id)
    return message_id
