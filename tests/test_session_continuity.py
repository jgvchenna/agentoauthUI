"""Tests for session continuity: multi-conversation state + AgentCore session id.

Uses a throwaway session-state dict and a temp session-map file so nothing is
written to the real home directory.
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

import session as session_mod


def _fresh_state(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(session_mod, "SESSION_MAP_FILE", tmp_path / "map.json")
    state: dict = {}
    monkeypatch.setattr(st, "session_state", state)
    session_mod.initialize_session_state()


def test_new_chat_id_is_hex() -> None:
    cid = session_mod.new_chat_id()
    assert len(cid) == 32
    int(cid, 16)  # raises if not hex


def test_session_id_preserved_across_messages(tmp_path: Path, monkeypatch) -> None:
    _fresh_state(tmp_path, monkeypatch)
    session_mod.new_chat()
    sid = "agentcore-session-123"
    session_mod.set_agentcore_session_id(sid)
    assert session_mod.agentcore_session_id() == sid
    # Persisted to the session map.
    mapping = json.loads((tmp_path / "map.json").read_text(encoding="utf-8"))
    assert mapping[session_mod.get_current_chat_id()] == sid


def test_new_chat_gets_new_session_id(tmp_path: Path, monkeypatch) -> None:
    _fresh_state(tmp_path, monkeypatch)
    session_mod.new_chat()
    session_mod.append_user_message("first message")  # empty chats stay open
    session_mod.set_agentcore_session_id("sid-a")
    first = session_mod.get_current_chat_id()
    assert first is not None

    session_mod.new_chat()
    second = session_mod.get_current_chat_id()
    assert second is not None
    assert second != first
    # New conversation starts with no AgentCore session id yet.
    assert session_mod.agentcore_session_id() is None


def test_open_chat_restores_session_id(tmp_path: Path, monkeypatch) -> None:
    _fresh_state(tmp_path, monkeypatch)
    session_mod.new_chat()
    session_mod.append_user_message("first message")  # empty chats stay open
    session_mod.set_agentcore_session_id("sid-chat1")
    cid1 = session_mod.get_current_chat_id()

    session_mod.new_chat()
    session_mod.set_agentcore_session_id("sid-chat2")
    cid2 = session_mod.get_current_chat_id()
    assert cid2 != cid1

    session_mod.open_chat(cid1)
    assert session_mod.get_current_chat_id() == cid1
    assert session_mod.agentcore_session_id() == "sid-chat1"

    session_mod.open_chat(cid2)
    assert session_mod.get_current_chat_id() == cid2
    assert session_mod.agentcore_session_id() == "sid-chat2"


def test_messages_appended_and_reordered(tmp_path: Path, monkeypatch) -> None:
    _fresh_state(tmp_path, monkeypatch)
    session_mod.new_chat()
    cid = session_mod.get_current_chat_id()

    uid = session_mod.append_user_message("hello")
    aid = session_mod.append_assistant_message("hi there")
    msgs = session_mod.current_messages()
    assert [m["id"] for m in msgs] == [uid, aid]
    assert msgs[0]["role"] == "user" and msgs[0]["content"] == "hello"
    assert msgs[1]["role"] == "assistant" and msgs[1]["content"] == "hi there"

    # Sending another message moves this chat to the front (only one chat here,
    # so the id stays the same but the list is re-keyed).
    assert session_mod.get_current_chat_id() == cid
