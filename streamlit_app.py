"""Streamlit chat frontend for the Bedrock AgentCore Runtime (Strands agent).

Entry point. Orchestrates:
  * config validation
  * Cognito OAuth 2.0 + PKCE login (``auth``)
  * AgentCore Runtime invocation with SSE streaming (``agentcore``)
  * conversation + AgentCore session-id management (``session``)
  * chat UI (``ui``)

The Strands agent business logic is not touched; this frontend only drives the
deployed AgentCore Runtime through its real HTTPS endpoint.
"""

from __future__ import annotations

import time
import uuid

import streamlit as st

import session as session_mod
import ui
from config import ConfigError, load_config
from auth import CognitoAuth, AuthError
from agentcore import (
    stream_invoke,
    AgentCoreAuthError,
    AgentCoreNetworkError,
    AgentCoreEmptyResponseError,
    AgentCoreError,
)

st.set_page_config(
    page_title="AgentCore Chat",
    page_icon=":material/assistant:",
    layout="wide",
)

session_mod.initialize_session_state()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
try:
    cfg = load_config()
except ConfigError as exc:
    st.title("Setup required")
    ui.show_error(str(exc))
    st.markdown(
        "1. Copy `.env.example` to `.env`.\n"
        "2. Fill in your Cognito + AgentCore values (never commit `.env`).\n"
        "3. Register `http://localhost:8765/callback` as an allowed callback URL "
        "in your Cognito app client (Authorization code grant).\n"
        "4. Save `.env` and rerun the app: ``streamlit run streamlit_app.py``"
    )
    st.stop()

auth = CognitoAuth(cfg)

# ---------------------------------------------------------------------------
# Authentication gate
# ---------------------------------------------------------------------------
if not st.session_state.get("authenticated"):
    st.title("AgentCore Chat")
    st.caption("Sign in with Cognito to start chatting")
    if st.session_state.get("auth_error"):
        ui.show_error(st.session_state["auth_error"])
    if st.button(
        "Log in with Cognito",
        icon=":material/login:",
        width="stretch",
        type="primary",
    ):
        # Blocking authorize -> callback -> token exchange (mirrors the notebook).
        try:
            token = auth.login()
            st.session_state["authenticated"] = True
            st.session_state["access_token"] = token
            st.session_state["auth_error"] = None
            st.rerun()
        except AuthError as exc:
            st.session_state["auth_error"] = str(exc)
            st.rerun()
    st.stop()

# ---------------------------------------------------------------------------
# Resolve a valid access token (re-login if expired/missing)
# ---------------------------------------------------------------------------
access_token = st.session_state.get("access_token")
if not access_token:
    access_token = auth.get_access_token()
    if access_token:
        st.session_state["access_token"] = access_token

if not access_token:
    st.session_state["authenticated"] = False
    st.session_state["auth_error"] = "Your session expired. Please log in again."
    st.rerun()

# ---------------------------------------------------------------------------
# Sidebar (authenticated only)
# ---------------------------------------------------------------------------
def on_logout() -> None:
    st.session_state["authenticated"] = False
    st.session_state["access_token"] = None
    st.session_state["chats"] = {}
    st.session_state["current_chat_id"] = None
    st.session_state["agentcore_session_id"] = None
    st.session_state["auth_error"] = None
    st.session_state.pop("retry_prompt", None)
    st.session_state.pop("retrying", None)

def on_new_chat() -> None:
    session_mod.new_chat()
    st.session_state.pop("retry_prompt", None)
    st.session_state.pop("retrying", None)

def on_open_chat(chat_id: str) -> None:
    session_mod.open_chat(chat_id)
    st.session_state.pop("retry_prompt", None)
    st.session_state.pop("retrying", None)

ui.render_sidebar(
    authenticated=True,
    on_login=None,
    on_logout=on_logout,
    on_new_chat=on_new_chat,
    on_open_chat=on_open_chat,
    auth_error=st.session_state.get("auth_error"),
)

# ---------------------------------------------------------------------------
# Main chat
# ---------------------------------------------------------------------------
st.title("AgentCore Chat")
st.caption("Strands agent via Amazon Bedrock AgentCore Runtime")

# Ensure a current chat exists and restore its AgentCore session id.
if session_mod.get_current_chat_id() is None:
    session_mod.new_chat()
session_mod.restore_agentcore_session_id()

# Render conversation history.
for message in session_mod.current_messages():
    ui.render_message(message)

# ---------------------------------------------------------------------------
# Input handling (typed, suggestion chip, or retry)
# ---------------------------------------------------------------------------
retry_prompt = st.session_state.pop("retry_prompt", None)
retrying = bool(retry_prompt)

prompt: str | None = None
if retrying:
    prompt = retry_prompt
    st.session_state["retrying"] = True
else:
    st.session_state["retrying"] = False
    prompt = ui.render_empty_state()

if prompt:
    # Fresh (non-retry) message: append user message and draw it.
    if not st.session_state.pop("retrying", False):
        session_mod.append_user_message(prompt)
        with st.chat_message("user"):
            st.markdown(prompt)

    # Ensure an AgentCore session id exists for this turn.
    session_id = session_mod.agentcore_session_id()
    if not session_id or len(session_id) < 33:
        # AgentCore requires session IDs >= 33 chars; str(uuid4()) is 36.
        session_id = str(uuid.uuid4())
        session_mod.set_agentcore_session_id(session_id)

    start = time.time()
    error: str | None = None
    blocks: list[dict[str, str]] = []

    try:
        with st.chat_message("assistant", avatar=ui.MATERIAL_ROBOT):
            thinking = st.status(":shimmer[Thinking]")

            # Blocks container goes FIRST so it stays fixed in position.
            # Output placeholder goes AFTER it, so streaming output never
            # pushes the boxes down.
            blocks_container = st.container()
            output_placeholder = st.empty()
            output_parts: list[str] = []

            # Block tracking: each reasoning/tool block gets its own expander,
            # created in arrival order. Output streams inline in the main area.
            block_state = {
                "type": None,        # "reasoning" | "tool" | None
                "parts": [],         # list[str]
                "placeholder": None, # st.empty or None
            }

            # Completed blocks, stored in arrival order for persistence.

            def _flush_current_block() -> None:
                stt = block_state
                if stt["type"] is not None and stt["parts"]:
                    blocks.append({"type": stt["type"], "text": "".join(stt["parts"])})
                if stt["placeholder"] is not None:
                    stt["placeholder"].markdown("".join(stt["parts"]))
                stt["type"] = None
                stt["parts"] = []
                stt["placeholder"] = None

            for chunk in stream_invoke(cfg, access_token, session_id, prompt):
                ctype = chunk["type"]
                text = chunk["text"]

                if ctype == "output":
                    # Flush any pending reasoning/tool block before output.
                    _flush_current_block()
                    output_parts.append(text)
                    output_placeholder.markdown(
                        "".join(output_parts) + " :primary[▍]"
                    )
                else:
                    # Reasoning or tool block. If block type changed, start a new box.
                    if block_state["type"] != ctype:
                        _flush_current_block()
                        block_state["type"] = ctype
                        block_state["parts"] = [text]
                        box_label = "Reasoning" if ctype == "reasoning" else "Tool calls"
                        with blocks_container:
                            block_expander = st.expander(box_label, expanded=True)
                            with block_expander:
                                block_state["placeholder"] = st.empty()
                        block_state["placeholder"].markdown(text)
                    else:
                        # Same block type — append to existing box.
                        block_state["parts"].append(text)
                        block_state["placeholder"].markdown("".join(block_state["parts"]))

            # Finalize the last block if any.
            _flush_current_block()

            thinking.update(
                label=f"Thought for {max(1, round(time.time() - start))} second(s)",
                state="complete",
            )
            # Remove the streaming cursor from the final output.
            if output_parts:
                output_placeholder.markdown("".join(output_parts))
            full_text = "".join(output_parts)
    except AgentCoreAuthError as exc:
        thinking.update(label="Authentication failed", state="error")
        error = str(exc)
        st.session_state["authenticated"] = False
        st.session_state["access_token"] = None
    except AgentCoreEmptyResponseError as exc:
        thinking.update(label="Empty response", state="error")
        error = str(exc)
    except AgentCoreNetworkError as exc:
        thinking.update(label="Network error", state="error")
        error = str(exc)
    except AgentCoreError as exc:
        thinking.update(label="Error", state="error")
        error = str(exc)
    except Exception as exc:  # interrupted stream or unexpected failure
        try:
            thinking.update(label="Interrupted", state="error")
        except Exception:
            pass
        error = f"Unexpected error: {exc}"

    if error:
        ui.show_error(error)
        if not st.session_state.get("authenticated"):
            # Auth failure: force re-login on next run.
            st.rerun()
        else:
            # Offer retry of the same prompt.
            st.session_state["retry_prompt"] = prompt
            st.rerun()
    elif full_text:
        elapsed = time.time() - start
        session_mod.append_assistant_message(
            full_text,
            steps=[],
            seconds=elapsed,
            blocks=blocks,
        )
        st.rerun()
