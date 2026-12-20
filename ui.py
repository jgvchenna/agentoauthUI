"""UI helpers for the chat interface.

Built on Streamlit's native chat elements (``st.chat_message``, ``st.chat_input``,
``st.write_stream``, ``st.status``) per ``references/chat-ui.md``. Pure Streamlit:
no custom HTML/CSS.
"""

from __future__ import annotations

import streamlit as st

MATERIAL_ROBOT = ":material/robot:"
MATERIAL_REFRESH = ":material/refresh:"


def render_sidebar(
    *,
    authenticated: bool,
    on_login,
    on_logout,
    on_new_chat,
    on_open_chat,
    auth_error: str | None = None,
) -> None:
    """Sidebar: auth status, New chat, conversation history, session selection."""
    with st.sidebar:
        st.title(":material/assistant:")
        st.caption("AgentCore chat")

        st.divider()

        # ---- Authentication ----
        st.subheader("Authentication", anchor=False)
        if auth_error:
            st.error(auth_error, icon=":material/error:")
        if not authenticated:
            st.button(
                "Log in with Cognito",
                icon=":material/login:",
                width="stretch",
                on_click=on_login,
            )
        else:
            st.caption("Signed in via Cognito")
            st.button(
                "Log out",
                icon=":material/logout:",
                width="stretch",
                on_click=on_logout,
            )

        st.divider()

        # ---- Conversations ----
        st.subheader("Conversations", anchor=False)
        st.button(
            "New chat",
            icon=":material/edit_square:",
            width="stretch",
            on_click=on_new_chat,
        )

        chats = st.session_state.get("chats", {})
        current_id = st.session_state.get("current_chat_id")

        st.caption("Recent")
        with st.container(gap=None):
            for chat_id, chat in reversed(list(chats.items())):
                if not chat:
                    continue
                label = chat[0]["content"][:48]
                is_open = chat_id == current_id
                st.button(
                    f"**{label}**" if is_open else label,
                    type="tertiary" if is_open else "secondary",
                    key=f"chat_{chat_id}",
                    on_click=on_open_chat,
                    args=(chat_id,),
                )


def render_message(message: dict) -> None:
    """Replay a single stored message (user or assistant) from history."""
    role = message["role"]
    avatar = None if role == "user" else MATERIAL_ROBOT
    with st.chat_message(role, avatar=avatar):
        # Render reasoning / tool blocks first, in arrival order.
        blocks = message.get("blocks")
        if blocks:
            for idx, block in enumerate(blocks):
                block_type = block.get("type", "reasoning")
                block_text = block.get("text", "")
                box_label = "Reasoning" if block_type == "reasoning" else "Tool calls"
                with st.expander(f"{box_label} {idx + 1}", expanded=True):
                    st.markdown(block_text)

        # Render the final answer content after all blocks.
        st.markdown(message["content"])

        if role == "assistant":
            # Replay tool / thinking steps as complete (no shimmer) and collapsed.
            steps = message.get("steps")
            seconds = message.get("seconds")
            if steps:
                label = (
                    f"Thought for {seconds} second"
                    if seconds is not None and seconds == 1
                    else f"Thought for {seconds} seconds"
                    if seconds is not None
                    else "Thinking"
                )
                with st.status(label, state="complete"):
                    for step in steps:
                        with st.status(step.get("label", "Step"), state="complete"):
                            st.markdown(step.get("detail", ""))


def render_empty_state() -> str | None:
    """Show suggestion chips when the conversation is empty.

    Returns a prompt selected from a suggestion chip, or ``None``.
    """
    SUGGESTIONS = {
        ":blue[:material/help:] What can you help me with?": "What can you help me with?",
        ":green[:material/robot:] Introduce yourself": "Please introduce yourself.",
        ":orange[:material/note:] How does session continuity work?": (
            "How does session continuity work across messages?"
        ),
    }

    prompt = st.chat_input("Ask a question")

    current_chat_id = st.session_state.get("current_chat_id")
    chats = st.session_state.get("chats", {})
    is_empty = not chats.get(current_chat_id)

    if is_empty:
        suggestions_slot = st.empty()
        selected = suggestions_slot.pills(
            "Try asking:",
            list(SUGGESTIONS.keys()),
            label_visibility="collapsed",
        )
        if selected:
            prompt = SUGGESTIONS[selected]
            suggestions_slot.empty()  # hide chips before the first reply

    return prompt


def show_error(message: str, *, icon: str = ":material/error:") -> None:
    st.error(message, icon=icon)
