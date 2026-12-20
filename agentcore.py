"""Amazon Bedrock AgentCore Runtime client.

Reuses the exact invocation contract from ``cognito_agentcore_pkce_login.ipynb``:

* ``POST https://bedrock-agentcore.{region}.amazonaws.com/runtimes/{arn}/invocations?qualifier={qualifier}``
* Headers: ``Authorization: Bearer <access_token>``,
  ``X-Amzn-Bedrock-AgentCore-Runtime-Session-Id: <session_id>``,
  ``Content-Type: application/json``, ``Accept: application/json, text/event-stream``
* Payload: ``{"prompt": "<text>"}`` (matches the deployed Strands agent input schema)
* Streaming: ``text/event-stream`` (SSE), consumed incrementally via
  :meth:`requests.Response.iter_lines`.

Only the access token (not the ID token) is sent, per the notebook. Credentials
are never hard-coded; they are passed in by the caller.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import quote

import requests

from config import AgentCoreConfig


class AgentCoreError(RuntimeError):
    """Base error for AgentCore Runtime invocations."""


class AgentCoreAuthError(AgentCoreError):
    """401/403 — the access token is expired, revoked, or not trusted by the
    Runtime's JWT authorizer. Callers should trigger re-authentication."""


class AgentCoreNetworkError(AgentCoreError):
    """Network-level failure (DNS, refused connection, timeout)."""


class AgentCoreEmptyResponseError(AgentCoreError):
    """The Runtime returned HTTP 200 but no usable content."""


# ---------------------------------------------------------------------------
# Raw SSE event logging (for debugging the AgentCore streaming protocol)
# ---------------------------------------------------------------------------

DEBUG_LOG_FILE = Path.home() / ".agentcore_sse_debug.log"


def _log_sse_event(session_id: str, prompt: str, line: str) -> None:
    """Append a raw SSE line to the debug log for later analysis."""
    try:
        ts = datetime.now().isoformat(timespec="milliseconds")
        entry = f"[{ts}] session={session_id} prompt={prompt!r} | {line}\n"
        with open(DEBUG_LOG_FILE, "a", encoding="utf-8") as fh:
            fh.write(entry)
    except OSError:
        pass  # Never let logging break the invocation


def _build_headers(access_token: str, session_id: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "X-Amzn-Bedrock-AgentCore-Runtime-Session-Id": session_id,
    }


# Lifecycle / structural SSE events that carry no user-visible content.
_LIFECYCLE_EVENTS = {
    "contentblockstart",
    "contentblockstop",
    "messagestart",
    "messagestop",
    "end_turn",
    "metadata",
}


def _get_event_type(parsed: Any) -> str | None:
    """Extract the event/type string from a parsed SSE payload, handling nesting."""
    if not isinstance(parsed, dict):
        return None
    for key in ("event", "type"):
        value = parsed.get(key)
        if isinstance(value, str):
            return value
        # Nested: {"event": {"contentBlockDelta": {...}}} or {"event": {"metadata": {...}}}
        if isinstance(value, dict):
            for inner_key in (
                "contentBlockDelta",
                "contentBlockStart",
                "contentBlockStop",
                "messageStart",
                "messageStop",
                "end_turn",
                "metadata",
            ):
                if inner_key in value:
                    return inner_key
    return None


def _extract_text_value(obj: Any) -> str | None:
    """Pull a single user-visible string out of a parsed JSON value."""
    if isinstance(obj, str):
        return obj or None
    if isinstance(obj, (int, float, bool)):
        return str(obj)
    if isinstance(obj, dict):
        for key in ("content", "text", "delta", "message", "completion", "output", "part", "reasoning", "thought"):
            value = obj.get(key)
            if isinstance(value, str) and value:
                return value
            if isinstance(value, (int, float, bool)):
                return str(value)
        for value in obj.values():
            found = _extract_text_value(value)
            if found:
                return found
    if isinstance(obj, list):
        for item in obj:
            found = _extract_text_value(item)
            if found:
                return found
    return None


_TOOL_NAME_HINTS = ("websearch", "tool_use", "tooluse", "search", "google", "bing")
_TOOL_ARG_KEYS = ("keywords", "query", "region", "max_results", "input", "arguments")

# Phrases that strongly indicate reasoning / planning text (not final output).
_REASONING_PHRASES = (
    "i should", "i will", "let me", "i need to", "i want to", "i am going to",
    "i plan to", "i must", "first", "next", "then", "search for", "use the",
    "call the", "invoke", "lookup", "look up",
)

# Phrases that strongly indicate final answer / output (not reasoning).
_OUTPUT_PHRASES = (
    "here's", "here is", "here are", "the answer", "in summary",
    "to conclude", "you can", "you should", "steps:", "ingredients:",
)


def _is_pure_noise(text: str) -> bool:
    """Return True if a chunk is just noise (standalone number, tiny fragment)."""
    stripped = text.strip()
    if not stripped:
        return True
    # Standalone number (e.g. "562") or very short numeric fragment.
    if stripped.isdigit() and len(stripped) <= 4:
        return True
    return False


def _looks_like_reasoning(text: str) -> bool:
    """Heuristic: does a plain-text chunk read like reasoning/planning?"""
    lower = text.lower()
    if any(phrase in lower for phrase in _OUTPUT_PHRASES):
        return False
    return any(phrase in lower for phrase in _REASONING_PHRASES)


def _classify_sse(data: str) -> tuple[str, str]:
    """Classify one SSE ``data:`` payload and extract its text.

    Returns ``(chunk_type, text)`` where ``chunk_type`` is one of
    ``"reasoning"``, ``"tool"``, ``"output"``, or ``"skip"`` (for lifecycle
    events and structural markers that carry no user-visible content).
    """
    data = data.strip()
    if not data:
        return "skip", ""

    try:
        parsed = json.loads(data)
    except json.JSONDecodeError:
        # Plain-text chunk.
        if _is_pure_noise(data):
            return "skip", ""
        # Check reasoning phrases before tool hints so reasoning text isn't
        # misclassified as a tool call just because it mentions a tool name.
        if _looks_like_reasoning(data):
            return "reasoning", data
        lower = data.lower()
        if any(hint in lower for hint in _TOOL_NAME_HINTS):
            return "tool", data
        return "output", data

    # JSON-parsed standalone numbers are noise too.
    if isinstance(parsed, (int, float)) and not isinstance(parsed, bool):
        if abs(parsed) < 10000:
            return "skip", ""

    # Skip lifecycle / structural events entirely.
    event_type = _get_event_type(parsed)
    if isinstance(event_type, str) and event_type.lower() in _LIFECYCLE_EVENTS:
        return "skip", ""

    # Explicit type/event field takes precedence.
    if isinstance(event_type, str):
        lower = event_type.lower()
        if "end_turn" in lower:
            return "skip", ""
        if "contentblockdelta" in lower:
            # contentBlockDelta may carry reasoning, tool-use, or text deltas.
            delta = _extract_delta(parsed)
            if isinstance(delta, dict):
                # Reasoning content: delta.reasoningContent.text
                if "reasoningContent" in delta:
                    text = _extract_text_value(delta["reasoningContent"]) or ""
                    return "reasoning", text
                # Tool use: delta.toolUse / delta.toolCall
                if any(k in delta for k in ("toolUse", "toolCall", "tool_use", "tool_call")):
                    text = _extract_text_value(delta)
                    return "tool", text or json.dumps(delta, ensure_ascii=False)
                # Plain text output: delta.text
                text = _extract_text_value(delta)
                if text:
                    return "output", text
            return "skip", ""
        if "reason" in lower or "thought" in lower or "think" in lower:
            text = _extract_text_value(parsed) or ""
            return "reasoning", text
        if "tool" in lower or "function" in lower:
            text = _extract_text_value(parsed)
            return "tool", text or json.dumps(parsed, ensure_ascii=False)

    # Heuristic: reasoning-like content (nested under reasoning/thought keys).
    if isinstance(parsed, dict):
        for key in ("reasoning", "thought", "thinking", "chainOfThought", "chain_of_thought"):
            if key in parsed:
                text = _extract_text_value(parsed[key]) or _extract_text_value(parsed)
                return "reasoning", text or ""

    # Heuristic: tool-like content (toolUse, toolCall, function, tool args).
    if isinstance(parsed, dict):
        if any(k in parsed for k in ("toolUse", "toolCall", "tool_use", "tool_call", "function")):
            text = _extract_text_value(parsed)
            return "tool", text or json.dumps(parsed, ensure_ascii=False)
        if any(k in parsed for k in _TOOL_ARG_KEYS):
            return "tool", json.dumps(parsed, ensure_ascii=False)

    # Default: extract text for final output.
    text = _find_text_in_json(parsed)
    if text:
        return "output", text

    # Don't dump raw structural JSON as output — skip it.
    return "skip", ""


def _extract_delta(parsed: Any) -> Any:
    """Extract the ``delta`` object from a contentBlockDelta SSE payload."""
    if not isinstance(parsed, dict):
        return None
    event_value = parsed.get("event")
    if isinstance(event_value, dict):
        cbd = event_value.get("contentBlockDelta")
        if isinstance(cbd, dict):
            return cbd.get("delta")
    cbd = parsed.get("contentBlockDelta")
    if isinstance(cbd, dict):
        return cbd.get("delta")
    return None


def _find_text_in_json(obj: Any, depth: int = 0) -> str | None:
    """Recursively search a JSON object for a user-visible text string."""
    if depth > 4:
        return None

    if isinstance(obj, str):
        return obj or None
    if isinstance(obj, (int, float, bool)):
        return str(obj)
    if isinstance(obj, dict):
        for key in ("content", "text", "delta", "message", "completion", "output", "part"):
            value = obj.get(key)
            if isinstance(value, str) and value:
                return value
            if isinstance(value, (int, float, bool)):
                return str(value)
        for value in obj.values():
            found = _find_text_in_json(value, depth + 1)
            if found:
                return found
    if isinstance(obj, list):
        for item in obj:
            found = _find_text_in_json(item, depth + 1)
            if found:
                return found
    return None


def stream_invoke(
    config: AgentCoreConfig,
    access_token: str,
    session_id: str,
    prompt: str,
) -> Iterator[dict[str, str]]:
    """Invoke the AgentCore Runtime and yield typed chunks as they stream.

    Each yielded dict is ``{"type": "<reasoning|tool|output>", "text": "..."}``.
    ``end_turn`` events are skipped and never yielded.

    Raises :class:`AgentCoreAuthError`, :class:`AgentCoreNetworkError`, or
    :class:`AgentCoreEmptyResponseError` so the UI can render the right state.
    """
    payload = {"prompt": prompt}
    headers = _build_headers(access_token, session_id)

    try:
        response = requests.post(
            config.runtime_url,
            headers=headers,
            json=payload,
            stream=True,
            timeout=(15, 300),
        )
    except requests.exceptions.Timeout as exc:
        raise AgentCoreNetworkError(f"AgentCore invocation timed out: {exc}") from exc
    except requests.exceptions.ConnectionError as exc:
        raise AgentCoreNetworkError(
            f"Could not reach AgentCore Runtime: {exc}"
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise AgentCoreNetworkError(f"AgentCore invocation failed: {exc}") from exc

    if response.status_code == 401 or response.status_code == 403:
        raise AgentCoreAuthError(
            f"AgentCore invocation rejected (HTTP {response.status_code}): "
            f"the access token may be expired or not trusted by the Runtime. "
            f"Re-authenticate."
        )
    if not response.ok:
        raise AgentCoreError(
            f"AgentCore invocation failed (HTTP {response.status_code}): "
            f"{response.text[:1500]}"
        )

    content_type = response.headers.get("Content-Type", "").lower()

    yielded_anything = False
    try:
        if "text/event-stream" in content_type:
            for line in response.iter_lines(decode_unicode=True):
                if line is None:
                    continue
                if isinstance(line, bytes):
                    line = line.decode("utf-8")
                if not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                _log_sse_event(session_id, prompt, data)
                chunk_type, text = _classify_sse(data)
                if chunk_type == "skip" or not text:
                    continue
                yielded_anything = True
                yield {"type": chunk_type, "text": text}
        else:
            # Single-shot JSON response.
            try:
                body = response.json()
            except (ValueError, json.JSONDecodeError):
                body = response.text
            chunk_type, text = _classify_sse(
                body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)
            )
            if chunk_type != "skip" and text:
                yielded_anything = True
                yield {"type": chunk_type, "text": text}
    finally:
        response.close()

    if not yielded_anything:
        raise AgentCoreEmptyResponseError(
            "AgentCore returned a successful response with no usable content."
        )
