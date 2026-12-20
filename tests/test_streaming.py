"""Tests for AgentCore streaming behavior and error classification.

Mocks ``requests.post`` so no network is used. Covers SSE chunk extraction,
auth errors (401/403), network failures, empty responses, and single-shot JSON.
"""

from __future__ import annotations

import json

import agentcore as ac
from agentcore import (
    AgentCoreAuthError,
    AgentCoreEmptyResponseError,
    AgentCoreNetworkError,
    stream_invoke,
)
from config import AgentCoreConfig


def make_config(**overrides) -> AgentCoreConfig:
    data = dict(
        aws_region="ap-south-1",
        cognito_domain="https://example.auth.ap-south-1.amazoncognito.com",
        cognito_client_id="cid",
        cognito_client_secret="secret",
        redirect_uri="http://localhost:8765/callback",
        oauth_scopes=["openid", "email"],
        agent_runtime_arn=(
            "arn:aws:bedrock-agentcore:ap-south-1:123456789012:runtime/test-agent"
        ),
        runtime_qualifier="DEFAULT",
        callback_port=8765,
    )
    data.update(overrides)
    return AgentCoreConfig(**data)


class FakeResponse:
    def __init__(self, status_code, headers, lines, text=""):
        self.status_code = status_code
        self.headers = headers
        self._lines = list(lines)
        self.ok = 200 <= status_code < 400
        self._text = text
        self.closed = False

    def iter_lines(self, decode_unicode=True):
        for line in self._lines:
            yield line

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.closed = True

    def json(self):
        return json.loads(self._text)


def fake_post_factory(response):
    def fake_post(url, headers, json, stream, timeout):
        return response

    return fake_post


def test_sse_stream_yields_text_chunks(monkeypatch):
    cfg = make_config()
    lines = [
        "data: hello",
        "data: world",
        'data: {"content": " from json"}',
        ": comment line",
        "event: message",
        "data: ",
    ]
    resp = FakeResponse(
        200, {"Content-Type": "text/event-stream"}, lines
    )
    monkeypatch.setattr(ac.requests, "post", fake_post_factory(resp))
    chunks = list(stream_invoke(cfg, "token", "session", "prompt"))
    assert chunks == [
        {"type": "output", "text": "hello"},
        {"type": "output", "text": "world"},
        {"type": "output", "text": " from json"},
    ]


def test_401_raises_auth_error(monkeypatch):
    cfg = make_config()
    resp = FakeResponse(
        401,
        {"Content-Type": "application/json"},
        [],
        text='{"message":"unauthorized"}',
    )
    monkeypatch.setattr(ac.requests, "post", fake_post_factory(resp))
    try:
        list(stream_invoke(cfg, "token", "session", "prompt"))
    except AgentCoreAuthError:
        return
    raise AssertionError("expected AgentCoreAuthError")


def test_403_raises_auth_error(monkeypatch):
    cfg = make_config()
    resp = FakeResponse(403, {"Content-Type": "application/json"}, [])
    monkeypatch.setattr(ac.requests, "post", fake_post_factory(resp))
    try:
        list(stream_invoke(cfg, "token", "session", "prompt"))
    except AgentCoreAuthError:
        return
    raise AssertionError("expected AgentCoreAuthError")


def test_network_error(monkeypatch):
    cfg = make_config()

    def boom(url, headers, json, stream, timeout):
        raise ac.requests.exceptions.ConnectionError("boom")

    monkeypatch.setattr(ac.requests, "post", boom)
    try:
        list(stream_invoke(cfg, "token", "session", "prompt"))
    except AgentCoreNetworkError:
        return
    raise AssertionError("expected AgentCoreNetworkError")


def test_empty_response_error(monkeypatch):
    cfg = make_config()
    resp = FakeResponse(200, {"Content-Type": "application/json"}, [], text="{}")
    monkeypatch.setattr(ac.requests, "post", fake_post_factory(resp))
    try:
        list(stream_invoke(cfg, "token", "session", "prompt"))
    except AgentCoreEmptyResponseError:
        return
    raise AssertionError("expected AgentCoreEmptyResponseError")


def test_single_json_response(monkeypatch):
    cfg = make_config()
    resp = FakeResponse(
        200, {"Content-Type": "application/json"}, [], text='{"completion": "done"}'
    )
    monkeypatch.setattr(ac.requests, "post", fake_post_factory(resp))
    chunks = list(stream_invoke(cfg, "token", "session", "prompt"))
    assert chunks == [{"type": "output", "text": "done"}]


def test_sse_with_no_content_raises_empty(monkeypatch):
    cfg = make_config()
    resp = FakeResponse(
        200, {"Content-Type": "text/event-stream"}, [": only a comment", "data: "]
    )
    monkeypatch.setattr(ac.requests, "post", fake_post_factory(resp))
    try:
        list(stream_invoke(cfg, "token", "session", "prompt"))
    except AgentCoreEmptyResponseError:
        return
    raise AssertionError("expected AgentCoreEmptyResponseError")


def test_lifecycle_events_are_skipped(monkeypatch):
    """contentBlockStop, contentBlockStart, messageStart/Stop should be skipped."""
    cfg = make_config()
    lines = [
        'data: {"event": {"contentBlockStart": {}}}',
        'data: {"event": {"contentBlockStop": {}}}',
        'data: {"event": {"messageStart": {}}}',
        'data: {"event": {"messageStop": {}}}',
        'data: {"event": {"end_turn": {}}}',
        'data: Hello world',  # only this should come through
    ]
    resp = FakeResponse(
        200, {"Content-Type": "text/event-stream"}, lines
    )
    monkeypatch.setattr(ac.requests, "post", fake_post_factory(resp))
    chunks = list(stream_invoke(cfg, "token", "session", "prompt"))
    assert chunks == [{"type": "output", "text": "Hello world"}]


def test_metadata_event_skipped(monkeypatch):
    """AgentCore metadata events (token counts) should be skipped entirely."""
    cfg = make_config()
    lines = [
        'data: {"event": {"metadata": {"usage": {"inputTokens": 557, "outputTokens": 85}}}}',
        'data: Real content here.',
    ]
    resp = FakeResponse(
        200, {"Content-Type": "text/event-stream"}, lines
    )
    monkeypatch.setattr(ac.requests, "post", fake_post_factory(resp))
    chunks = list(stream_invoke(cfg, "token", "session", "prompt"))
    assert chunks == [{"type": "output", "text": "Real content here."}]


def test_tool_call_events_classified_as_tool(monkeypatch):
    """Tool names, tool args, and toolUse deltas should be classified as 'tool'."""
    cfg = make_config()
    lines = [
        "data: websearch",
        'data: {"event": {"contentBlockDelta": {"delta": {"toolUse": {"input": ""}}}}}',
        'data: {"keywords":"chicken noodle recipe","region":"us-en","max_results":5}',
        "data: tool_use531",
    ]
    resp = FakeResponse(
        200, {"Content-Type": "text/event-stream"}, lines
    )
    monkeypatch.setattr(ac.requests, "post", fake_post_factory(resp))
    chunks = list(stream_invoke(cfg, "token", "session", "prompt"))
    assert all(c["type"] == "tool" for c in chunks)
    assert len(chunks) == 4


def test_reasoning_events_classified_as_reasoning(monkeypatch):
    """Reasoning/thought events should be classified as 'reasoning'."""
    cfg = make_config()
    lines = [
        'data: {"type": "reasoning", "text": "The user wants chicken noodles."}',
        'data: {"event": "thought", "content": "I should search for a recipe."}',
    ]
    resp = FakeResponse(
        200, {"Content-Type": "text/event-stream"}, lines
    )
    monkeypatch.setattr(ac.requests, "post", fake_post_factory(resp))
    chunks = list(stream_invoke(cfg, "token", "session", "prompt"))
    assert all(c["type"] == "reasoning" for c in chunks)
    assert len(chunks) == 2


def test_reasoning_content_delta_classified_as_reasoning(monkeypatch):
    """AgentCore reasoningContent deltas (delta.reasoningContent.text) -> reasoning."""
    cfg = make_config()
    lines = [
        'data: {"event": {"contentBlockDelta": {"delta": {"reasoningContent": {"text": "The user wants"}}}}}',
        'data: {"event": {"contentBlockDelta": {"delta": {"reasoningContent": {"text": " apple pie."}}}}}',
    ]
    resp = FakeResponse(
        200, {"Content-Type": "text/event-stream"}, lines
    )
    monkeypatch.setattr(ac.requests, "post", fake_post_factory(resp))
    chunks = list(stream_invoke(cfg, "token", "session", "prompt"))
    assert all(c["type"] == "reasoning" for c in chunks)
    assert chunks[0]["text"] == "The user wants"
    assert chunks[1]["text"] == " apple pie."


def test_text_delta_classified_as_output(monkeypatch):
    """AgentCore text deltas (delta.text) -> output."""
    cfg = make_config()
    lines = [
        'data: {"event": {"contentBlockDelta": {"delta": {"text": "Here’s"}}}}',
        'data: {"event": {"contentBlockDelta": {"delta": {"text": " a recipe."}}}}',
    ]
    resp = FakeResponse(
        200, {"Content-Type": "text/event-stream"}, lines
    )
    monkeypatch.setattr(ac.requests, "post", fake_post_factory(resp))
    chunks = list(stream_invoke(cfg, "token", "session", "prompt"))
    assert all(c["type"] == "output" for c in chunks)
    assert chunks == [
        {"type": "output", "text": "Here’s"},
        {"type": "output", "text": " a recipe."},
    ]


def test_tool_use_input_delta_classified_as_tool(monkeypatch):
    """AgentCore toolUse input deltas -> tool."""
    cfg = make_config()
    lines = [
        'data: {"event": {"contentBlockDelta": {"delta": {"toolUse": {"input": "{\"keywords\":\"apple pie\"}"}}}}}',
    ]
    resp = FakeResponse(
        200, {"Content-Type": "text/event-stream"}, lines
    )
    monkeypatch.setattr(ac.requests, "post", fake_post_factory(resp))
    chunks = list(stream_invoke(cfg, "token", "session", "prompt"))
    assert all(c["type"] == "tool" for c in chunks)
    assert len(chunks) == 1


def test_plain_text_reasoning_detected(monkeypatch):
    """Plain text with reasoning phrases should be classified as 'reasoning'."""
    cfg = make_config()
    lines = [
        "data: The user wants chicken biryani. I should use websearch to find recipes.",
        "data: Let me call the websearch tool with appropriate keywords.",
    ]
    resp = FakeResponse(
        200, {"Content-Type": "text/event-stream"}, lines
    )
    monkeypatch.setattr(ac.requests, "post", fake_post_factory(resp))
    chunks = list(stream_invoke(cfg, "token", "session", "prompt"))
    assert all(c["type"] == "reasoning" for c in chunks)
    assert len(chunks) == 2


def test_plain_text_output_detected(monkeypatch):
    """Plain text with output phrases should be classified as 'output'."""
    cfg = make_config()
    lines = [
        "data: Here's a detailed recipe for Chicken Biryani at home.",
        "data: Ingredients: basmati rice, chicken, spices.",
    ]
    resp = FakeResponse(
        200, {"Content-Type": "text/event-stream"}, lines
    )
    monkeypatch.setattr(ac.requests, "post", fake_post_factory(resp))
    chunks = list(stream_invoke(cfg, "token", "session", "prompt"))
    assert all(c["type"] == "output" for c in chunks)
    assert len(chunks) == 2


def test_standalone_number_skipped(monkeypatch):
    """Standalone numeric noise (e.g. '562') should be skipped."""
    cfg = make_config()
    lines = [
        "data: 562",
        "data: 42",
        "data: Real content here.",
    ]
    resp = FakeResponse(
        200, {"Content-Type": "text/event-stream"}, lines
    )
    monkeypatch.setattr(ac.requests, "post", fake_post_factory(resp))
    chunks = list(stream_invoke(cfg, "token", "session", "prompt"))
    assert chunks == [{"type": "output", "text": "Real content here."}]
