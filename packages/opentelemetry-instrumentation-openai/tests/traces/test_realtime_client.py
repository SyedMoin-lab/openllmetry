"""Realtime tests that start from the OpenAI client, so the wrappers must keep the interface of the SDK.

Only the WebSocket is replaced: connecting returns a fake connection that uses the SDK's own resources.
"""

import json
from types import SimpleNamespace

import pytest
from openai.resources.beta.realtime import realtime as sdk
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.trace import StatusCode

MODEL = "gpt-4o-realtime-preview"


def _conversation_events():
    return [
        SimpleNamespace(type="response.created", response=SimpleNamespace(id="resp_1")),
        SimpleNamespace(type="response.text.delta", delta="Hello"),
        SimpleNamespace(type="response.text.delta", delta=" there!"),
        SimpleNamespace(
            type="response.done",
            response=SimpleNamespace(id="resp_1", usage=SimpleNamespace(input_tokens=5, output_tokens=10)),
        ),
    ]


class FakeConnection:
    def __init__(self, events=()):
        self._events = iter(events)
        self.sent = []
        self.closed_with = None
        self.session = sdk.RealtimeSessionResource(self)
        self.conversation = sdk.RealtimeConversationResource(self)
        self.response = sdk.RealtimeResponseResource(self)

    def __iter__(self):
        return self._events

    def recv(self):
        return next(self._events)

    def send(self, event):
        self.sent.append(event)

    def close(self, *, code=1000, reason=""):
        self.closed_with = (code, reason)


class FakeAsyncConnection:
    def __init__(self):
        self.sent = []
        self.closed_with = None
        self.response = sdk.AsyncRealtimeResponseResource(self)

    async def send(self, event):
        self.sent.append(event)

    async def close(self, *, code=1000, reason=""):
        self.closed_with = (code, reason)


@pytest.fixture
def connection(monkeypatch):
    fake = FakeConnection(_conversation_events())
    monkeypatch.setattr(sdk.RealtimeConnectionManager, "__enter__", lambda self: fake)
    monkeypatch.setattr(sdk.RealtimeConnectionManager, "__exit__", lambda self, *exc: fake.close())
    return fake


@pytest.fixture
def async_connection(monkeypatch):
    fake = FakeAsyncConnection()

    async def _enter(self):
        return fake

    monkeypatch.setattr(sdk.AsyncRealtimeConnectionManager, "__aenter__", _enter)
    return fake


def _spans(span_exporter):
    return {span.name: span for span in span_exporter.get_finished_spans()}


def test_sync_client_conversation(instrument_legacy, span_exporter, openai_client, connection):
    with openai_client.beta.realtime.connect(model=MODEL) as conn:
        conn.session.update(session={"temperature": 0.7})
        conn.conversation.item.create(
            item={"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hi"}]}
        )
        conn.response.create()
        received = [event.type for event in conn]

    assert received[-1] == "response.done"
    assert [event["type"] for event in connection.sent] == [
        "session.update",
        "conversation.item.create",
        "response.create",
    ]
    assert connection.closed_with is not None

    spans = _spans(span_exporter)
    session_span = spans["openai.session"]
    assert session_span.status.status_code == StatusCode.OK
    assert session_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == MODEL
    assert session_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.7

    response_span = spans["openai.realtime"]
    assert response_span.parent.span_id == session_span.context.span_id
    assert response_span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 5
    assert response_span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 10
    input_messages = json.loads(response_span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES])
    assert input_messages[0]["parts"] == [{"type": "text", "content": "Hi"}]
    output_messages = json.loads(response_span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES])
    assert output_messages[0]["parts"] == [{"type": "text", "content": "Hello there!"}]


def test_sync_client_enter_and_close(instrument_legacy, span_exporter, openai_client, connection):
    conn = openai_client.beta.realtime.connect(model=MODEL).enter()
    conn.send({"type": "response.create"})
    while conn.recv().type != "response.done":
        pass
    assert "openai.session" not in _spans(span_exporter)
    conn.close(code=1001, reason="going away")

    assert connection.closed_with == (1001, "going away")
    spans = _spans(span_exporter)
    assert spans["openai.session"].status.status_code == StatusCode.OK
    assert spans["openai.realtime"].parent.span_id == spans["openai.session"].context.span_id


def test_sync_client_cancel_response(instrument_legacy, span_exporter, openai_client, connection):
    with openai_client.beta.realtime.connect(model=MODEL) as conn:
        conn.response.create()
        conn.response.cancel(response_id="resp_1")

    assert connection.sent[-1] == {"type": "response.cancel", "response_id": "resp_1"}
    assert _spans(span_exporter)["openai.realtime"].attributes["response.cancelled"] is True


def test_sync_client_error_is_recorded_and_raised(instrument_legacy, span_exporter, openai_client, connection):
    with pytest.raises(ConnectionError):
        with openai_client.beta.realtime.connect(model=MODEL):
            raise ConnectionError("lost")

    assert connection.closed_with is not None
    assert _spans(span_exporter)["openai.session"].status.status_code == StatusCode.ERROR


def test_sync_client_failed_connect_ends_session_span(instrument_legacy, span_exporter, openai_client, monkeypatch):
    def _fail(self):
        raise ConnectionError("handshake failed")

    monkeypatch.setattr(sdk.RealtimeConnectionManager, "__enter__", _fail)

    with pytest.raises(ConnectionError, match="handshake failed"):
        openai_client.beta.realtime.connect(model=MODEL).enter()

    assert _spans(span_exporter)["openai.session"].status.status_code == StatusCode.ERROR


@pytest.mark.asyncio
async def test_async_client_enter_and_close(instrument_legacy, span_exporter, async_openai_client, async_connection):
    conn = await async_openai_client.beta.realtime.connect(model=MODEL).enter()
    await conn.response.create()
    await conn.response.cancel(response_id="resp_1")
    await conn.close(code=1001, reason="going away")

    assert async_connection.sent[-1] == {"type": "response.cancel", "response_id": "resp_1"}
    assert async_connection.closed_with == (1001, "going away")
    spans = _spans(span_exporter)
    assert spans["openai.session"].status.status_code == StatusCode.OK
    assert spans["openai.realtime"].attributes["response.cancelled"] is True
