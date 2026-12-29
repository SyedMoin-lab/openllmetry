"""Cache and reasoning token counts, with the provider replaced by a stub HTTP transport."""

import json

import httpx
import litellm
import pytest
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from openai import AsyncOpenAI, OpenAI
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv_ai import SpanAttributes

MESSAGES = [{"role": "user", "content": "Hi"}]

OPENAI_RESPONSE = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-5-mini",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hello"}}],
    "usage": {
        "prompt_tokens": 2000,
        "completion_tokens": 300,
        "total_tokens": 2300,
        "prompt_tokens_details": {"cached_tokens": 1024},
        "completion_tokens_details": {"reasoning_tokens": 256},
    },
}

ANTHROPIC_RESPONSE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-4-5",
    "content": [{"type": "text", "text": "Hello"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {
        "input_tokens": 10,
        "output_tokens": 5,
        "cache_creation_input_tokens": 1500,
        "cache_read_input_tokens": 200,
    },
}

ANTHROPIC_STREAM = [
    {"type": "message_start", "message": {**ANTHROPIC_RESPONSE, "content": [], "stop_reason": None}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}},
    {"type": "content_block_stop", "index": 0},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": 5},
    },
    {"type": "message_stop"},
]


def _openai(request):
    return httpx.Response(200, json=OPENAI_RESPONSE)


def _anthropic(request):
    if not json.loads(request.content).get("stream"):
        return httpx.Response(200, json=ANTHROPIC_RESPONSE)
    body = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in ANTHROPIC_STREAM)
    return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


def _assert_openai_usage(span_exporter):
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[SpanAttributes.GEN_AI_USAGE_REASONING_TOKENS] == 256
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 1024


def _assert_anthropic_usage(span_exporter):
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS] == 1500
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 200


def test_reasoning_tokens(instrument_legacy, span_exporter):
    client = OpenAI(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(_openai)))
    litellm.completion(model="gpt-5-mini", messages=MESSAGES, client=client)

    _assert_openai_usage(span_exporter)


@pytest.mark.asyncio
async def test_reasoning_tokens_async(instrument_legacy, span_exporter):
    client = AsyncOpenAI(api_key="test", http_client=httpx.AsyncClient(transport=httpx.MockTransport(_openai)))
    await litellm.acompletion(model="gpt-5-mini", messages=MESSAGES, client=client)

    _assert_openai_usage(span_exporter)


@pytest.mark.parametrize("stream", [False, True])
def test_cache_creation_tokens(instrument_legacy, span_exporter, stream):
    client = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_anthropic)))
    response = litellm.completion(
        model="anthropic/claude-sonnet-4-5",
        messages=MESSAGES,
        client=client,
        api_key="test",
        stream=stream,
        stream_options={"include_usage": True} if stream else None,
    )
    if stream:
        list(response)

    _assert_anthropic_usage(span_exporter)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_cache_creation_tokens_async(instrument_legacy, span_exporter, stream):
    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(_anthropic))
    response = await litellm.acompletion(
        model="anthropic/claude-sonnet-4-5",
        messages=MESSAGES,
        client=client,
        api_key="test",
        stream=stream,
        stream_options={"include_usage": True} if stream else None,
    )
    if stream:
        async for _ in response:
            pass

    _assert_anthropic_usage(span_exporter)
