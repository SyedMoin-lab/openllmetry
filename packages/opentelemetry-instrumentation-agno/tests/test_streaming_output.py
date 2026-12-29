"""The span of a streamed run gets its output, run id and token usage from the events of that run."""

import time
from types import SimpleNamespace

import pytest
from agno.metrics import RunMetrics
from agno.run.agent import RunCompletedEvent, RunContentEvent, RunOutput
from opentelemetry.instrumentation.agno.streaming import AgnoAsyncStream, AgnoStream
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv_ai import SpanAttributes

AGENT = SimpleNamespace(id="agent", name="Agent")
MAIN = {"agent_id": "agent", "run_id": "main-run"}
SUB = {"agent_id": "sub-agent", "run_id": "sub-run"}


def _metrics(input_tokens, output_tokens):
    return RunMetrics(
        input_tokens=input_tokens, output_tokens=output_tokens, total_tokens=input_tokens + output_tokens
    )


@pytest.fixture(params=["sync", "async"])
def read_stream(request, tracer_provider, span_exporter):
    """Reads the events through the stream wrapper and returns the attributes of the finished span."""

    async def _read(events):
        span = tracer_provider.get_tracer(__name__).start_span("agno.agent.test")
        if request.param == "sync":
            assert list(AgnoStream(span, iter(events), AGENT, time.time())) == events
        else:

            async def _aevents():
                for event in events:
                    yield event

            assert [e async for e in AgnoAsyncStream(span, _aevents(), AGENT, time.time())] == events
        (finished,) = span_exporter.get_finished_spans()
        return finished.attributes

    return _read


@pytest.mark.asyncio
async def test_output_is_joined_from_deltas(read_stream):
    attributes = await read_stream(
        [
            RunContentEvent(content="Hello", **MAIN),
            RunContentEvent(content=None, reasoning_content="hm", **MAIN),
            RunContentEvent(content=" there", **MAIN),
        ]
    )

    assert attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT] == "Hello there"
    assert attributes["agno.run.id"] == "main-run"
    assert GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS not in attributes


@pytest.mark.asyncio
@pytest.mark.parametrize("final_type", [RunCompletedEvent, RunOutput])
async def test_tokens_come_from_the_final_event(read_stream, final_type):
    attributes = await read_stream(
        [
            RunContentEvent(content="Hello", **MAIN),
            final_type(content="Hello", metrics=_metrics(12, 3), **MAIN),
        ]
    )

    assert attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT] == "Hello"
    assert attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 12
    assert attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 3
    assert attributes[SpanAttributes.LLM_USAGE_TOTAL_TOKENS] == 15


@pytest.mark.asyncio
async def test_events_of_a_sub_agent_are_ignored(read_stream):
    attributes = await read_stream(
        [
            RunContentEvent(content="from the sub-agent", **SUB),
            RunCompletedEvent(content="from the sub-agent", metrics=_metrics(100, 50), **SUB),
            RunContentEvent(content="Main answer", **MAIN),
        ]
    )

    assert attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT] == "Main answer"
    assert attributes["agno.run.id"] == "main-run"
    assert GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS not in attributes


@pytest.mark.asyncio
async def test_output_is_left_out_without_content_tracing(read_stream, monkeypatch):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")

    attributes = await read_stream([RunCompletedEvent(content="secret", metrics=_metrics(12, 3), **MAIN)])

    assert SpanAttributes.TRACELOOP_ENTITY_OUTPUT not in attributes
    assert attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 12
