"""Spans started while a stream is read nest under the agent span, and the caller's context is left alone."""

import time

import pytest
from opentelemetry import trace
from opentelemetry.instrumentation.agno.streaming import AgnoAsyncStream, AgnoStream


def _assert_nested(span_exporter):
    spans = {span.name: span for span in span_exporter.get_finished_spans()}
    agent_span = spans["agno.agent.test"]
    for name in ("first.tool", "second.tool"):
        assert spans[name].parent is not None
        assert spans[name].parent.span_id == agent_span.context.span_id


def test_sync_stream_child_spans_nest_under_agent_span(tracer_provider, span_exporter):
    tracer = tracer_provider.get_tracer(__name__)

    def _events():
        for name in ("first", "second"):
            with tracer.start_as_current_span(f"{name}.tool"):
                pass
            yield name

    with tracer.start_as_current_span("caller") as caller:
        stream = AgnoStream(tracer.start_span("agno.agent.test"), _events(), None, time.time())
        for _ in stream:
            assert trace.get_current_span() is caller
        assert trace.get_current_span() is caller

    _assert_nested(span_exporter)


@pytest.mark.asyncio
async def test_async_stream_child_spans_nest_under_agent_span(tracer_provider, span_exporter):
    tracer = tracer_provider.get_tracer(__name__)

    async def _events():
        for name in ("first", "second"):
            with tracer.start_as_current_span(f"{name}.tool"):
                pass
            yield name

    with tracer.start_as_current_span("caller") as caller:
        stream = AgnoAsyncStream(tracer.start_span("agno.agent.test"), _events(), None, time.time())
        async for _ in stream:
            assert trace.get_current_span() is caller
        assert trace.get_current_span() is caller

    _assert_nested(span_exporter)
