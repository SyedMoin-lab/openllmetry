import logging
import time

from opentelemetry.instrumentation.agno.utils import should_send_prompts
from opentelemetry.metrics import Histogram
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv_ai import SpanAttributes, TraceloopSpanKindValues
from opentelemetry.trace.status import Status, StatusCode
from wrapt import ObjectProxy

logger = logging.getLogger(__name__)


def _set_run_attributes(span, instance, events):
    """Set the run id, output and token usage of a streamed run from the events that were read.

    agno streams the answer as RunContent deltas. The complete answer and the metrics only come with
    the RunCompleted event (stream_events=True) or the RunOutput object (yield_run_output=True).
    """
    # An agent used as a tool streams its own events through the same stream
    agent_id = getattr(instance, "id", None)
    events = [event for event in events if getattr(event, "agent_id", None) == agent_id]

    run_id = next((event.run_id for event in events if getattr(event, "run_id", None)), None)
    if run_id is not None:
        span.set_attribute("agno.run.id", run_id)

    final = next((event for event in reversed(events) if hasattr(event, "metrics")), None)

    if should_send_prompts():
        output = getattr(final, "content", None)
        if output is None:
            contents = [
                event.content
                for event in events
                if getattr(event, "event", None) == "RunContent" and event.content is not None
            ]
            if contents and all(isinstance(content, str) for content in contents):
                output = "".join(contents)
            elif contents:
                # Structured output comes as a whole object, not as deltas
                output = contents[-1]
        if output is not None:
            span.set_attribute(SpanAttributes.TRACELOOP_ENTITY_OUTPUT, str(output))

    metrics = getattr(final, "metrics", None)
    for attribute, name in (
        (GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS, "input_tokens"),
        (GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS, "output_tokens"),
        (SpanAttributes.LLM_USAGE_TOTAL_TOKENS, "total_tokens"),
    ):
        value = getattr(metrics, name, None)
        if value is not None:
            span.set_attribute(attribute, value)


class AgnoAsyncStream(ObjectProxy):
    """Wrapper for Agno async streaming responses that handles instrumentation"""

    def __init__(
        self,
        span,
        response,
        instance,
        start_time,
        duration_histogram: Histogram = None,
        token_histogram: Histogram = None,
    ):
        super().__init__(response)

        self._self_span = span
        self._self_instance = instance
        self._self_start_time = start_time
        self._self_duration_histogram = duration_histogram
        self._self_token_histogram = token_histogram
        self._self_events = []
        self._self_instrumentation_completed = False

    async def __aiter__(self):
        # An async generator, so an `async for` that breaks or whose task is
        # cancelled still runs the finally block and ends the span.
        try:
            while True:
                try:
                    event = await self.__anext__()
                except StopAsyncIteration:
                    return
                yield event
        finally:
            self._complete_instrumentation(finished=False)

    async def aclose(self):
        """Close the wrapped stream and end the span if it is still open."""
        try:
            if aclose := getattr(self.__wrapped__, "aclose", None):
                await aclose()
        except Exception as e:
            self._fail(e)
            raise
        finally:
            self._complete_instrumentation(finished=False)

    async def __anext__(self):
        try:
            event = await self.__wrapped__.__anext__()
        except StopAsyncIteration:
            if not self._self_instrumentation_completed:
                self._complete_instrumentation()
            raise
        except Exception as e:
            self._fail(e)
            raise

        self._self_events.append(event)
        return event

    def _fail(self, e):
        """End the span with the error if it is still open."""
        if not self._self_instrumentation_completed:
            if self._self_span and self._self_span.is_recording():
                self._self_span.set_status(Status(StatusCode.ERROR, str(e)))
                self._self_span.record_exception(e)
                self._self_span.end()
            self._self_instrumentation_completed = True

    def _complete_instrumentation(self, finished=True):
        """Complete the instrumentation; the status is OK only for a stream read to the end."""
        if self._self_instrumentation_completed:
            return

        try:
            duration = time.time() - self._self_start_time

            _set_run_attributes(self._self_span, self._self_instance, self._self_events)

            if finished:
                self._self_span.set_status(Status(StatusCode.OK))

            if self._self_duration_histogram:
                self._self_duration_histogram.record(
                    duration,
                    attributes={
                        GenAIAttributes.GEN_AI_SYSTEM: "agno",
                        SpanAttributes.TRACELOOP_SPAN_KIND: TraceloopSpanKindValues.AGENT.value,
                    },
                )

        except Exception as e:
            logger.warning("Failed to complete instrumentation: %s", str(e))
        finally:
            if self._self_span.is_recording():
                self._self_span.end()
            self._self_instrumentation_completed = True


class AgnoStream(ObjectProxy):
    """Wrapper for Agno sync streaming responses that handles instrumentation"""

    def __init__(
        self,
        span,
        response,
        instance,
        start_time,
        duration_histogram: Histogram = None,
        token_histogram: Histogram = None,
    ):
        super().__init__(response)

        self._self_span = span
        self._self_instance = instance
        self._self_start_time = start_time
        self._self_duration_histogram = duration_histogram
        self._self_token_histogram = token_histogram
        self._self_events = []
        self._self_instrumentation_completed = False

    def __iter__(self):
        # A generator, so a caller that breaks out of the loop closes it and the
        # finally block ends the span, status Unset, with what was read so far.
        try:
            while True:
                try:
                    event = self.__next__()
                except StopIteration:
                    return
                yield event
        finally:
            self._complete_instrumentation(finished=False)

    def close(self):
        """Close the wrapped stream and end the span if it is still open."""
        try:
            if close := getattr(self.__wrapped__, "close", None):
                close()
        except Exception as e:
            self._fail(e)
            raise
        finally:
            self._complete_instrumentation(finished=False)

    def __next__(self):
        try:
            event = self.__wrapped__.__next__()
        except StopIteration:
            if not self._self_instrumentation_completed:
                self._complete_instrumentation()
            raise
        except Exception as e:
            self._fail(e)
            raise

        self._self_events.append(event)
        return event

    def _fail(self, e):
        """End the span with the error if it is still open."""
        if not self._self_instrumentation_completed:
            if self._self_span and self._self_span.is_recording():
                self._self_span.set_status(Status(StatusCode.ERROR, str(e)))
                self._self_span.record_exception(e)
                self._self_span.end()
            self._self_instrumentation_completed = True

    def _complete_instrumentation(self, finished=True):
        """Complete the instrumentation; the status is OK only for a stream read to the end."""
        if self._self_instrumentation_completed:
            return

        try:
            duration = time.time() - self._self_start_time

            _set_run_attributes(self._self_span, self._self_instance, self._self_events)

            if finished:
                self._self_span.set_status(Status(StatusCode.OK))

            if self._self_duration_histogram:
                self._self_duration_histogram.record(
                    duration,
                    attributes={
                        GenAIAttributes.GEN_AI_SYSTEM: "agno",
                        SpanAttributes.TRACELOOP_SPAN_KIND: TraceloopSpanKindValues.AGENT.value,
                    },
                )

        except Exception as e:
            logger.warning("Failed to complete instrumentation: %s", str(e))
        finally:
            if self._self_span.is_recording():
                self._self_span.end()
            self._self_instrumentation_completed = True
