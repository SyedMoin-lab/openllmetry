"""Guard spans only hold the guard input and the evaluator result when content tracing is on."""

import json
from types import SimpleNamespace

import pytest
from opentelemetry.context import attach, detach, set_value
from traceloop.sdk import Traceloop
from traceloop.sdk.evaluator.evaluator import Evaluator
from traceloop.sdk.guardrail import Guardrails, OnFailure, custom_evaluator_guard, toxicity_guard
from traceloop.sdk.guardrail.span_attributes import (
    GEN_AI_GUARDRAIL_INPUT,
    GEN_AI_GUARDRAIL_OUTPUT,
    GEN_AI_GUARDRAIL_STATUS,
)

GUARD_INPUT = {"text": "my card number is 1234"}
RESULT = {"is_safe": True, "reason": "mentions a card number"}


@pytest.fixture(params=["traceloop", "custom"])
def evaluator_guard(request, monkeypatch):
    """A guard of each kind that calls an evaluator, with the HTTP call replaced."""

    async def _execute_traceloop(self, **kwargs):
        return SimpleNamespace(result=RESULT)

    async def _execute_custom(self, **kwargs):
        return SimpleNamespace(result=SimpleNamespace(evaluator_result=RESULT))

    monkeypatch.setattr(Traceloop, "get", lambda: SimpleNamespace(_async_http=None))
    monkeypatch.setattr(Guardrails, "execute_evaluator", _execute_traceloop)
    monkeypatch.setattr(Evaluator, "execute", _execute_custom)
    if request.param == "traceloop":
        return toxicity_guard()
    return custom_evaluator_guard("my-evaluator", condition_field="is_safe")


async def _guard_span_attributes(guard, exporter):
    assert await Guardrails(guard, on_failure=OnFailure.noop()).validate([GUARD_INPUT]) is True
    (guard_span,) = [span for span in exporter.get_finished_spans() if span.name.endswith(".guard")]
    assert guard_span.attributes[GEN_AI_GUARDRAIL_STATUS] == "PASSED"
    return guard_span.attributes


@pytest.mark.asyncio
async def test_input_and_output_are_recorded_by_default(exporter, evaluator_guard, monkeypatch):
    monkeypatch.delenv("TRACELOOP_TRACE_CONTENT", raising=False)

    attributes = await _guard_span_attributes(evaluator_guard, exporter)

    assert json.loads(attributes[GEN_AI_GUARDRAIL_INPUT]) == GUARD_INPUT
    assert json.loads(attributes[GEN_AI_GUARDRAIL_OUTPUT]) == RESULT


@pytest.mark.asyncio
async def test_input_and_output_are_left_out_without_content_tracing(exporter, evaluator_guard, monkeypatch):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")

    attributes = await _guard_span_attributes(evaluator_guard, exporter)

    assert GEN_AI_GUARDRAIL_INPUT not in attributes
    assert GEN_AI_GUARDRAIL_OUTPUT not in attributes


@pytest.mark.asyncio
async def test_content_override_in_context_is_respected(exporter, evaluator_guard, monkeypatch):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    token = attach(set_value("override_enable_content_tracing", True))
    try:
        attributes = await _guard_span_attributes(evaluator_guard, exporter)
    finally:
        detach(token)

    assert json.loads(attributes[GEN_AI_GUARDRAIL_INPUT]) == GUARD_INPUT
    assert json.loads(attributes[GEN_AI_GUARDRAIL_OUTPUT]) == RESULT
