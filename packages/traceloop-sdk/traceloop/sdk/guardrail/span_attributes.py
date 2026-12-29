import json
from typing import Any

from opentelemetry import context as context_api
from opentelemetry.trace import Span

from traceloop.sdk.config import is_content_tracing_enabled

GEN_AI_GUARDRAIL_NAME = "gen_ai.guardrail.name"
GEN_AI_GUARDRAIL_STATUS = "gen_ai.guardrail.status"
GEN_AI_GUARDRAIL_DURATION = "gen_ai.guardrail.duration"
GEN_AI_GUARDRAIL_GUARD_COUNT = "gen_ai.guardrail.guard_count"
GEN_AI_GUARDRAIL_FAILED_GUARD_COUNT = "gen_ai.guardrail.failed_guard_count"
GEN_AI_GUARDRAIL_INPUT = "gen_ai.guardrail.input"
GEN_AI_GUARDRAIL_OUTPUT = "gen_ai.guardrail.output"
GEN_AI_GUARDRAIL_ERROR_TYPE = "gen_ai.guardrail.error.type"
GEN_AI_GUARDRAIL_ERROR_MESSAGE = "gen_ai.guardrail.error.message"


def set_content_attribute(span: Span, name: str, value: Any) -> None:
    """Set the input or output of a guard on its span, unless content tracing is off."""
    if not (is_content_tracing_enabled() or context_api.get_value("override_enable_content_tracing")):
        return
    try:
        span.set_attribute(name, json.dumps(value))
    except (TypeError, ValueError):
        span.set_attribute(name, str(value))
