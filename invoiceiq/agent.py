"""The extraction agent: generate -> validate -> retry with feedback -> log.

    LLM --raw text--> parse JSON --> validate schema --> Invoice
     ^                    |                |
     |                    +---- issues ----+--> logged to JSONL
     +---- corrective prompt (up to max_attempts) ----+

Each attempt's output is parsed as JSON and validated against the
``Invoice`` schema. On failure, the exact issues are logged and sent back
to the model in a corrective prompt. Tool calls made during an attempt are
validated by the ``Toolbox``, and invalid tool calls are logged too.
"""

import logging
import time
import uuid
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from invoiceiq.failure_log import FailureLog
from invoiceiq.llm import Attachment, LLMClient
from invoiceiq.parsing import Issue, OutputValidationError, parse_model
from invoiceiq.prompts import ATTACHMENT_NOTE, build_retry_prompt, build_system_prompt
from invoiceiq.schemas import Invoice
from invoiceiq.tools import Toolbox, ToolCall

log = logging.getLogger(__name__)

DEFAULT_MAX_ATTEMPTS = 3

# A progress event is a plain dict, e.g. {"event": "validation_failed", "attempt": 1, ...}.
# Events: run_started, attempt_started, tool_call, model_replied, validating,
#         validation_failed, retrying, validated, run_failed.
EventCallback = Callable[[dict[str, Any]], None]


class AttemptFailure(BaseModel):
    attempt: int
    stage: str
    issues: list[Issue]


class ExtractionResult(BaseModel):
    """A validated invoice plus the trace of how it was obtained."""

    run_id: str
    invoice: Invoice
    attempts: int
    failures: list[AttemptFailure] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    provider: str = ""
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0


class ExtractionFailed(Exception):
    """Raised when no valid invoice was produced within ``max_attempts``."""

    def __init__(self, run_id: str, failures: list[AttemptFailure]):
        self.run_id = run_id
        self.failures = failures
        last = failures[-1] if failures else None
        detail = "; ".join(f"{i.location}: {i.message}" for i in last.issues) if last else "unknown"
        super().__init__(
            f"No valid invoice after {len(failures)} attempts (run {run_id}). Last problems: {detail}"
        )


def extract_invoice(
    client: LLMClient,
    text: str = "",
    *,
    attachment: Attachment | None = None,
    toolbox: Toolbox | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    failure_log: FailureLog | None = None,
    source: str = "text",
    on_event: EventCallback | None = None,
) -> ExtractionResult:
    """Extract a validated ``Invoice`` from text and/or an image/PDF attachment.

    ``on_event`` receives a progress event as each step happens (used to stream
    live status to the UI). A failing callback never breaks the extraction.
    """
    if not text.strip() and attachment is None:
        raise ValueError("Provide invoice text, an attachment, or both.")

    run_id = uuid.uuid4().hex[:12]
    failure_log = failure_log or FailureLog()
    source_text = text if text.strip() else ATTACHMENT_NOTE
    system = build_system_prompt(use_tools=toolbox is not None)

    message = source_text
    failures: list[AttemptFailure] = []
    tool_calls: list[ToolCall] = []
    totals = {"input_tokens": 0, "output_tokens": 0, "seconds": 0.0}
    provider = getattr(client, "provider", "")
    model = getattr(client, "model", "")
    started = time.perf_counter()

    def emit(event: str, **data: Any) -> None:
        if on_event is None:
            return
        try:
            on_event({"event": event, "elapsed": round(time.perf_counter() - started, 1), **data})
        except Exception:  # progress reporting must never break extraction
            log.exception("progress callback failed")

    def tool_event(attempt: int) -> Callable[[ToolCall], None]:
        return lambda call: emit("tool_call", attempt=attempt, **call.model_dump(mode="json"))

    emit("run_started", run_id=run_id, source=source, provider=provider, model=model,
         max_attempts=max_attempts, tools=toolbox is not None)

    for attempt in range(1, max_attempts + 1):
        emit("attempt_started", attempt=attempt, max_attempts=max_attempts)
        reply = client.complete(system, message, attachment=attachment, toolbox=toolbox,
                                on_tool_call=tool_event(attempt))
        emit("model_replied", attempt=attempt, seconds=reply.seconds,
             input_tokens=reply.input_tokens, output_tokens=reply.output_tokens)
        totals["input_tokens"] += reply.input_tokens
        totals["output_tokens"] += reply.output_tokens
        totals["seconds"] += reply.seconds
        tool_calls.extend(reply.tool_calls)

        # Invalid tool calls are recoverable inside the attempt, but still worth logging.
        for call in reply.tool_calls:
            if not call.ok:
                failure_log.validation_failure(run_id, attempt, call.stage or "tool_input",
                                               call.issues, raw_output={"tool": call.name, "input": call.input})

        emit("validating", attempt=attempt)
        try:
            invoice = parse_model(reply.text, Invoice)
        except OutputValidationError as err:
            log.warning("run %s attempt %d failed %s validation: %s", run_id, attempt, err.stage, err)
            failures.append(AttemptFailure(attempt=attempt, stage=err.stage, issues=err.issues))
            failure_log.validation_failure(run_id, attempt, err.stage, err.issues, raw_output=reply.text)
            emit("validation_failed", attempt=attempt, stage=err.stage,
                 issues=[issue.model_dump() for issue in err.issues])
            message = build_retry_prompt(source_text, reply.text, err.stage, err.issues)
            if attempt < max_attempts:
                emit("retrying", attempt=attempt + 1, max_attempts=max_attempts)
            continue

        log.info("run %s succeeded on attempt %d", run_id, attempt)
        emit("validated", attempt=attempt)
        if failures:  # only runs that needed a retry are interesting for the failure log
            failure_log.run_finished(run_id, True, attempt, source, provider, model)
        return ExtractionResult(
            run_id=run_id, invoice=invoice, attempts=attempt, failures=failures,
            tool_calls=tool_calls, provider=provider, model=model,
            input_tokens=totals["input_tokens"], output_tokens=totals["output_tokens"],
            seconds=round(totals["seconds"], 2),
        )

    failure_log.run_finished(run_id, False, max_attempts, source, provider, model)
    emit("run_failed", attempts=max_attempts)
    raise ExtractionFailed(run_id, failures)
