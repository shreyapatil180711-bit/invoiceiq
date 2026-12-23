import json

import pytest

from invoiceiq.agent import ExtractionFailed, extract_invoice
from invoiceiq.failure_log import FailureLog
from invoiceiq.llm import Attachment
from invoiceiq.prompts import ATTACHMENT_NOTE
from invoiceiq.testing import ScriptedClient, ScriptedTurn
from invoiceiq.tools import default_toolbox

RECEIPT = "THE DAILY GRIND ... TOTAL $23.49"


def test_first_try_success_needs_no_retry(invoice_json, log_path):
    client = ScriptedClient([invoice_json])
    result = extract_invoice(client, RECEIPT, failure_log=FailureLog(log_path))
    assert result.attempts == 1 and result.failures == []
    assert len(client.prompts) == 1
    assert FailureLog(log_path).read() == []  # clean runs don't clutter the failure log


def test_retries_after_parse_error(invoice_json, log_path):
    client = ScriptedClient(["Sure! Here's the JSON: {invalid", invoice_json])
    result = extract_invoice(client, RECEIPT, failure_log=FailureLog(log_path))
    assert result.attempts == 2
    assert result.failures[0].stage == "parse"
    assert "was not valid JSON" in client.prompts[1]


def test_retries_after_schema_error_with_feedback(invoice_data, invoice_json, log_path):
    bad = json.dumps({**invoice_data, "total": 32.49})
    client = ScriptedClient([bad, invoice_json])
    result = extract_invoice(client, RECEIPT, failure_log=FailureLog(log_path))

    assert result.attempts == 2
    retry_prompt = client.prompts[1]
    assert RECEIPT in retry_prompt                      # original input is resent
    assert bad in retry_prompt                          # the rejected answer is shown
    assert "but total is 32.49" in retry_prompt         # the exact problem is explained


def test_gives_up_after_max_attempts(invoice_data, log_path):
    bad = json.dumps({**invoice_data, "total": 32.49})
    client = ScriptedClient([bad])
    with pytest.raises(ExtractionFailed) as err:
        extract_invoice(client, RECEIPT, max_attempts=3, failure_log=FailureLog(log_path))
    assert len(client.prompts) == 3
    assert len(err.value.failures) == 3
    assert "but total is 32.49" in str(err.value)


def test_every_failure_is_logged_as_structured_jsonl(invoice_data, invoice_json, log_path):
    bad = json.dumps({**invoice_data, "total": 32.49})
    client = ScriptedClient(["not json", bad, invoice_json])
    result = extract_invoice(client, RECEIPT, failure_log=FailureLog(log_path), source="unit-test")

    events = FailureLog(log_path).read()
    assert [e["event"] for e in events] == ["validation_failure", "validation_failure", "run_succeeded"]
    assert [e.get("stage") for e in events[:2]] == ["parse", "schema"]
    assert all(e["run_id"] == result.run_id for e in events)
    assert events[1]["issues"][0]["location"] == "$"
    assert events[1]["raw_output"] == bad
    assert events[2]["attempts"] == 3 and events[2]["source"] == "unit-test"
    # every line is standalone JSON
    assert len(log_path.read_text(encoding="utf-8").strip().splitlines()) == 3


def test_failed_run_is_logged(log_path):
    with pytest.raises(ExtractionFailed):
        extract_invoice(ScriptedClient(["nope"]), RECEIPT, max_attempts=2, failure_log=FailureLog(log_path))
    events = FailureLog(log_path).read()
    assert events[-1]["event"] == "run_failed" and events[-1]["attempts"] == 2


def test_invalid_tool_calls_are_validated_and_logged(invoice_json, log_path):
    client = ScriptedClient([
        ScriptedTurn(invoice_json, tool_requests=[
            ("calculate_line_amount", {"quantity": -2, "unit_price": 4.75}),
            ("calculate_line_amount", {"quantity": 2, "unit_price": 4.75}),
        ])
    ])
    result = extract_invoice(client, RECEIPT, toolbox=default_toolbox(), failure_log=FailureLog(log_path))

    assert [c.ok for c in result.tool_calls] == [False, True]
    assert result.tool_calls[1].output == {"amount": "9.50"}
    event = FailureLog(log_path).read()[0]
    assert event["stage"] == "tool_input" and event["issues"][0]["location"] == "quantity"


def test_attachment_only_uses_attachment_prompt(invoice_json, log_path):
    client = ScriptedClient([invoice_json])
    attachment = Attachment(data=b"%PDF-1.4", media_type="application/pdf")
    result = extract_invoice(client, attachment=attachment, failure_log=FailureLog(log_path))
    assert result.attempts == 1 and client.prompts[0] == ATTACHMENT_NOTE


def test_requires_some_input():
    with pytest.raises(ValueError):
        extract_invoice(ScriptedClient(["{}"]), "   ")


def test_progress_events_are_emitted_in_order(invoice_data, invoice_json, log_path):
    bad = json.dumps({**invoice_data, "total": 32.49})
    client = ScriptedClient([
        ScriptedTurn(bad, tool_requests=[("calculate_line_amount", {"quantity": 2, "unit_price": 4.75})]),
        invoice_json,
    ])
    events = []
    extract_invoice(client, RECEIPT, toolbox=default_toolbox(), failure_log=FailureLog(log_path),
                    on_event=events.append)

    assert [e["event"] for e in events] == [
        "run_started",
        "attempt_started", "tool_call", "model_replied", "validating", "validation_failed", "retrying",
        "attempt_started", "model_replied", "validating", "validated",
    ]
    failed = next(e for e in events if e["event"] == "validation_failed")
    assert failed["stage"] == "schema" and "but total is 32.49" in failed["issues"][0]["message"]
    assert next(e for e in events if e["event"] == "tool_call")["output"] == {"amount": "9.50"}
    assert events[-1]["elapsed"] >= 0


def test_failed_run_emits_run_failed_and_no_retry_after_last_attempt(log_path):
    events = []
    with pytest.raises(ExtractionFailed):
        extract_invoice(ScriptedClient(["nope"]), RECEIPT, max_attempts=2,
                        failure_log=FailureLog(log_path), on_event=events.append)
    kinds = [e["event"] for e in events]
    assert kinds.count("retrying") == 1 and kinds[-1] == "run_failed"


def test_a_broken_progress_callback_does_not_break_extraction(invoice_json, log_path):
    def boom(event):
        raise RuntimeError("UI crashed")

    result = extract_invoice(ScriptedClient([invoice_json]), RECEIPT,
                             failure_log=FailureLog(log_path), on_event=boom)
    assert result.attempts == 1
