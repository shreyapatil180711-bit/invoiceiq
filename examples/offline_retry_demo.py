"""Offline demo of the validation + retry pipeline (no API key needed).

A scripted model makes three realistic mistakes before succeeding:

  attempt 1  malformed JSON (truncated output)          -> parse error,  retried
  attempt 2  valid JSON, but the total doesn't add up   -> schema error, retried
             + an invalid tool call (negative quantity) -> tool input rejected
  attempt 3  correct invoice                            -> validated

Every failure is written to a JSONL log, printed at the end.

    python examples/offline_retry_demo.py
"""

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from invoiceiq.agent import extract_invoice  # noqa: E402
from invoiceiq.failure_log import FailureLog  # noqa: E402
from invoiceiq.testing import ScriptedClient, ScriptedTurn  # noqa: E402
from invoiceiq.tools import default_toolbox  # noqa: E402

receipt = (ROOT / "sample_invoices" / "cafe_receipt.txt").read_text(encoding="utf-8")

GOOD = {
    "invoice_number": "DG-20481", "invoice_date": "2026-12-05",
    "vendor": {"name": "THE DAILY GRIND COFFEE CO."}, "currency": "USD",
    "line_items": [
        {"description": "Cappuccino (12oz)", "quantity": 2, "unit_price": 4.75, "amount": 9.50},
        {"description": "Blueberry Muffin", "quantity": 1, "unit_price": 3.25, "amount": 3.25},
        {"description": "Avocado Toast", "quantity": 1, "unit_price": 8.95, "amount": 8.95},
    ],
    "subtotal": 21.70, "tax": 1.79, "total": 23.49,
}
WRONG_TOTAL = {**GOOD, "total": 32.49}

model = ScriptedClient([
    '```json\n{"invoice_number": "DG-20481", "invoice_date": "2026-12-05", "vendor": {"na',
    ScriptedTurn(json.dumps(WRONG_TOTAL), tool_requests=[
        ("calculate_line_amount", {"quantity": -2, "unit_price": 4.75}),
        ("calculate_line_amount", {"quantity": 2, "unit_price": 4.75}),
    ]),
    json.dumps(GOOD),
])

log_path = Path(tempfile.mkdtemp()) / "validation_failures.jsonl"
result = extract_invoice(model, receipt, toolbox=default_toolbox(), failure_log=FailureLog(log_path))


def rule(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


rule(f"RESULT: validated on attempt {result.attempts} of 3")
print(f"{result.invoice.vendor.name} | {result.invoice.invoice_date} | "
      f"total {result.invoice.total} {result.invoice.currency.value}")

rule("FAILED ATTEMPTS (fed back to the model as corrective prompts)")
for failure in result.failures:
    for issue in failure.issues:
        print(f"attempt {failure.attempt} [{failure.stage}] {issue.location}: {issue.message}")

rule("TOOL CALLS (arguments and results validated with Pydantic)")
for call in result.tool_calls:
    status = f"-> {call.output}" if call.ok else f"REJECTED ({call.stage}): {call.issues[0].message}"
    print(f"{call.name}({call.input}) {status}")

rule("CORRECTIVE PROMPT SENT FOR ATTEMPT 3 (excerpt)")
print(model.prompts[2].split("Problems found:")[1].strip())

rule(f"FAILURE LOG: {log_path}")
for event in FailureLog(log_path).read():
    summary = {k: event[k] for k in ("event", "attempt", "stage") if k in event}
    if "issues" in event:
        summary["issues"] = [i["location"] for i in event["issues"]]
    print(json.dumps(summary))
