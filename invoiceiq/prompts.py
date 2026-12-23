"""Prompt construction.

The JSON Schema in the system prompt is generated from the Pydantic model,
so the format the LLM is asked for always matches what we validate.
"""

import json

from invoiceiq.parsing import Issue
from invoiceiq.schemas import Invoice

ATTACHMENT_NOTE = "The invoice is in the attached file. Read it carefully."


def build_system_prompt(use_tools: bool = False) -> str:
    schema = json.dumps(Invoice.model_json_schema(), indent=2)
    tool_rules = (
        "\n- Use the calculate_line_amount tool for every line item's amount and the "
        "sum_amounts tool for the subtotal and total. Never do arithmetic yourself."
        if use_tools else ""
    )
    return f"""You are an invoice data extraction engine.

Read the invoice or receipt the user sends and return its data as JSON.

Rules:
- Return ONLY the JSON object. No explanation, no markdown, no code fences.
- The JSON must match this JSON Schema exactly:

{schema}

- Dates must be in YYYY-MM-DD format.
- Currency must be a 3-letter code from the schema's allowed list.
- Money values are plain numbers with no currency symbols (e.g. 12.50, not "$12.50").
- Each line item's amount must equal quantity x unit_price.
- Copy numbers exactly as printed. Do not invent values that are not on the invoice.{tool_rules}
"""


def build_retry_prompt(source_text: str, previous_output: str, stage: str, issues: list[Issue]) -> str:
    """Corrective prompt: the original input, the rejected output, and exactly why it was rejected."""
    kind = "was not valid JSON" if stage == "parse" else "failed schema validation"
    problems = "\n".join(f"- {i.location}: {i.message}" for i in issues)
    return f"""Here is the invoice again:

{source_text}

Your previous answer {kind}:
{previous_output}

Problems found:
{problems}

Fix every problem listed and return the corrected JSON object only."""
