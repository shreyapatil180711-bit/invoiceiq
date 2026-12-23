# InvoiceIQ: a Structured Output Agent

[![CI](https://github.com/shreyapatil180711-bit/invoiceiq/actions/workflows/ci.yml/badge.svg)](https://github.com/shreyapatil180711-bit/invoiceiq/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

InvoiceIQ turns invoices and receipts (text, photos or PDFs) into **schema-validated JSON** using an LLM, and treats
the model's output as untrusted input: it is parsed, validated, retried with targeted feedback, and every failure is
logged.

It demonstrates four production patterns for LLM agents:

| Pattern | How it is implemented | Where |
|---|---|---|
| **Enforce Pydantic JSON schemas** | The prompt's JSON Schema is generated from the Pydantic model, and the reply is validated against that same model: types, enums, ranges, and cross-field business rules (line math, subtotal, total, plausible tax, no future dates). | [`schemas.py`](invoiceiq/schemas.py), [`prompts.py`](invoiceiq/prompts.py) |
| **Validate tool responses** | Every tool declares Pydantic input *and* output models. Arguments are validated before the tool runs; the tool's return value is validated before the model sees it. Bad calls come back as actionable errors, and a crashing tool can't crash the agent. | [`tools.py`](invoiceiq/tools.py) |
| **Retry on parse errors** | Malformed JSON and schema violations are distinguished. The retry prompt contains the original input, the rejected output and the exact list of problems, and the loop is bounded (default 3 attempts). | [`agent.py`](invoiceiq/agent.py), [`parsing.py`](invoiceiq/parsing.py) |
| **Log validation failures** | Every failed validation (parse, schema, tool input, tool output) is appended to a JSONL file with run ID, attempt, stage, structured issues and the raw output, **including failures a later retry recovered from**. | [`failure_log.py`](invoiceiq/failure_log.py) |

## How it works

```mermaid
flowchart LR
    A[Invoice<br/>text / photo / PDF] --> B[LLM]
    B -- raw text --> C{Parse JSON}
    C -- invalid --> F[Log failure]
    C -- ok --> D{Validate against<br/>Pydantic schema +<br/>business rules}
    D -- invalid --> F
    F --> G[Corrective prompt:<br/>input + rejected output + exact issues]
    G --> B
    D -- valid --> E[Invoice object]
    B <-. tool calls .-> T[Validated tools<br/>input and output models]
```

## See it work (no API key needed)

```bash
python examples/offline_retry_demo.py
```

A scripted model fails three different ways before succeeding, and the demo prints what happens at each stage:

```
attempt 1 [parse]  $: Response is not valid JSON (Expecting value at line 1, column 1).
attempt 2 [schema] $: subtotal 21.7 + tax 1.79 = 23.49, but total is 32.49.

calculate_line_amount({'quantity': -2, 'unit_price': 4.75}) REJECTED (tool_input): Input should be greater than 0
calculate_line_amount({'quantity': 2, 'unit_price': 4.75}) -> {'amount': '9.50'}

{"event": "validation_failure", "attempt": 1, "stage": "parse", ...}
{"event": "validation_failure", "attempt": 2, "stage": "schema", ...}
{"event": "run_succeeded", ...}
```

## Quick start

```bash
git clone https://github.com/shreyapatil180711-bit/invoiceiq.git && cd invoiceiq
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest                              # 60 tests, no API key required
```

To process real invoices, add an API key:

```bash
cp .env.example .env               # then edit .env and set ANTHROPIC_API_KEY
```

> **Note:** the extraction step calls an LLM provider's API (Anthropic or OpenAI), which requires an API key and is
> billed per use. A chat subscription such as Claude Pro does not include API access. Tests and the offline demo
> never call a provider.

### Command line

```bash
python -m invoiceiq sample_invoices/cafe_receipt.txt
python -m invoiceiq sample_invoices/cafe_receipt.png --tools --trace
```

### API and web UI

```bash
uvicorn invoiceiq.api:app --reload          # API + docs at http://127.0.0.1:8000/docs
streamlit run frontend/app.py               # UI at http://localhost:8501
```

| Endpoint | Purpose |
|---|---|
| `POST /extract` | JSON `{"text": "...", "use_tools": false}` |
| `POST /extract-file` | Multipart upload of a JPG/PNG/WEBP/PDF |
| `POST /extract/stream`, `POST /extract-file/stream` | Same inputs, but **progress is streamed live** as NDJSON |
| `GET /health` | Liveness check |

Both extraction endpoints return the validated invoice **plus its trace**:

```json
{
  "run_id": "3f9c1a2b4d5e",
  "invoice": { "invoice_number": "DG-20481", "total": "23.49", "...": "..." },
  "attempts": 2,
  "failures": [
    { "attempt": 1, "stage": "schema",
      "issues": [{ "location": "$", "message": "subtotal 21.7 + tax 1.79 = 23.49, but total is 32.49.", "type": "value_error" }] }
  ],
  "tool_calls": []
}
```

If every attempt fails the API returns `422` with the same failure details instead of unvalidated data.

### Live progress

The streaming endpoints send one JSON event per line while the agent works, so a client can show exactly what is
happening instead of a spinner:

```
  0.0s  🧠 Attempt 1/3: asking the model...
  1.0s  ❌ Rejected: Schema / business-rule violation · subtotal 21.7 + tax 1.79 = 23.49, but total is 32.49.
  1.0s  🔁 Retrying with the exact problems as feedback (attempt 2/3)
  2.0s  ✅ Validated: passed schema and business-rule checks
```

Events: `run_started`, `attempt_started`, `tool_call`, `model_replied`, `validating`, `validation_failed`, `retrying`,
`validated`, `run_failed`, followed by a final `result` (or `error`) event. They come from an `on_event` callback on
`extract_invoice()`, so the same hook works for logging or metrics.

The web UI supports photo upload, in-browser camera capture and pasted text. While a run is in progress it shows this
live checklist, and afterwards the full validation trace.

## Validation rules

| Rule | Behaviour |
|---|---|
| `currency` is one of the supported ISO codes | Enum, reject otherwise |
| Dates are real `YYYY-MM-DD` dates and not in the future | Reject (likely misread) |
| `quantity > 0`, money amounts `>= 0` | Reject |
| `quantity x unit_price = amount` per line | Reject, within 1 cent rounding |
| Line amounts add up to `subtotal` | Reject, within 1 cent |
| `subtotal + tax = total` | Reject, within 1 cent |
| `tax` is at most 30% of `subtotal` | Reject (usually the total was put in the tax field) |

Money uses `Decimal`, never `float`. All business-rule problems found in one output are reported together, so the
model can fix them in a single retry.

## Failure log

Failures are written to `logs/validation_failures.jsonl` (override with `INVOICEIQ_LOG_PATH`), one JSON object per
line:

```json
{"timestamp": "2026-12-22T15:07:14+00:00", "run_id": "3f9c1a2b4d5e", "event": "validation_failure",
 "attempt": 1, "stage": "schema",
 "issues": [{"location": "total", "message": "...", "type": "value_error"}],
 "raw_output": "{...}"}
```

Because recovered failures are logged too, the file answers questions like "which rule does the model violate most?"
and "how often does a retry fix it?":

```bash
jq -r 'select(.event=="validation_failure") | .issues[].location' logs/validation_failures.jsonl | sort | uniq -c
```

## Project layout

```
invoiceiq/
  schemas.py       Pydantic models and business-rule validators
  parsing.py       LLM text -> JSON -> validated model, with structured issues
  agent.py         Generate -> validate -> retry loop
  tools.py         Tools with validated inputs and outputs
  failure_log.py   JSONL validation-failure log
  llm.py           Provider adapters (Claude, OpenAI), tool-use loop
  prompts.py       System prompt (schema generated from the model), retry prompt
  files.py         Image/PDF preparation (rotate, downscale)
  api.py           FastAPI service
  testing.py       Scripted LLM stand-in for tests and offline demos
frontend/app.py    Streamlit UI
tests/             pytest suite (60 tests)
examples/          Offline demo
```

## Design notes

- **Provider-agnostic.** The agent depends only on `LLMClient.complete()`. Claude and OpenAI are adapters, selected
  with `LLM_PROVIDER`. Tool use is currently implemented for the Claude adapter.
- **Testable without a model.** `ScriptedClient` replays fixed responses through the real parsing, validation, retry
  and logging code, so the failure paths are covered deterministically.
- **Errors are written for the model.** Validator messages state what is wrong and what the correct value is, since
  they are sent back verbatim in the retry prompt.
- **Bounded cost.** Retries and tool rounds are capped, and token usage is reported per run.

## Development

```bash
pytest          # tests
ruff check .    # lint
```

## License

MIT. See [LICENSE](LICENSE).
