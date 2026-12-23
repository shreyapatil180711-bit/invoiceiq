"""Streamlit frontend for InvoiceIQ.

Upload a photo/PDF, take a photo, or paste text. The page calls the FastAPI
backend and shows the validated invoice together with its validation trace
(attempts, rejected outputs, tool calls).

    uvicorn invoiceiq.api:app --reload      # terminal 1
    streamlit run frontend/app.py           # terminal 2
"""

import json
import os
from pathlib import Path

import requests
import streamlit as st

API = os.getenv("INVOICEIQ_API_URL", "http://127.0.0.1:8000")
TIMEOUT = 180  # seconds; images plus retries can take a while
SAMPLE_PATH = Path(__file__).resolve().parent.parent / "sample_invoices" / "cafe_receipt.txt"
SAMPLE = SAMPLE_PATH.read_text(encoding="utf-8")

UPLOAD, CAMERA, PASTE = "📁 Upload photo or PDF", "📷 Take a photo", "📝 Paste text"
STAGE_LABELS = {
    "parse": "Malformed JSON",
    "schema": "Schema / business-rule violation",
    "tool_input": "Invalid tool arguments",
    "tool_output": "Invalid tool response",
}

st.set_page_config(page_title="InvoiceIQ", page_icon="🧾", layout="wide")


def describe_event(event: dict) -> str | None:
    """One human-readable progress line for a backend event (None = nothing to show)."""
    kind, attempt = event["event"], event.get("attempt")
    if kind == "run_started":
        mode = "with validated tools" if event.get("tools") else "direct extraction"
        return f"Started run `{event['run_id']}` · {event['provider']} `{event['model']}` · {mode}"
    if kind == "attempt_started":
        return f"🧠 **Attempt {attempt}/{event['max_attempts']}**: asking the model..."
    if kind == "tool_call":
        args = ", ".join(f"{k}={v}" for k, v in event["input"].items())
        if event["ok"]:
            return f"🔧 Tool `{event['name']}({args})` → `{event['output']}` (response validated)"
        problem = event["issues"][0]["message"] if event["issues"] else "invalid"
        return f"🔧 Tool `{event['name']}({args})` ❌ rejected ({event['stage']}): {problem}"
    if kind == "model_replied":
        return f"📨 Model replied in {event['seconds']}s ({event['output_tokens']} tokens)"
    if kind == "validating":
        return "🔎 Validating JSON and schema (types, math, business rules)..."
    if kind == "validation_failed":
        label = STAGE_LABELS.get(event["stage"], event["stage"])
        first = event["issues"][0]
        extra = f" (+{len(event['issues']) - 1} more)" if len(event["issues"]) > 1 else ""
        return f"❌ **Rejected: {label}** · `{first['location']}`: {first['message']}{extra} · logged to failure log"
    if kind == "retrying":
        return f"🔁 Retrying with the exact problems as feedback (attempt {attempt}/{event['max_attempts']})"
    if kind == "validated":
        return "✅ **Validated**: passed schema and business-rule checks"
    if kind == "run_failed":
        return f"🛑 Gave up after {event['attempts']} attempts"
    return None


def run_with_progress(method: str, upload, text: str, use_tools: bool) -> None:
    """Send the invoice to the backend and show each step live as it happens."""
    st.session_state.pop("result", None)
    st.session_state.pop("error", None)
    flags = {"use_tools": use_tools}
    try:
        if method == PASTE:
            response = requests.post(f"{API}/extract/stream", json={"text": text, **flags},
                                     stream=True, timeout=TIMEOUT)
        else:
            files = {"file": (upload.name, upload.getvalue(), upload.type or "application/octet-stream")}
            response = requests.post(f"{API}/extract-file/stream", files=files,
                                     data={"use_tools": str(use_tools).lower()}, stream=True, timeout=TIMEOUT)
    except requests.ConnectionError:
        st.session_state["error"] = {"message": f"Can't reach the backend at {API}. "
                                                "Start it with `uvicorn invoiceiq.api:app --reload`."}
        return
    except requests.Timeout:
        st.session_state["error"] = {"message": "The backend took too long to answer. Try again."}
        return

    if response.status_code != 200:  # rejected before the run started (bad file, missing API key...)
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        st.session_state["error"] = detail if isinstance(detail, dict) else {"message": str(detail)}
        return

    with st.status("Working...", expanded=True) as status:
        try:
            for raw in response.iter_lines():
                if not raw:
                    continue
                event = json.loads(raw)
                if event["event"] == "result":
                    st.session_state["result"] = event["data"]
                elif event["event"] == "error":
                    detail = event["detail"]
                    st.session_state["error"] = detail if isinstance(detail, dict) else {"message": str(detail)}
                elif line := describe_event(event):
                    prefix = f"`{event['elapsed']:>5.1f}s`  " if "elapsed" in event else ""
                    st.markdown(prefix + line)
        except requests.RequestException:
            st.session_state["error"] = {"message": "Lost the connection to the backend mid-run."}

        if "result" in st.session_state:
            status.update(label="Done: invoice validated", state="complete", expanded=False)
        else:
            status.update(label="Failed", state="error", expanded=True)


def money(value, currency: str) -> str:
    return f"{float(value):,.2f} {currency}"


def show_failures(failures: list[dict]) -> None:
    for failure in failures:
        st.markdown(f"**Attempt {failure['attempt']}: {STAGE_LABELS.get(failure['stage'], failure['stage'])}**")
        for issue in failure["issues"]:
            st.markdown(f"- `{issue['location']}`: {issue['message']}")


def show_trace(result: dict) -> None:
    with st.expander(f"🔍 Validation trace: {result['attempts']} attempt(s), "
                     f"{len(result['failures'])} rejected, {len(result['tool_calls'])} tool call(s)",
                     expanded=bool(result["failures"])):
        if result["failures"]:
            st.caption("Each rejected output was logged and fed back to the model with the exact problems:")
            show_failures(result["failures"])
        else:
            st.caption("The first output passed schema and business-rule validation.")
        if result["tool_calls"]:
            st.markdown("**Tool calls** (arguments and responses validated with Pydantic)")
            for call in result["tool_calls"]:
                if call["ok"]:
                    st.markdown(f"- ✅ `{call['name']}({call['input']})` → `{call['output']}`")
                else:
                    issue = call["issues"][0]["message"] if call["issues"] else "invalid"
                    st.markdown(f"- ❌ `{call['name']}({call['input']})` rejected ({call['stage']}): {issue}")
        st.caption(f"run `{result['run_id']}` · {result['provider']} `{result['model']}` · "
                   f"{result['input_tokens']} in / {result['output_tokens']} out tokens · {result['seconds']}s")


# ---------------------------------------------------------------------------
st.title("🧾 InvoiceIQ")
st.caption("Structured-output agent: invoices in, schema-validated JSON out. "
           "Every number is checked; invalid outputs are retried with feedback and logged.")

left, right = st.columns([1, 1.25], gap="large")

with left:
    st.subheader("1. Add an invoice")
    method = st.radio("Input", [UPLOAD, CAMERA, PASTE], horizontal=True, label_visibility="collapsed")

    upload, text = None, ""
    if method == UPLOAD:
        upload = st.file_uploader("Drop a photo or PDF", type=["jpg", "jpeg", "png", "webp", "pdf"])
        if upload is not None and upload.type != "application/pdf":
            st.image(upload, caption=upload.name)
        elif upload is not None:
            st.info(f"📄 {upload.name} ready.")
    elif method == CAMERA:
        upload = st.camera_input("Hold the receipt flat, fill the frame, good lighting")
    else:
        text = st.text_area("Invoice text", value=SAMPLE, height=320)

    use_tools = st.toggle("Verify arithmetic with tools", help="The model calls exact Decimal calculator tools; "
                                                                "every tool call is validated. Slower, more tokens.")
    ready = upload is not None or bool(text.strip())
    clicked = st.button("✨ Extract invoice", type="primary", disabled=not ready, width="stretch")

with right:
    st.subheader("2. Validated result")
    if clicked:
        run_with_progress(method, upload, text, use_tools)
    result = st.session_state.get("result")
    error = st.session_state.get("error")

    if error:
        st.error(error.get("message", "Extraction failed."))
        if error.get("failures"):
            with st.expander("Why it failed (also written to the failure log)", expanded=True):
                show_failures(error["failures"])
    elif result is None:
        st.info("The validated invoice will appear here. Progress is shown live while it runs.")
    else:
        invoice = result["invoice"]
        cur = invoice["currency"]
        vendor = invoice["vendor"]

        retry_note = f" after {result['attempts']} attempts" if result["attempts"] > 1 else ""
        st.success(f"✅ Passed schema and business-rule validation{retry_note}.")

        st.markdown(f"### {vendor['name']}")
        tax_id = vendor.get("tax_id") and f"Tax ID: {vendor['tax_id']}"
        details = [d for d in (vendor.get("address"), tax_id) if d]
        if details:
            st.caption("  •  ".join(details))

        c1, c2, c3 = st.columns(3)
        c1.metric("Invoice #", invoice["invoice_number"])
        c2.metric("Date", invoice["invoice_date"])
        c3.metric("Total", money(invoice["total"], cur))

        rows = [
            {"Item": item["description"], "Qty": float(item["quantity"]),
             "Unit price": money(item["unit_price"], cur), "Amount": money(item["amount"], cur)}
            for item in invoice["line_items"]
        ]
        st.dataframe(rows, hide_index=True, width="stretch")

        t1, t2, t3 = st.columns(3)
        t1.metric("Subtotal", money(invoice["subtotal"], cur))
        t2.metric("Tax", money(invoice["tax"], cur))
        t3.metric("Total", money(invoice["total"], cur))

        show_trace(result)

        st.download_button("⬇️ Download JSON", data=json.dumps(invoice, indent=2),
                           file_name=f"invoice_{invoice['invoice_number']}.json",
                           mime="application/json", width="stretch")
        with st.expander("Raw JSON"):
            st.json(invoice)
