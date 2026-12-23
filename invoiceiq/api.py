"""HTTP API for the extraction agent (FastAPI).

    GET  /health        liveness check
    POST /extract       JSON body {"text": ..., "use_tools": false}
    POST /extract-file  multipart upload: file (JPG/PNG/WEBP/PDF), use_tools
    POST /extract/stream, /extract-file/stream
                        same inputs, but progress is streamed live as NDJSON
                        (one JSON event per line, ending in "result" or "error")

Both extraction endpoints return an ``ExtractionResult``: the validated
invoice plus its trace (attempts, validation failures, tool calls).

Run:  uvicorn invoiceiq.api:app --reload    Docs: http://127.0.0.1:8000/docs
"""

import json
import queue
import threading
from functools import lru_cache
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from invoiceiq.agent import ExtractionFailed, ExtractionResult, extract_invoice
from invoiceiq.failure_log import FailureLog
from invoiceiq.files import UnsupportedFile, prepare_attachment
from invoiceiq.llm import Attachment, LLMClient, get_client
from invoiceiq.tools import default_toolbox

app = FastAPI(
    title="InvoiceIQ",
    description="Structured-output agent: invoices in, schema-validated JSON out.",
    version="1.0.0",
)


@lru_cache
def llm_client() -> LLMClient:
    try:
        return get_client()
    except (RuntimeError, ValueError) as err:
        raise HTTPException(status_code=503, detail=str(err)) from err


@lru_cache
def failure_log() -> FailureLog:
    return FailureLog()


class TextRequest(BaseModel):
    text: str = Field(min_length=1, description="Raw invoice or receipt text")
    use_tools: bool = Field(default=False, description="Let the model verify arithmetic with validated tools")


def _failure_response(err: Exception) -> tuple[int, Any]:
    """Map an extraction error to an HTTP status and a JSON-able detail."""
    if isinstance(err, ExtractionFailed):
        return 422, {
            "message": str(err),
            "run_id": err.run_id,
            "failures": [f.model_dump() for f in err.failures],
        }
    if isinstance(err, NotImplementedError):
        return 400, {"message": str(err)}
    return 502, {"message": f"LLM provider error: {err}"}  # network, rate limits, rejected file


def _run(client: LLMClient, flog: FailureLog, text: str, attachment: Attachment | None,
         use_tools: bool, source: str) -> ExtractionResult:
    try:
        return extract_invoice(
            client, text, attachment=attachment,
            toolbox=default_toolbox() if use_tools else None,
            failure_log=flog, source=source,
        )
    except Exception as err:
        status, detail = _failure_response(err)
        raise HTTPException(status_code=status, detail=detail) from err


def _stream(client: LLMClient, flog: FailureLog, text: str, attachment: Attachment | None,
            use_tools: bool, source: str) -> StreamingResponse:
    """Run the agent in a thread and stream its progress events as NDJSON."""
    events: queue.Queue = queue.Queue()
    done = object()

    def worker() -> None:
        try:
            result = extract_invoice(
                client, text, attachment=attachment,
                toolbox=default_toolbox() if use_tools else None,
                failure_log=flog, source=source, on_event=events.put,
            )
            events.put({"event": "result", "data": result.model_dump(mode="json")})
        except Exception as err:
            status, detail = _failure_response(err)
            events.put({"event": "error", "status": status, "detail": detail})
        finally:
            events.put(done)

    threading.Thread(target=worker, daemon=True).start()

    def lines():
        while (item := events.get()) is not done:
            yield json.dumps(item, default=str) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/extract", response_model=ExtractionResult)
def extract(body: TextRequest, client: LLMClient = Depends(llm_client),
            flog: FailureLog = Depends(failure_log)) -> ExtractionResult:
    return _run(client, flog, body.text, None, body.use_tools, source="text")


@app.post("/extract/stream")
def extract_stream(body: TextRequest, client: LLMClient = Depends(llm_client),
                   flog: FailureLog = Depends(failure_log)) -> StreamingResponse:
    return _stream(client, flog, body.text, None, body.use_tools, source="text")


def _read_upload(file: UploadFile) -> Attachment:
    try:
        return prepare_attachment(file.file.read())
    except UnsupportedFile as err:
        raise HTTPException(status_code=415, detail=str(err)) from err


@app.post("/extract-file", response_model=ExtractionResult)
def extract_file(
    file: UploadFile = File(..., description="Photo (JPG/PNG/WEBP) or PDF of the invoice"),
    use_tools: bool = Form(False),
    client: LLMClient = Depends(llm_client),
    flog: FailureLog = Depends(failure_log),
) -> ExtractionResult:
    return _run(client, flog, "", _read_upload(file), use_tools, source=f"file:{file.filename or 'upload'}")


@app.post("/extract-file/stream")
def extract_file_stream(
    file: UploadFile = File(..., description="Photo (JPG/PNG/WEBP) or PDF of the invoice"),
    use_tools: bool = Form(False),
    client: LLMClient = Depends(llm_client),
    flog: FailureLog = Depends(failure_log),
) -> StreamingResponse:
    return _stream(client, flog, "", _read_upload(file), use_tools, source=f"file:{file.filename or 'upload'}")
