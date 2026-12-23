import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from invoiceiq import api
from invoiceiq.failure_log import FailureLog
from invoiceiq.testing import ScriptedClient


@pytest.fixture
def make_client(log_path):
    def _make(responses):
        api.app.dependency_overrides[api.llm_client] = lambda: ScriptedClient(responses)
        api.app.dependency_overrides[api.failure_log] = lambda: FailureLog(log_path)
        return TestClient(api.app)

    yield _make
    api.app.dependency_overrides.clear()


def test_health():
    assert TestClient(api.app).get("/health").json() == {"status": "ok"}


def test_extract_text_returns_invoice_and_trace(make_client, invoice_data, invoice_json):
    bad = json.dumps({**invoice_data, "total": 32.49})
    response = make_client([bad, invoice_json]).post("/extract", json={"text": "receipt"})
    assert response.status_code == 200
    body = response.json()
    assert body["invoice"]["total"] == "23.49"
    assert body["attempts"] == 2
    assert body["failures"][0]["stage"] == "schema"


def test_extract_failure_returns_422_with_details(make_client):
    response = make_client(["not json"]).post("/extract", json={"text": "receipt"})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert len(detail["failures"]) == 3 and detail["failures"][0]["stage"] == "parse"


def test_empty_text_is_rejected_by_request_schema(make_client):
    assert make_client([]).post("/extract", json={"text": ""}).status_code == 422


def test_extract_file_accepts_images(make_client, invoice_json):
    buf = io.BytesIO()
    Image.new("RGB", (40, 20), "white").save(buf, format="PNG")
    response = make_client([invoice_json]).post(
        "/extract-file", files={"file": ("receipt.png", buf.getvalue(), "image/png")}
    )
    assert response.status_code == 200 and response.json()["attempts"] == 1


def test_extract_file_rejects_non_images(make_client):
    response = make_client([]).post("/extract-file", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 415


def _ndjson(response):
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def test_stream_emits_progress_then_result(make_client, invoice_data, invoice_json):
    bad = json.dumps({**invoice_data, "total": 32.49})
    response = make_client([bad, invoice_json]).post("/extract/stream", json={"text": "receipt"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    events = _ndjson(response)
    kinds = [e["event"] for e in events]
    assert kinds[0] == "run_started" and "validation_failed" in kinds and "retrying" in kinds
    assert kinds[-1] == "result"
    assert events[-1]["data"]["attempts"] == 2 and events[-1]["data"]["invoice"]["total"] == "23.49"


def test_stream_reports_failure_as_error_event(make_client):
    events = _ndjson(make_client(["not json"]).post("/extract/stream", json={"text": "receipt"}))
    assert events[-1]["event"] == "error" and events[-1]["status"] == 422
    assert len(events[-1]["detail"]["failures"]) == 3
    assert "run_failed" in [e["event"] for e in events]


def test_file_stream_works_and_rejects_bad_files(make_client, invoice_json):
    buf = io.BytesIO()
    Image.new("RGB", (40, 20), "white").save(buf, format="PNG")
    client = make_client([invoice_json])
    ok = client.post("/extract-file/stream", files={"file": ("r.png", buf.getvalue(), "image/png")})
    assert _ndjson(ok)[-1]["event"] == "result"
    bad = client.post("/extract-file/stream", files={"file": ("n.txt", b"hello", "text/plain")})
    assert bad.status_code == 415
