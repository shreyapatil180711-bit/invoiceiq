"""Structured logging of validation failures (JSON Lines).

Every failed validation is appended to a JSONL file - one JSON object per
line - including failures that a later retry recovers from. That makes the
log useful for measuring *how often* and *why* the model fails, not just
which runs were lost:

    {"timestamp": "...", "run_id": "3f9c...", "event": "validation_failure",
     "attempt": 1, "stage": "schema",
     "issues": [{"location": "total", "message": "...", "type": "value_error"}],
     "raw_output": "{...}"}

Each run ends with a ``run_succeeded`` or ``run_failed`` event, so the file
can be grouped by ``run_id`` to reconstruct the full history of any request.
The default location is ``logs/validation_failures.jsonl`` and can be changed
with the ``INVOICEIQ_LOG_PATH`` environment variable.
"""

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from invoiceiq.parsing import Issue

DEFAULT_LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "validation_failures.jsonl"
MAX_RAW_CHARS = 4000  # keep log lines bounded


class FailureLog:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path or os.getenv("INVOICEIQ_LOG_PATH") or DEFAULT_LOG_PATH)
        self._lock = threading.Lock()  # the API may serve concurrent requests

    def _write(self, event: dict[str, Any]) -> None:
        event = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), **event}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, default=str) + "\n")

    def validation_failure(self, run_id: str, attempt: int, stage: str,
                           issues: list[Issue], raw_output: Any = None) -> None:
        if isinstance(raw_output, str) and len(raw_output) > MAX_RAW_CHARS:
            raw_output = raw_output[:MAX_RAW_CHARS] + "...[truncated]"
        self._write({
            "run_id": run_id,
            "event": "validation_failure",
            "attempt": attempt,
            "stage": stage,
            "issues": [issue.model_dump() for issue in issues],
            "raw_output": raw_output,
        })

    def run_finished(self, run_id: str, succeeded: bool, attempts: int, source: str,
                     provider: str = "", model: str = "") -> None:
        self._write({
            "run_id": run_id,
            "event": "run_succeeded" if succeeded else "run_failed",
            "attempts": attempts,
            "source": source,
            "provider": provider,
            "model": model,
        })

    def read(self) -> list[dict[str, Any]]:
        """All events in the log (handy for analysis and tests)."""
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
