"""Turn raw LLM text into a validated model, or a structured list of issues.

Two distinct failure stages are reported, because they need different fixes:

* ``parse``  - the text is not valid JSON (prose around it, truncated output...)
* ``schema`` - the JSON is well-formed but violates the Pydantic schema
               or one of its business rules
"""

import json
import re
from typing import Literal, TypeVar

from pydantic import BaseModel, ValidationError

M = TypeVar("M", bound=BaseModel)

Stage = Literal["parse", "schema", "tool_input", "tool_output"]

_FENCE_OPEN = re.compile(r"^```[a-zA-Z0-9_-]*\s*")
_FENCE_CLOSE = re.compile(r"\s*```$")


class Issue(BaseModel):
    """One validation problem, in a shape that is easy to log and to show an LLM."""

    location: str
    message: str
    type: str


class OutputValidationError(Exception):
    """Raised when LLM output cannot be turned into the target model."""

    def __init__(self, stage: Stage, issues: list[Issue]):
        self.stage = stage
        self.issues = issues
        super().__init__(f"{stage} error: " + "; ".join(f"{i.location}: {i.message}" for i in issues))


def extract_json_text(text: str) -> str:
    """Strip the wrappers LLMs commonly add around JSON.

    Removes markdown code fences (```json ... ```, even if the closing fence
    is missing because the output was truncated) and any prose before the
    first ``{`` or after the last ``}``.
    """
    candidate = _FENCE_OPEN.sub("", text.strip())
    candidate = _FENCE_CLOSE.sub("", candidate)
    start = candidate.find("{")
    if start > 0:
        candidate = candidate[start:]
    end = candidate.rfind("}")
    if end != -1:
        candidate = candidate[: end + 1]
    return candidate.strip()


def issues_from_validation_error(error: ValidationError) -> list[Issue]:
    """Flatten a Pydantic ValidationError into readable ``Issue`` objects."""
    issues = []
    for err in error.errors():
        location = ".".join(str(part) for part in err["loc"]) or "$"
        message = err["msg"].removeprefix("Value error, ")
        issues.append(Issue(location=location, message=message, type=err["type"]))
    return issues


def parse_model(text: str, model: type[M]) -> M:
    """Parse ``text`` as JSON and validate it against ``model``.

    Raises ``OutputValidationError`` with ``stage="parse"`` for malformed JSON
    and ``stage="schema"`` for schema/business-rule violations.
    """
    json_text = extract_json_text(text)
    try:
        data = json.loads(json_text)
    except json.JSONDecodeError as err:
        issue = Issue(
            location="$",
            message=f"Response is not valid JSON ({err.msg} at line {err.lineno}, column {err.colno}).",
            type="json_invalid",
        )
        raise OutputValidationError("parse", [issue]) from err
    if not isinstance(data, dict):
        issue = Issue(location="$", message="Expected a JSON object at the top level.", type="json_type")
        raise OutputValidationError("parse", [issue])

    try:
        return model.model_validate(data)
    except ValidationError as err:
        raise OutputValidationError("schema", issues_from_validation_error(err)) from err
