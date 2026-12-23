"""Tools the LLM can call, with validation on both sides of every call.

Each tool declares a Pydantic **input model** and **output model**:

* The LLM's arguments are validated against the input model *before* the
  tool runs. Invalid arguments are never executed; the validation issues
  are returned to the LLM as an error result so it can correct the call.
* The tool's return value is validated against the output model *before*
  it is sent back to the LLM, so a buggy tool can't feed it bad data.

The JSON Schema sent to the LLM is generated from the input model, so the
contract the LLM sees and the contract we enforce can never drift apart.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from invoiceiq.parsing import Issue, issues_from_validation_error

CENT = Decimal("0.01")


class ToolCall(BaseModel):
    """Audit record of one tool call: what was asked, what came back, and any issues."""

    name: str
    input: dict[str, Any]
    output: dict[str, Any] | None = None
    ok: bool
    stage: Literal["tool_input", "tool_output"] | None = None
    issues: list[Issue] = Field(default_factory=list)

    def result_for_llm(self) -> str:
        """The content returned to the LLM as the tool result."""
        if self.ok:
            return json.dumps(self.output)
        problems = "; ".join(f"{i.location}: {i.message}" for i in self.issues)
        if self.stage == "tool_input":
            return f"Invalid arguments for {self.name}: {problems}. Fix the arguments and call the tool again."
        return f"Tool {self.name} failed: {problems}."


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    fn: Callable[[Any], Any]

    def spec(self) -> dict[str, Any]:
        """Tool definition in the shape LLM APIs expect (name, description, JSON Schema)."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_model.model_json_schema(),
        }


class Toolbox:
    """A registry of tools that validates every call."""

    def __init__(self, tools: list[Tool]):
        self._tools = {tool.name: tool for tool in tools}

    def specs(self) -> list[dict[str, Any]]:
        return [tool.spec() for tool in self._tools.values()]

    def execute(self, name: str, raw_input: dict[str, Any]) -> ToolCall:
        tool = self._tools.get(name)
        if tool is None:
            issue = Issue(location="name", message=f"Unknown tool '{name}'.", type="unknown_tool")
            return ToolCall(name=name, input=raw_input, ok=False, stage="tool_input", issues=[issue])

        # 1. Validate the LLM's arguments.
        try:
            args = tool.input_model.model_validate(raw_input)
        except ValidationError as err:
            return ToolCall(name=name, input=raw_input, ok=False, stage="tool_input",
                            issues=issues_from_validation_error(err))

        # 2. Run the tool.
        try:
            raw_output = tool.fn(args)
        except Exception as err:  # a tool crash must not crash the agent
            issue = Issue(location="$", message=str(err), type="tool_exception")
            return ToolCall(name=name, input=raw_input, ok=False, stage="tool_output", issues=[issue])

        # 3. Validate the tool's response.
        try:
            output = tool.output_model.model_validate(raw_output)
        except ValidationError as err:
            return ToolCall(name=name, input=raw_input, ok=False, stage="tool_output",
                            issues=issues_from_validation_error(err))

        return ToolCall(name=name, input=raw_input, output=output.model_dump(mode="json"), ok=True)


# ---------------------------------------------------------------------------
# Built-in invoice tools: exact Decimal arithmetic for the numbers LLMs get wrong.
# ---------------------------------------------------------------------------
class LineAmountInput(BaseModel):
    quantity: Decimal = Field(gt=0, description="Number of units")
    unit_price: Decimal = Field(ge=0, description="Price of one unit")


class LineAmountOutput(BaseModel):
    amount: Decimal = Field(ge=0, decimal_places=2)


class SumInput(BaseModel):
    amounts: list[Decimal] = Field(min_length=1, description="Money amounts to add")


class SumOutput(BaseModel):
    total: Decimal = Field(decimal_places=2)


def _line_amount(args: LineAmountInput) -> dict:
    return {"amount": (args.quantity * args.unit_price).quantize(CENT, rounding=ROUND_HALF_UP)}


def _sum_amounts(args: SumInput) -> dict:
    return {"total": sum(args.amounts, Decimal("0")).quantize(CENT, rounding=ROUND_HALF_UP)}


calculate_line_amount = Tool(
    name="calculate_line_amount",
    description="Exactly compute quantity x unit_price for one line item, rounded to the cent.",
    input_model=LineAmountInput,
    output_model=LineAmountOutput,
    fn=_line_amount,
)

sum_amounts = Tool(
    name="sum_amounts",
    description="Exactly add a list of money amounts, e.g. line amounts for the subtotal, "
                "or subtotal and tax for the total.",
    input_model=SumInput,
    output_model=SumOutput,
    fn=_sum_amounts,
)


def default_toolbox() -> Toolbox:
    return Toolbox([calculate_line_amount, sum_amounts])
