from decimal import Decimal

from pydantic import BaseModel

from invoiceiq.tools import LineAmountInput, LineAmountOutput, Tool, Toolbox, default_toolbox


def test_valid_call_returns_validated_output():
    call = default_toolbox().execute("calculate_line_amount", {"quantity": 2, "unit_price": 4.75})
    assert call.ok
    assert call.output == {"amount": "9.50"}


def test_sum_amounts_is_exact():
    # 0.1 + 0.2 != 0.3 in floating point; the tool uses Decimal.
    call = default_toolbox().execute("sum_amounts", {"amounts": [0.1, 0.2]})
    assert call.ok and Decimal(call.output["total"]) == Decimal("0.30")


def test_invalid_arguments_are_rejected_before_running():
    ran = []
    tool = Tool("t", "test", LineAmountInput, LineAmountOutput, fn=lambda args: ran.append(args))
    call = Toolbox([tool]).execute("t", {"quantity": -2, "unit_price": "abc"})
    assert not call.ok and call.stage == "tool_input"
    assert {i.location for i in call.issues} == {"quantity", "unit_price"}
    assert ran == []  # the tool never executed


def test_missing_argument_is_rejected():
    call = default_toolbox().execute("calculate_line_amount", {"quantity": 2})
    assert not call.ok and call.issues[0].location == "unit_price"


def test_unknown_tool_is_rejected():
    call = default_toolbox().execute("delete_everything", {})
    assert not call.ok and call.issues[0].type == "unknown_tool"


def test_invalid_tool_response_is_caught():
    # A buggy tool returns a negative amount with too many decimals.
    buggy = Tool("buggy", "test", LineAmountInput, LineAmountOutput, fn=lambda args: {"amount": "-9.505"})
    call = Toolbox([buggy]).execute("buggy", {"quantity": 1, "unit_price": 1})
    assert not call.ok and call.stage == "tool_output"
    assert call.output is None  # bad data is never passed on to the model


def test_tool_exception_is_contained():
    def boom(args):
        raise RuntimeError("database unavailable")

    call = Toolbox([Tool("boom", "test", LineAmountInput, LineAmountOutput, fn=boom)]).execute(
        "boom", {"quantity": 1, "unit_price": 1}
    )
    assert not call.ok and call.issues[0].message == "database unavailable"


def test_error_result_tells_the_model_how_to_fix_it():
    call = default_toolbox().execute("calculate_line_amount", {"quantity": 0, "unit_price": 1})
    text = call.result_for_llm()
    assert "Invalid arguments" in text and "quantity" in text and "call the tool again" in text


def test_tool_spec_schema_comes_from_input_model():
    class Args(BaseModel):
        x: int

    spec = Tool("t", "desc", Args, LineAmountOutput, fn=lambda a: None).spec()
    assert spec["input_schema"]["required"] == ["x"]
