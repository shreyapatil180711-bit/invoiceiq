import pytest

from invoiceiq.parsing import OutputValidationError, extract_json_text, parse_model
from invoiceiq.schemas import Invoice


@pytest.mark.parametrize(
    "raw",
    [
        '{"a": 1}',
        '```json\n{"a": 1}\n```',
        '```\n{"a": 1}\n```',
        'Here is the invoice:\n{"a": 1}\nLet me know if you need anything else.',
    ],
)
def test_extract_json_text_strips_wrappers(raw):
    assert extract_json_text(raw) == '{"a": 1}'


def test_valid_output_parses(invoice_json):
    assert parse_model(invoice_json, Invoice).invoice_number == "DG-20481"


def test_fenced_output_parses(invoice_json):
    assert parse_model(f"```json\n{invoice_json}\n```", Invoice).currency.value == "USD"


@pytest.mark.parametrize("raw", ["not json at all", '{"invoice_number": "DG-1", "vendor": {"na', "[1, 2, 3]"])
def test_malformed_output_is_a_parse_error(raw):
    with pytest.raises(OutputValidationError) as err:
        parse_model(raw, Invoice)
    assert err.value.stage == "parse"
    assert err.value.issues[0].type in {"json_invalid", "json_type"}


def test_schema_violation_is_a_schema_error_with_locations(invoice_data):
    import json

    invoice_data["currency"] = "Dollars"
    invoice_data["line_items"][0]["quantity"] = -1
    with pytest.raises(OutputValidationError) as err:
        parse_model(json.dumps(invoice_data), Invoice)
    assert err.value.stage == "schema"
    locations = {issue.location for issue in err.value.issues}
    assert {"currency", "line_items.0.quantity"} <= locations


def test_business_rule_message_has_no_pydantic_prefix(invoice_data):
    import json

    invoice_data["total"] = 32.49
    with pytest.raises(OutputValidationError) as err:
        parse_model(json.dumps(invoice_data), Invoice)
    assert err.value.issues[0].message.startswith("subtotal 21.7 + tax 1.79")
