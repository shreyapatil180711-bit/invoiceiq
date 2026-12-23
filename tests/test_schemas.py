from datetime import date, timedelta
from decimal import Decimal

import pytest
from pydantic import ValidationError

from invoiceiq.schemas import Invoice, LineItem


def test_valid_invoice_passes(invoice_data):
    invoice = Invoice.model_validate(invoice_data)
    assert invoice.total == Decimal("23.49")
    assert invoice.line_items[0].amount == Decimal("9.5")


@pytest.mark.parametrize(
    "field, value",
    [
        ("currency", "Dollars"),       # not an allowed enum value
        ("invoice_date", "05/12/2026"),  # wrong date format
        ("total", "twenty"),           # not a number
        ("line_items", []),            # at least one item required
    ],
)
def test_field_constraints_reject_bad_values(invoice_data, field, value):
    invoice_data[field] = value
    with pytest.raises(ValidationError):
        Invoice.model_validate(invoice_data)


def test_missing_required_field_is_rejected(invoice_data):
    del invoice_data["vendor"]
    with pytest.raises(ValidationError, match="vendor"):
        Invoice.model_validate(invoice_data)


def test_line_math_must_match():
    with pytest.raises(ValidationError, match="quantity 2 x unit_price 4.75 = 9.50, but amount is 10"):
        LineItem(description="Cappuccino", quantity=2, unit_price=Decimal("4.75"), amount=10)


def test_one_cent_rounding_is_tolerated(invoice_data):
    invoice_data["total"] = 23.50
    assert Invoice.model_validate(invoice_data).total == Decimal("23.5")


def test_subtotal_must_equal_sum_of_items(invoice_data):
    invoice_data["subtotal"] = 25.00
    invoice_data["total"] = 26.79
    with pytest.raises(ValidationError, match="add up to 21.70, but subtotal is 25"):
        Invoice.model_validate(invoice_data)


def test_total_must_equal_subtotal_plus_tax(invoice_data):
    invoice_data["total"] = 32.49
    with pytest.raises(ValidationError, match="but total is 32.49"):
        Invoice.model_validate(invoice_data)


def test_implausible_tax_is_rejected(invoice_data):
    invoice_data["tax"] = 21.70
    invoice_data["total"] = 43.40
    with pytest.raises(ValidationError, match="above the 30% limit"):
        Invoice.model_validate(invoice_data)


def test_all_business_rule_violations_reported_together(invoice_data):
    invoice_data["subtotal"] = 30.00
    invoice_data["tax"] = 20.00
    invoice_data["total"] = 99.00
    with pytest.raises(ValidationError) as err:
        Invoice.model_validate(invoice_data)
    message = str(err.value)
    assert "subtotal is 30" in message and "but total is 99" in message and "30% limit" in message


def test_future_date_is_rejected(invoice_data):
    invoice_data["invoice_date"] = (date.today() + timedelta(days=30)).isoformat()
    with pytest.raises(ValidationError, match="in the future"):
        Invoice.model_validate(invoice_data)


def test_json_schema_is_generated_for_the_prompt():
    schema = Invoice.model_json_schema()
    assert set(schema["required"]) >= {"invoice_number", "invoice_date", "vendor", "currency", "line_items"}
