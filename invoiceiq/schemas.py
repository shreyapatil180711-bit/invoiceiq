"""Pydantic models that define a valid invoice.

Validation happens in two layers:

* **Field constraints** - types, required fields, ranges, enums
  (e.g. ``quantity > 0``, ``currency`` must be an ISO code we support).
* **Cross-field business rules** - model validators that check the numbers
  are internally consistent (line math, subtotal, total, plausible tax,
  no future dates).

Every error message is written to be fed back to the LLM verbatim on a
retry, so each one states what is wrong *and* what the correct value is.
"""

from datetime import date
from decimal import Decimal
from enum import Enum

from pydantic import BaseModel, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Validation policy
# ---------------------------------------------------------------------------
MONEY_TOLERANCE = Decimal("0.01")  # receipts round to the cent
MAX_TAX_RATE = Decimal("0.30")     # above this, the LLM likely put the total in `tax`
ALLOW_FUTURE_DATES = False         # a future date is almost always a misread


def money_matches(a: Decimal, b: Decimal) -> bool:
    """True if two money amounts are equal within ``MONEY_TOLERANCE``."""
    return abs(a - b) <= MONEY_TOLERANCE


class Currency(str, Enum):
    USD = "USD"
    EUR = "EUR"
    GBP = "GBP"
    INR = "INR"
    CAD = "CAD"
    AUD = "AUD"


class Vendor(BaseModel):
    name: str = Field(min_length=1, description="Company or store name")
    address: str | None = Field(default=None, description="Full address if present")
    tax_id: str | None = Field(default=None, description="VAT / GST / EIN number if present")


class LineItem(BaseModel):
    # Decimal, not float: money must be exact (0.1 + 0.2 != 0.3 in float).
    description: str = Field(min_length=1, description="What was bought")
    quantity: Decimal = Field(gt=0, description="How many units")
    unit_price: Decimal = Field(ge=0, description="Price of one unit")
    amount: Decimal = Field(ge=0, description="quantity x unit_price")

    @model_validator(mode="after")
    def check_line_math(self) -> "LineItem":
        expected = self.quantity * self.unit_price
        if not money_matches(expected, self.amount):
            raise ValueError(
                f"Line item '{self.description}': quantity {self.quantity} x "
                f"unit_price {self.unit_price} = {expected}, but amount is {self.amount}. "
                f"Re-read this line on the invoice."
            )
        return self


class Invoice(BaseModel):
    invoice_number: str = Field(min_length=1, description="Invoice or receipt ID")
    invoice_date: date = Field(description="Date in YYYY-MM-DD format")
    vendor: Vendor
    currency: Currency
    line_items: list[LineItem] = Field(min_length=1, description="At least one item")
    subtotal: Decimal = Field(ge=0, description="Sum of all line item amounts")
    tax: Decimal = Field(default=Decimal("0"), ge=0, description="Total tax charged")
    total: Decimal = Field(ge=0, description="subtotal + tax")

    @field_validator("invoice_date")
    @classmethod
    def check_not_future(cls, value: date) -> date:
        if not ALLOW_FUTURE_DATES and value > date.today():
            raise ValueError(
                f"invoice_date {value} is in the future (today is {date.today()}). "
                f"The date was probably misread."
            )
        return value

    @model_validator(mode="after")
    def check_invoice_math(self) -> "Invoice":
        # Collect every problem so the LLM can fix them all in a single retry.
        problems: list[str] = []

        items_sum = sum((item.amount for item in self.line_items), Decimal("0"))
        if not money_matches(items_sum, self.subtotal):
            problems.append(
                f"Line item amounts add up to {items_sum}, but subtotal is {self.subtotal}."
            )

        expected_total = self.subtotal + self.tax
        if not money_matches(expected_total, self.total):
            problems.append(
                f"subtotal {self.subtotal} + tax {self.tax} = {expected_total}, "
                f"but total is {self.total}."
            )

        if self.subtotal > 0 and self.tax > self.subtotal * MAX_TAX_RATE:
            rate = (self.tax / self.subtotal * 100).quantize(Decimal("1"))
            problems.append(
                f"tax {self.tax} is {rate}% of subtotal {self.subtotal}, "
                f"above the {int(MAX_TAX_RATE * 100)}% limit. "
                f"Check that the total wasn't put in the tax field."
            )

        if problems:
            raise ValueError(" | ".join(problems))
        return self
