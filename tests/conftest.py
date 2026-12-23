import copy
import json

import pytest

VALID_INVOICE = {
    "invoice_number": "DG-20481",
    "invoice_date": "2026-12-05",
    "vendor": {"name": "THE DAILY GRIND COFFEE CO.", "address": "418 W Randolph St", "tax_id": "36-4821907"},
    "currency": "USD",
    "line_items": [
        {"description": "Cappuccino (12oz)", "quantity": 2, "unit_price": 4.75, "amount": 9.50},
        {"description": "Blueberry Muffin", "quantity": 1, "unit_price": 3.25, "amount": 3.25},
        {"description": "Avocado Toast", "quantity": 1, "unit_price": 8.95, "amount": 8.95},
    ],
    "subtotal": 21.70,
    "tax": 1.79,
    "total": 23.49,
}


@pytest.fixture
def invoice_data():
    """A fresh, valid invoice dict that tests can mutate freely."""
    return copy.deepcopy(VALID_INVOICE)


@pytest.fixture
def invoice_json(invoice_data):
    return json.dumps(invoice_data)


@pytest.fixture
def log_path(tmp_path):
    return tmp_path / "validation_failures.jsonl"
