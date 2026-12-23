"""InvoiceIQ: a structured-output agent that extracts schema-validated invoices."""

from invoiceiq.agent import ExtractionFailed, ExtractionResult, extract_invoice
from invoiceiq.schemas import Invoice, LineItem, Vendor

__all__ = ["ExtractionFailed", "ExtractionResult", "Invoice", "LineItem", "Vendor", "extract_invoice"]
__version__ = "1.0.0"
