"""Command-line interface.

    python -m invoiceiq sample_invoices/cafe_receipt.txt
    python -m invoiceiq sample_invoices/cafe_receipt.png --tools
    python -m invoiceiq invoice.pdf --max-attempts 5 --trace
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from invoiceiq.agent import ExtractionFailed, extract_invoice
from invoiceiq.files import UnsupportedFile, prepare_attachment
from invoiceiq.llm import get_client
from invoiceiq.tools import default_toolbox

TEXT_SUFFIXES = {".txt", ".md", ".csv"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="invoiceiq", description="Extract a validated invoice as JSON.")
    parser.add_argument("path", type=Path, help="Invoice file: .txt, image (jpg/png/webp) or .pdf")
    parser.add_argument("--tools", action="store_true", help="Let the model verify arithmetic with tools")
    parser.add_argument("--max-attempts", type=int, default=3, help="Retry budget (default: 3)")
    parser.add_argument("--trace", action="store_true", help="Print attempts, failures and tool calls")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.trace else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)

    try:
        client = get_client()
        text, attachment = "", None
        if args.path.suffix.lower() in TEXT_SUFFIXES:
            text = args.path.read_text(encoding="utf-8")
        else:
            attachment = prepare_attachment(args.path.read_bytes())
        result = extract_invoice(
            client, text, attachment=attachment,
            toolbox=default_toolbox() if args.tools else None,
            max_attempts=args.max_attempts, source=str(args.path),
        )
    except (OSError, UnsupportedFile, RuntimeError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    except ExtractionFailed as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    print(result.invoice.model_dump_json(indent=2))
    if args.trace:
        trace = result.model_dump(mode="json", exclude={"invoice"})
        print(json.dumps(trace, indent=2), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
