"""
InvoiceIQ - preparing uploaded photos and PDFs for the AI
=========================================================

Phone photos are often huge (5-15 MB) and stored sideways with a
"rotate me" note inside. Claude accepts images up to 5 MB, so we:
    1. turn the photo the right way up
    2. shrink it so the longest side is at most MAX_SIDE pixels
    3. save it as a JPEG
PDFs are passed through unchanged.
"""

import io

from PIL import Image, ImageOps, UnidentifiedImageError

from invoiceiq.llm import Attachment

MAX_SIDE = 2000                      # pixels; plenty to read receipt text
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB upload limit


class UnsupportedFile(ValueError):
    """The upload isn't a readable image or PDF."""


def prepare_attachment(data: bytes) -> Attachment:
    """Turn raw uploaded bytes into an Attachment Claude can read."""
    if not data:
        raise UnsupportedFile("The file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise UnsupportedFile(f"The file is too big (limit is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")

    # PDFs always start with the bytes "%PDF".
    if data[:4] == b"%PDF":
        return Attachment(data=data, media_type="application/pdf")

    try:
        image = Image.open(io.BytesIO(data))
        image = ImageOps.exif_transpose(image)  # fix sideways phone photos
        image = image.convert("RGB")             # JPEG can't store transparency
    except (UnidentifiedImageError, OSError) as problem:
        raise UnsupportedFile(
            "This doesn't look like a photo or PDF. Use JPG, PNG, WEBP or PDF."
        ) from problem

    image.thumbnail((MAX_SIDE, MAX_SIDE))  # only ever shrinks, never enlarges
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=90)
    return Attachment(data=out.getvalue(), media_type="image/jpeg")
