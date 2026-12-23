import io

import pytest
from PIL import Image

from invoiceiq.files import MAX_SIDE, UnsupportedFile, prepare_attachment


def _png(width, height, mode="RGB"):
    buf = io.BytesIO()
    Image.new(mode, (width, height), "white").save(buf, format="PNG")
    return buf.getvalue()


def test_pdf_passes_through_unchanged():
    data = b"%PDF-1.7 fake pdf bytes"
    attachment = prepare_attachment(data)
    assert attachment.media_type == "application/pdf" and attachment.data == data


def test_large_image_is_downscaled_to_jpeg():
    attachment = prepare_attachment(_png(4000, 3000))
    assert attachment.media_type == "image/jpeg"
    assert max(Image.open(io.BytesIO(attachment.data)).size) == MAX_SIDE


def test_transparent_image_is_converted():
    assert prepare_attachment(_png(100, 100, mode="RGBA")).media_type == "image/jpeg"


@pytest.mark.parametrize("data", [b"", b"just some text"])
def test_unsupported_files_are_rejected(data):
    with pytest.raises(UnsupportedFile):
        prepare_attachment(data)
