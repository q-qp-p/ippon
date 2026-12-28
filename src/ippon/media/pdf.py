"""PDFs in requests: each page rendered as an image, as vllm-sr's MOBIUS code renders one (mobius_media._read_pdf).

A PDF sent among a request's images (base64, a `data:application/pdf;base64,` URI, or a file a Python caller names)
is read by every model that reads images as its pages, in order, where the PDF stands among them: PDFium (pypdfium2)
draws each page with its forms and annotations on white, its longer side 1,280 pixels, and the page is passed on as a
PNG, so the model's own image path reads it as it reads any picture. A model that reads PDFs itself (vllm-sr's MOBIUS,
which also reads their text) is given the PDF as sent. pypdfium2 is imported when a request first holds a PDF.
"""

from __future__ import annotations

import importlib
import io
from collections.abc import Sequence
from typing import Any

from ..errors import InvalidRequest
from .decode import MAX_IMAGES, Media

LONG_SIDE = 1280  # a page's longer side in pixels (mobius_media.PDF_LONG_SIDE)


def pdfium() -> Any:
    """pypdfium2, imported when a request first holds a PDF."""
    return importlib.import_module("pypdfium2")


def pages(media: Media, where: str = "a PDF") -> tuple[Media, ...]:
    """Each page of the PDF `media` as a PNG image, in order. InvalidRequest for one PDFium can't open (a password
    asks for a key ippon is never sent) or one without pages."""
    module = pdfium()
    try:
        document = module.PdfDocument(media.data)
    except module.PdfiumError as error:
        if "password" in str(error).lower():
            raise InvalidRequest(f"{where}: the PDF is password-protected; send it unlocked") from None
        raise InvalidRequest(f"{where}: not a PDF PDFium can read ({error})") from None
    try:
        if len(document) < 1:
            raise InvalidRequest(f"{where}: the PDF has no pages")
        document.init_forms()
        out = []
        for number in range(len(document)):
            page = document[number]
            try:
                width, height = page.get_size()
                bitmap = page.render(
                    scale=LONG_SIDE / max(width, height),
                    may_draw_forms=True,
                    fill_color=(255, 255, 255, 255),
                    draw_annots=True,
                )
                png = io.BytesIO()
                bitmap.to_pil().convert("RGB").save(png, "PNG", compress_level=1)
            finally:
                page.close()
            out.append(Media.of(png.getvalue(), "image", f"{where}, page {number + 1}", limit=None))
        return tuple(out)
    finally:
        document.close()


def with_pages(images: Sequence[Media]) -> tuple[Media, ...]:
    """`images` with each PDF among them replaced by its pages, in place. InvalidRequest when that makes more than
    MAX_IMAGES images."""
    if not any(m.format == "pdf" for m in images):
        return tuple(images)
    out = [p for i, m in enumerate(images) for p in (pages(m, f"images[{i}]") if m.format == "pdf" else (m,))]
    if len(out) > MAX_IMAGES:
        raise InvalidRequest(
            f"images: {len(out)} images with the PDF's pages, more than the {MAX_IMAGES} a request may hold: "
            "send fewer pages"
        )
    return tuple(out)
