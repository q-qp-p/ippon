"""Synthetic PDFs for the media references: python -I make_pdfs.py [--out pdfs]

Written by hand, object by object, with Pillow only for the scanned page's JPEG, so the files are this repository's
own work, dedicated CC0 1.0 (LICENSES.md). Each covers a case of vllm-sr MOBIUS's PDF reading (media/mobius.py):

    notice-2-pages.pdf      two US Letter pages of Helvetica text: each page's text layer in the state
    mixed-2-pages.pdf       a page of text and a page that only draws: "(no text layer)" for the second
    scan-1-page.pdf         one A4 page that is only a JPEG: no text layer at all, so the state says "[page k]"

Byte-identical output needs the Pillow and libjpeg-turbo the committed files were made with (Pillow 12.3.0); the
committed files, with their sha256 in requests/media-mobius.json, are what the references are made on.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

from PIL import Image, ImageDraw

LETTER, A4 = (612, 792), (595, 842)


def document(pages: list[tuple[tuple[int, int], bytes, bytes | None]]) -> bytes:
    """A PDF of `pages`, each (its size in points, its content stream, a JPEG it draws as /Im1 or None), its text in
    Helvetica."""
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"", b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for (width, height), content, jpeg in pages:
        page = len(objects) + 1
        kids.append(f"{page} 0 R")
        resources = "/Font << /F1 3 0 R >>"
        if jpeg is not None:
            resources += f" /XObject << /Im1 {page + 2} 0 R >>"
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] /Resources << {resources} >> "
            f"/Contents {page + 1} 0 R >>".encode()
        )
        objects.append(b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream")
        if jpeg is not None:
            with Image.open(io.BytesIO(jpeg)) as image:
                w, h = image.size
            header = f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB "
            header += f"/BitsPerComponent 8 /Filter /DCTDecode /Length {len(jpeg)} >>\nstream\n"
            objects.append(header.encode() + jpeg + b"\nendstream")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>".encode()
    out = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    table = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % at for at in offsets)
    return out + b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, table)


def text(lines: list[str], size: int = 13) -> bytes:
    """A content stream setting `lines` from the top left of a US Letter page."""
    shown = " ".join(f"({line.replace('(', '[').replace(')', ']')}) Tj 0 -{size + 7} Td" for line in lines)
    return f"BT /F1 {size} Tf 72 720 Td {shown} ET".encode()


def scan() -> bytes:
    """A photographed form: drawn shapes and lines, saved as a JPEG at quality 85."""
    image = Image.new("RGB", (827, 1170), (246, 244, 238))
    draw = ImageDraw.Draw(image)
    draw.rectangle((60, 60, 767, 200), outline=(40, 40, 40), width=4)
    for row in range(10):
        draw.line((80, 280 + 70 * row, 747, 280 + 70 * row), fill=(90, 90, 90), width=2)
    draw.ellipse((600, 960, 760, 1120), outline=(170, 20, 20), width=6)
    out = io.BytesIO()
    image.save(out, "JPEG", quality=85)
    return out.getvalue()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "pdfs")
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    notice = [
        (LETTER, text(["Order 4417", "", "The kettle arrived with a cracked lid.", "I would like a refund,"]), None),
        (
            LETTER,
            text(["not a replacement. The box was undamaged,", "so it broke before it was packed.", "- Dana"]),
            None,
        ),
    ]
    mixed = [
        (LETTER, text(["Invoice 2209", "Two chairs, oak, 129.00 each", "Total due: 258.00"]), None),
        (LETTER, b"0.15 0.35 0.7 rg 120 300 372 260 re f 0.9 0.6 0.1 rg 200 380 210 90 re f", None),
    ]
    (out / "notice-2-pages.pdf").write_bytes(document(notice))
    (out / "mixed-2-pages.pdf").write_bytes(document(mixed))
    (out / "scan-1-page.pdf").write_bytes(document([(A4, b"q 595 0 0 842 0 0 cm /Im1 Do Q", scan())]))


if __name__ == "__main__":
    main()
