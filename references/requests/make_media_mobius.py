"""The image, video and PDF requests vllm-sr MOBIUS's media reference is made on: python3 make_media_mobius.py >
media-mobius.json

Deterministic. MOBIUS reads each medium where its state places it (ippon's `<image:N>` and `<video:N>`), and media a
string state names nowhere in front of its text (media/mobius.py). So: the image cases of the other media references
that test decoding (an EXIF turn, transparency, palettes, CMYK, 16-bit gray, a 1-pixel and a 24-pixel image, aspects
of 50:1 and 1:8, a 12 MP photo the creator caps and stores again as a JPEG) placed in front of the text; anchors
inside a text state and a JSON state, one image named twice; videos (6 frames, 2 frames, and a 20 s clip read as 32
frames spread over it); the PDFs of ../media/pdfs (text layers, a page without one, a scan without any); and requests
the creator refuses (a JSON state that names none of its media, a question that names an image).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

MEDIA = Path(__file__).resolve().parents[1] / "media"


def noul(text: str) -> dict[str, Any]:
    return {"type": "noul", "instructions": text}


def choice(text: str, options: dict[str, str | None]) -> dict[str, Any]:
    return {"type": "choice", "instructions": text, "criteria": options}


def case(name: str, state: Any, questions: dict[str, Any], images: tuple[str, ...] = (), videos: tuple[str, ...] = ()):
    request: dict[str, Any] = {"state": state, "questions": questions}
    if images:
        request["images"] = list(images)
    if videos:
        request["videos"] = list(videos)
    named = list(dict.fromkeys([*images, *videos]))
    media = [{"name": n, "sha256": hashlib.sha256((MEDIA / n).read_bytes()).hexdigest()} for n in named]
    return {"name": name, "request": request, "media": media}


def requests() -> list[dict[str, Any]]:
    photo = choice("What does the picture show?", {"earth": "the Earth from space", "moon": "the Moon", "other": None})
    return [
        case("earth-in-front", "Photo from a NASA archive.", {"q": photo}, ("images/earth-apollo17.jpg",)),
        case(
            "exif-arrow",
            "Which way does the arrow point?",
            {"q": choice("Direction", dict.fromkeys(("up", "down", "left", "right")))},
            ("images/arrow-exif6.jpg",),
        ),
        case(
            "transparency-and-palette",
            "Two test images.",
            {"q": noul("Are both images mostly white?")},
            ("images/rgba-circle-512x384.png", "images/palette-stripes-600x400.png"),
        ),
        case(
            "cmyk-and-gray16",
            "Two scans.",
            {"q": noul("Do the scans hold any text?")},
            ("images/cmyk-blocks-640x480.jpg", "images/gray16-gradient-512x256.png"),
        ),
        case(
            "tiny-images",
            "",
            {"q": noul("Is the first image red?")},
            ("images/solid-red-1x1.png", "images/solid-blue-24x24.png", "images/small-circle-100x80.jpg"),
        ),
        case(
            "banner-and-receipt",
            "A banner and a receipt.",
            {"q": noul("Is there a receipt?")},
            ("images/banner-3000x60.png", "images/receipt-400x3200.png"),
        ),
        case("photo-12-mp", "Shapes on a table.", {"q": noul("Are there circles?")}, ("images/shapes-4000x3000.jpg",)),
        case(
            "anchors-in-text",
            "Is <image:2> the same place as <image:1>? Look again at <image:2>.",
            {"q": noul("Do both photos show the same place?")},
            ("images/earth-apollo17.jpg", "images/aldrin-apollo11.jpg"),
        ),
        case(
            "anchors-in-json",
            {"ticket": "The parcel arrived like this: <image:1>", "customer": "Dana", "order": 4417},
            {"q": noul("Is the parcel damaged?"), "r": choice("Team", {"returns": None, "billing": None})},
            ("images/vegetables.jpg",),
        ),
        case(
            "one-anchor-of-two",
            "Here is the chart: <image:2>",
            {"q": noul("Is one image a chart?")},
            ("images/table-invoice-1024x512.png", "images/chart-bars-800x600.png"),
        ),
        case(
            "video-3-s",
            "A short clip.",
            {"q": noul("Does something move across the frame?")},
            videos=("videos/ball-h264-320x240-24fps-3s.mp4",),
        ),
        case(
            "video-1-s",
            "A flash.",
            {"q": noul("Does the clip flash?")},
            videos=("videos/flash-h264-64x48-5fps-1s.mp4",),
        ),
        case(
            "video-20-s",
            {"clip": "<video:1>", "note": "dashcam"},
            {"q": noul("Does a bar move?")},
            videos=("videos/bar-h264-1280x720-29.97fps-20s.mp4",),
        ),
        case(
            "video-and-image",
            "The clip <video:1> and a still <image:1>.",
            {"q": noul("Is the still from the clip?")},
            ("images/circles-720x720.png",),
            ("videos/ball-h264-320x240-24fps-3s.mp4",),
        ),
        case(
            "pdf-text",
            "A customer's letter.",
            {"q": choice("What does the customer want?", {"refund": None, "replacement": None, "nothing": None})},
            ("pdfs/notice-2-pages.pdf",),
        ),
        case(
            "pdf-page-without-text",
            {"document": "<image:1>"},
            {"q": noul("Is this an invoice?")},
            ("pdfs/mixed-2-pages.pdf",),
        ),
        case(
            "pdf-scan",
            "A scanned form, then a photo: <image:1> <image:2>",
            {"q": noul("Is the form filled in?")},
            ("pdfs/scan-1-page.pdf", "images/dashboard-1000x800.jpg"),
        ),
        case(
            "json-names-none", {"ticket": "See the photo."}, {"q": noul("Is a photo attached?")}, ("images/bison.jpg",)
        ),
        case("question-names-an-image", "A photo.", {"q": noul("Is <image:1> a bison?")}, ("images/bison.jpg",)),
    ]


if __name__ == "__main__":
    print(json.dumps(requests(), indent=1, ensure_ascii=False))
