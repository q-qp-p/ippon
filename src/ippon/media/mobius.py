"""vllm-sr MOBIUS's images, videos and PDFs, read as its code reads them (mobius_media.py, "mobius-media/1.0", with
mobius_vision.py and mobius_request.py, shipped in the model repository).

Where they go. MOBIUS takes a request's media as assets placed in the state's strings by placeholders, each replaced
by what stands for it in the text. ippon's placeholders are its anchors: `<image:N>` places images[N - 1] (an image or
a PDF) and `<video:N>` videos[N - 1], as often as the state names it. Media the state names nowhere go in front of a
string state, images then videos, each anchor and a space ahead of its text, as the creator's code places a plain list
of assets (`_listed`). An object or array state names every medium: there is no front of its text.

- An image is decoded by Pillow, turned by its EXIF orientation, transparency put on white (`alpha_composite`), RGB.
  Over 1,638,400 pixels it is scaled down to the largest size under that with its aspect (`fit`), by Lanczos, and a
  file stored other than as PNG is saved as a JPEG at quality 95 and read back (`cap`). The text says "[image k]",
  k its place among everything shown.
- A video is opened by OpenCV from a temporary file, its frame rate and count from the container (a rate outside 0.1
  to 1,000 a second, no frames or over 600 s refused). Frames are read at 2 a second from its start, an even count
  and at least 2, or 32 spread evenly over a video longer than 16 s; each is the last frame at or before its time,
  BGR turned to RGB, capped at 200,704 pixels as an image is (never as a JPEG). A frame the container promises but
  never decodes is the last one decoded. The text says "Video: images 3 to 34 are its frames in order, 2 per second,
  from 00:00.00.".
- A PDF's pages are rendered as media/pdf.py renders them, and their text layers read through PDFium (`page_text`),
  each character with its box on the displayed page. The text holds each page as "[Page p of n]" and its text ("(no
  text layer)" for a page without), pages a blank line apart; a PDF without any text says "[page k]" or "[pages k to
  m]" instead. At most 50 pages a request.

Everything shown (images, frames and pages, at most 64) goes in front of the state, in the order of its uses, each as
one picture: both sides a multiple of 32, the area at least 65,536 pixels and at most 16,777,216, by Qwen's rounding
(`size`), through torchvision's antialiased bicubic. An image or a page is first enlarged toward 1,600,000 pixels,
by at most 2.5 times a side (decision_config.json's image_min_pixels and image_max_zoom), so a small thing takes
more than a token or two; a frame keeps its size.

The state's text keeps a map back to where each character comes from (`StateText`, mobius_media.StateText): the
caller's string (a string state, an object's or an array's own string), or a PDF page's text layer, at which place.
The extensions that point into a text (span, extract, verify) answer with places in those strings, and on a PDF's page
with the box its words cover.
"""

from __future__ import annotations

import ctypes
import hashlib
import io
import json
import math
import os
import re
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar, cast

import numpy as np

from ..errors import ContextTooLong, InvalidRequest
from ..schema import ANCHOR, Request
from .d3_video import opencv
from .decode import Media, pillow
from .pdf import LONG_SIDE, pdfium
from .resize import resize_frames

IMAGE_PIXELS = 1_638_400  # an image's cap before the tower, the board's
FRAME_PIXELS = 200_704  # a video frame's
LEAST, MOST = 65_536, 16_777_216  # a picture's area as the tower reads it (processor_config.json)
SIDE = 32  # a token's side in pixels: a 16-pixel patch, merged 2 x 2
STRETCH = 200  # a picture's longer side over its shorter, at most
MAX_VISUALS = 64
MAX_PDF_PAGES = 50
MAX_VIDEO_SECONDS = 600.0
SOURCE_FPS = (0.1, 1000.0)
VIDEO_FPS = 2  # frames read a second
STATE_FRAMES = 32  # at most, spread over a longer video
PAIR = 2  # a moment's frames
WINDOW = 32  # the frames of a video a track reads together
PDF_CONTROLS = frozenset({0x2, 0x3, 0x93, 0x94, 0x96, 0x97, 0x98, 0xFFFE})  # PDFium's markers, a hyphen when it is one
NO_TEXT = "(no text layer)"
ESCAPED = re.compile(r'["\\\x00-\x1f]')  # what a JSON string escapes, as json.dumps(..., ensure_ascii=False) does

Pieces = list[tuple[str, "tuple[str, int] | None"]]  # a PDF's text: each piece and the page it comes from, or None


DECODED_BYTES = 256 << 20  # the decoded pixels kept for media sent again
T = TypeVar("T")


@dataclass(eq=False)
class Decoded:
    """Media decoded before, by what was made of them and their sha256, so a medium sent again is not decoded again:
    an agent asks about the same image request after request, and a 2400 x 1901 JPEG took 52 ms to decode and cap
    each time. Up to `budget` bytes of pixels, the least recently used dropped first. Nobody writes to what it gives."""

    budget: int = DECODED_BYTES
    _items: OrderedDict[tuple[Any, ...], tuple[Any, int]] = field(default_factory=OrderedDict, repr=False)
    _bytes: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def get(self, key: tuple[Any, ...], decode: Callable[[], T]) -> T:
        """What `decode` gives for `key`, decoded once while it is kept."""
        with self._lock:
            found = self._items.get(key)
            if found is not None:
                self._items.move_to_end(key)
                return cast(T, found[0])
        value = decode()
        size = sum(a.nbytes for a in arrays(value))
        with self._lock:
            if size <= self.budget and key not in self._items:
                self._items[key] = (value, size)
                self._bytes += size
                while self._bytes > self.budget:
                    _, (_, dropped) = self._items.popitem(last=False)
                    self._bytes -= dropped
        return value


def arrays(value: Any) -> list[np.ndarray]:
    """The arrays in a decoded medium (an array, or tuples and lists holding them)."""
    if isinstance(value, np.ndarray):
        return [value]
    if isinstance(value, (tuple, list)):
        return [a for item in value for a in arrays(item)]
    return []


@dataclass(frozen=True)
class Visual:
    """One picture in front of the state: its pixels as decoded and capped (H x W x 3 uint8), the sha256 its
    placeholder rows name it by (a frame's or a page's: its medium's and its place), and whether it is enlarged toward
    the creator's image_min_pixels (an image or a page, not a frame)."""

    rgb: np.ndarray
    sha256: str
    enlarged: bool


@dataclass(frozen=True)
class StateText:
    """The state's text as the model reads it, and the map back to the strings it came from (mobius_media.StateText):
    each character's string (`owner`, an index into `sources`; -1 for markup: JSON's syntax, a medium's label, a
    page's header) and its place in that string (`offset`). A source is ("state", None), ("key", the key or index of
    an object's or an array's own string), ("nested", its key) or ("pdf", (anchor, page))."""

    text: str
    sources: tuple[tuple[str, Any], ...]
    source_texts: tuple[str, ...]
    owner: np.ndarray
    offset: np.ndarray
    pages: Mapping[tuple[str, int], tuple[str, np.ndarray]]  # each PDF page's text and its characters' boxes

    def locate(self, start: int, end: int) -> dict[str, Any] | None:
        """Where text[start:end] comes from: {"text", "start", "end"} in its string, with "key" (an object's key or
        an array's index), or "asset", "page" and "box" (a PDF's page). Markup at its ends is trimmed. None when it
        holds no source text, crosses two strings, or lies in a nested value."""
        start, end = max(0, start), min(len(self.text), end)
        while start < end and self.owner[start] < 0:
            start += 1
        while end > start and self.owner[end - 1] < 0:
            end -= 1
        if start >= end:
            return None
        owners = self.owner[start:end]
        source = int(owners[0])
        if (owners != source).any():
            return None
        kind, key = self.sources[source]
        if kind == "nested":
            return None
        lo, hi = int(self.offset[start]), int(self.offset[end - 1]) + 1
        out: dict[str, Any] = {"text": self.source_texts[source][lo:hi], "start": lo, "end": hi}
        if kind == "key":
            out["key"] = key
        elif kind == "pdf":
            out["asset"], out["page"] = key
            box = page_box(self.pages[key][1], lo, hi)
            if box is not None:
                out["box"] = box
        return out

    def has_text(self) -> bool:
        """Whether a character of a string (not markup) is not blank."""
        return any(not self.text[i].isspace() for i in np.flatnonzero(self.owner >= 0))


def page_box(boxes: np.ndarray, start: int, end: int) -> dict[str, float] | None:
    """The page area characters start:end cover (mobius_media.PageText.box), or None when none has a box."""
    found = boxes[start:end]
    found = found[~np.isnan(found[:, 0])]
    if not len(found):
        return None
    lows, highs = np.min(found, axis=0), np.max(found, axis=0)
    return {
        "top": round(float(lows[0]), 4),
        "bottom": round(float(highs[1]), 4),
        "left": round(float(lows[2]), 4),
        "right": round(float(highs[3]), 4),
    }


class Builder:
    """A state's text, character by character with where it comes from (mobius_media._Builder)."""

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.owner: list[int] = []
        self.offset: list[int] = []
        self.sources: list[tuple[str, Any]] = []
        self.source_texts: list[str] = []

    def source(self, kind: str, key: Any, text: str) -> int:
        self.sources.append((kind, key))
        self.source_texts.append(text)
        return len(self.sources) - 1

    def markup(self, text: str, escape: bool = False) -> None:
        if escape:
            text = ESCAPED.sub(lambda m: escaped(m.group(0)), text)
        self.parts.append(text)
        self.owner += [-1] * len(text)
        self.offset += [0] * len(text)

    def text(self, text: str, source: int, escape: bool, base: int = 0) -> None:
        """`text` (its places from `base` in its source), as it stands or JSON-escaped, each escape its character's."""
        done = 0
        for match in ESCAPED.finditer(text) if escape else ():
            i = match.start()
            self.plain(text[done:i], source, base + done)
            piece = escaped(text[i])
            self.parts.append(piece)
            self.owner += [source] * len(piece)
            self.offset += [base + i] * len(piece)
            done = i + 1
        self.plain(text[done:], source, base + done)

    def plain(self, text: str, source: int, base: int) -> None:
        self.parts.append(text)
        self.owner += [source] * len(text)
        self.offset += range(base, base + len(text))

    def build(self, pages: Mapping[tuple[str, int], tuple[str, np.ndarray]]) -> StateText:
        return StateText(
            "".join(self.parts),
            tuple(self.sources),
            tuple(self.source_texts),
            np.array(self.owner, dtype=np.int32),
            np.array(self.offset, dtype=np.int64),
            pages,
        )


def escaped(char: str) -> str:
    """One character as json.dumps(..., ensure_ascii=False) writes it inside a string."""
    return json.dumps(char, ensure_ascii=False)[1:-1]


def state_text(
    state: Any,
    uses: Callable[[str], list[str | tuple[str, str | Pieces]]],
    pages: Mapping[tuple[str, int], tuple[str, np.ndarray]],
) -> StateText:
    """The state's text with its map back to its strings (mobius_media._state_text). `uses` splits a string into its
    runs of text and its media's uses, each with what stands for it: a label, or a PDF's text in pieces."""
    out = Builder()

    def string(value: str, kind: str, key: Any, escape: bool) -> None:
        source = out.source(kind, key, value)
        position = 0
        for part in uses(value):
            if isinstance(part, str):
                out.text(part, source, escape, position)
                position += len(part)
                continue
            anchor, replacement = part
            position += len(anchor)
            if isinstance(replacement, str):
                out.markup(replacement, escape)
                continue
            for piece, where in replacement:
                if where is None:
                    out.markup(piece, escape)
                else:
                    out.text(piece, out.source("pdf", where, piece), escape)

    def value(item: Any, key: Any, top: bool) -> None:
        if isinstance(item, str):
            out.markup('"')
            string(item, "key" if top else "nested", key, True)
            out.markup('"')
        elif isinstance(item, Mapping):
            out.markup("{")
            for i, (k, v) in enumerate(item.items()):
                out.markup((", " if i else "") + json.dumps(k, ensure_ascii=False) + ": ")
                value(v, k, False)
            out.markup("}")
        elif isinstance(item, (list, tuple)):
            out.markup("[")
            for i, v in enumerate(item):
                out.markup(", " if i else "")
                value(v, i, False)
            out.markup("]")
        else:
            out.markup(json.dumps(item, ensure_ascii=False))

    if isinstance(state, str):
        string(state, "state", None, False)
    elif isinstance(state, Mapping):
        out.markup("{")
        for i, (k, v) in enumerate(state.items()):
            out.markup((", " if i else "") + json.dumps(k, ensure_ascii=False) + ": ")
            value(v, k, True)
        out.markup("}")
    else:
        out.markup("[")
        for i, v in enumerate(state):
            out.markup(", " if i else "")
            value(v, i, True)
        out.markup("]")
    return out.build(pages)


@dataclass(frozen=True)
class Asset:
    """A medium the state uses: its kind ("image", "video" or "pdf"), the pictures it shows, the medium itself, and a
    video's length in seconds."""

    kind: str
    pictures: int
    media: Media
    duration: float = 0.0


@dataclass(frozen=True)
class Placed:
    """A request's media as the state reads them: the state with each placeholder replaced by its text, every
    picture in front of it, in the order of the uses, and the state's text with its map back to its strings."""

    state: Any
    visuals: tuple[Visual, ...]
    text: StateText
    assets: Mapping[str, Asset] = field(default_factory=dict)  # each medium used, by its anchor, in the order of use


def upright(image: Any) -> Any:
    """An image as displayed: turned by its EXIF orientation, transparency on white, RGB (mobius_media.upright)."""
    image_module, ops = pillow()
    image = ops.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        white = image_module.new("RGBA", rgba.size, (255, 255, 255, 255))
        return image_module.alpha_composite(white, rgba).convert("RGB")
    return image.convert("RGB")


def fit(width: int, height: int, most: int) -> tuple[int, int]:
    """The size of a width x height image capped at `most` pixels, its aspect kept (mobius_media.fit)."""
    if width * height <= most:
        return width, height
    scale = (most / (width * height)) ** 0.5
    w, h = max(1, int(width * scale)), max(1, int(height * scale))
    while w * h > most:
        if w >= h:
            w -= 1
        else:
            h -= 1
    return w, h


def cap(image: Any, most: int, source: str | None = None) -> np.ndarray:
    """`image`'s pixels, scaled down to at most `most` by Lanczos, and when it came from a file stored other than as
    PNG (`source`, Pillow's format name) saved as a JPEG at quality 95 and read back (mobius_media.cap)."""
    image_module, _ = pillow()
    size = fit(image.width, image.height, most)
    if size != image.size:
        image = image.resize(size, image_module.Resampling.LANCZOS)
        if source is not None and source != "PNG":
            stored = io.BytesIO()
            image.save(stored, format="JPEG", quality=95)
            with image_module.open(io.BytesIO(stored.getvalue())) as read:
                image = read.convert("RGB")
    return np.asarray(image, dtype=np.uint8)


def image(media: Media, where: str) -> np.ndarray:
    """An image's pixels as the creator's code shows it (`upright`, `cap`)."""
    image_module, _ = pillow()
    try:
        with image_module.open(io.BytesIO(media.data)) as found:
            found.seek(0)
            found.load()
            return cap(upright(found), IMAGE_PIXELS, found.format)
    except (OSError, ValueError, SyntaxError, image_module.DecompressionBombError) as error:
        raise InvalidRequest(f"{where}: the image could not be decoded ({error})") from None


def size(height: int, width: int, least: int) -> tuple[int, int]:
    """Both sides a multiple of a token's, the area between `least` and the tower's limit (mobius_vision.Eyes.size)."""
    if max(height, width) > STRETCH * min(height, width):
        raise InvalidRequest(f"a picture's longer side may be at most {STRETCH} times the shorter")
    high, wide = round(height / SIDE) * SIDE, round(width / SIDE) * SIDE
    if high * wide > MOST:
        by = math.sqrt(height * width / MOST)
        return max(SIDE, math.floor(height / by / SIDE) * SIDE), max(SIDE, math.floor(width / by / SIDE) * SIDE)
    if high * wide < least:
        by = math.sqrt(least / (height * width))
        return math.ceil(height * by / SIDE) * SIDE, math.ceil(width * by / SIDE) * SIDE
    return high, wide


def picture(visual: Visual, enlarge: int, zoom: float) -> np.ndarray:
    """A visual's pixels at the size the tower reads it (mobius_vision.Eyes.picture and .resized): an image or a page
    enlarged to about `enlarge` pixels, by at most `zoom` times a side."""
    height, width = visual.rgb.shape[:2]
    least = max(LEAST, min(enlarge, int(zoom * zoom * width * height))) if visual.enlarged else LEAST
    h, w = size(height, width, least)
    if (h, w) == (height, width):
        return visual.rgb
    resized: np.ndarray = resize_frames(visual.rgb[None], h, w, "bicubic")[0]
    return resized


def frame_times(duration: float) -> list[float]:
    """The times a video's frames are read at (mobius_media.state_times)."""
    count = max(2, math.floor(duration * VIDEO_FPS + 1e-9))
    count -= count % 2
    if count <= STATE_FRAMES:
        return [k / VIDEO_FPS for k in range(count)]
    return [i * duration / STATE_FRAMES for i in range(STATE_FRAMES)]


def clock(seconds: float) -> str:
    """mm:ss.ss (mobius_media.clock)."""
    minutes = int(seconds // 60)
    return f"{minutes:02d}:{seconds - 60 * minutes:05.2f}"


def video(media: Media, where: str) -> tuple[list[np.ndarray], str, float]:
    """A video's frames as the state reads them, the text standing for them, its first image to be numbered `{first}`
    (mobius_media._visuals), and its length in seconds."""
    shown, duration = frames_at(media, where, frame_times)
    spread = len(shown) == STATE_FRAMES and frame_times(duration)[1] != 1 / VIDEO_FPS
    rate = STATE_FRAMES / duration if spread else VIDEO_FPS
    line = f"Video: images {{first}} to {{last}} are its frames in order, {rate:g} per second, from {clock(0.0)}."
    return shown, line, duration


def frames_at(media: Media, where: str, times: Callable[[float], list[float]]) -> tuple[list[np.ndarray], float]:
    """A video's frames at `times` of its length, each the last frame at or before its time, BGR turned to RGB and
    capped at 200,704 pixels, and its length (mobius_media._probe_video and ._decode_frames). A frame the container
    promises but never decodes is the last one decoded."""
    cv2 = opencv()
    handle = tempfile.NamedTemporaryFile(prefix="ippon-video-", delete=False)  # noqa: SIM115 (closed in the try)
    path = handle.name
    reader = None
    try:
        with handle:
            handle.write(media.data)
        reader = cv2.VideoCapture(path)
        if not reader.isOpened():
            raise InvalidRequest(f"{where}: the video could not be opened")
        fps = float(reader.get(cv2.CAP_PROP_FPS) or 0.0)
        total = int(reader.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if not (math.isfinite(fps) and SOURCE_FPS[0] <= fps <= SOURCE_FPS[1]) or total < 1:
            raise InvalidRequest(f"{where}: the video's frame rate or count cannot be read")
        duration = total / fps
        if duration > MAX_VIDEO_SECONDS:
            raise InvalidRequest(f"{where} is {duration:.1f} s long, over {MAX_VIDEO_SECONDS:g} s")
        indices = [min(total - 1, math.floor(t * fps + 1e-6)) for t in times(duration)]
        wanted = sorted(set(indices))
        frames: dict[int, np.ndarray] = {}
        last, number, k = None, 0, 0
        while k < len(wanted) and reader.grab():
            if number == wanted[k]:
                ok, frame = reader.retrieve()
                if ok and frame is not None and frame.size:
                    last = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if last is not None:
                    frames[number] = cap(pillow()[0].fromarray(last), FRAME_PIXELS)
                k += 1
            number += 1
    except cv2.error as error:
        raise InvalidRequest(f"{where}: the video could not be decoded ({error.__class__.__name__})") from None
    finally:
        if reader is not None:
            reader.release()
        os.unlink(path)
    if not frames:
        raise InvalidRequest(f"{where}: no frame of the video could be decoded")
    final = frames[max(frames)]  # a container that counts more frames than it holds: the last decoded one stays
    return [frames.get(i, final) for i in indices], duration


def track_times(duration: float, rate: int) -> list[float]:
    """The times a track reads a video's frames at: 2 x `rate` a second from its start, an even count and at least 2
    (mobius_media.sample_times)."""
    fps = PAIR * rate
    count = max(PAIR, math.floor(duration * fps + 1e-9))
    count -= count % PAIR
    return [k / fps for k in range(count)]


def windows(
    frames: Sequence[np.ndarray], fps: float, at: float | None = None
) -> list[tuple[list[np.ndarray], list[float], list[float]]]:
    """A video's frames (`fps` a second) in the windows of 32 a track reads them in: the frames (an odd count's last
    one twice), each moment's time (two frames each, its time their middle), and the moments asked for: all, or the
    one nearest `at` (mobius_vision.windows)."""
    starts: Sequence[int] = range(0, len(frames), WINDOW)
    if at is not None:
        frame = min(len(frames) - 1, max(0, math.floor(at * fps + 1e-6)))
        starts = [frame - frame % WINDOW]
    out = []
    for start in starts:
        part = list(frames[start : start + WINDOW])
        part += part[-1:] if len(part) % PAIR else []
        times = [round(start / fps + (k + (PAIR - 1) / 2) / fps, 4) for k in range(0, len(part), PAIR)]
        out.append((part, times, times if at is None else [min(times, key=lambda t: abs(t - at))]))
    return out


def moment(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Two frames as one moment of the tower, [2, H, W, 3] at the size it reads them (mobius_vision.Eyes.moments)."""
    height, width = frames[0].shape[:2]
    h, w = size(height, width, LEAST)
    stacked = np.stack(list(frames))
    return stacked if (h, w) == (height, width) else resize_frames(stacked, h, w, "bicubic")


def page_text(module: Any, page: Any, width: float, height: float) -> tuple[str, np.ndarray]:
    """A page's text layer as the creator's code reads it (mobius_media._page_text): PDFium's characters in its
    order, its line breaks as "\\n" (a "\\r\\n" as one), a line-end hyphen as "-", control characters and unpaired
    surrogates dropped, trailing whitespace stripped; and each character's box on the displayed page, [top, bottom,
    left, right] as fractions (NaN for a blank or a character without one)."""
    raw = module.raw
    textpage = page.get_textpage()
    try:
        handle = textpage.raw
        count = textpage.count_chars()
        values = [ctypes.c_double() for _ in range(4)]  # left, right, bottom, top
        refs = [ctypes.byref(v) for v in values]
        rects = np.full((count, 4), np.nan)  # left, bottom, right, top of each character kept
        chars: list[str] = []
        pending: int | None = None
        after_cr = False
        for k in range(count):
            code = int(raw.FPDFText_GetUnicode(handle, k))
            if code in PDF_CONTROLS:
                if not raw.FPDFText_IsHyphen(handle, k):
                    continue
                code = 0x2D
            elif code == 0:
                continue
            if 0xD800 <= code <= 0xDBFF:
                pending = code
                continue
            if 0xDC00 <= code <= 0xDFFF:
                if pending is None:
                    continue
                code = 0x10000 + ((pending - 0xD800) << 10) + (code - 0xDC00)
            pending = None
            char = chr(code)
            if char == "\n" and after_cr:
                after_cr = False
                continue
            after_cr = char == "\r"
            if after_cr:
                char = "\n"
            if char not in "\n\t " and raw.FPDFText_GetCharBox(handle, k, *refs):
                left, right, bottom, top = (v.value for v in values)
                if right > left and top > bottom:
                    rects[len(chars)] = (left, bottom, right, top)
            chars.append(char)
    finally:
        textpage.close()
    text = "".join(chars).rstrip()
    return text, display_boxes(raw, page, width, height, rects[: len(text)])


def display_boxes(raw: Any, page: Any, width: float, height: float, rects: np.ndarray) -> np.ndarray:
    """Boxes in the page's space, [n, (left, bottom, right, top)], as fractions of the displayed page, [n, (top,
    bottom, left, right)], through PDFium's FPDF_PageToDevice (its rotation and crop) read as an affine map at three
    points (mobius_media._display_boxes); a NaN row stays NaN."""
    scale = 1000.0
    size_x, size_y = round(width * scale), round(height * scale)
    x, y = ctypes.c_int(), ctypes.c_int()

    def device(px: float, py: float) -> np.ndarray:
        raw.FPDF_PageToDevice(page, 0, 0, size_x, size_y, 0, px, py, x, y)
        return np.array([x.value / size_x, y.value / size_y])

    origin = device(0.0, 0.0)
    ex, ey = (device(scale, 0.0) - origin) / scale, (device(0.0, scale) - origin) / scale
    xs, ys = [], []
    for cx, cy in ((0, 1), (0, 3), (2, 1), (2, 3)):
        point = origin + np.outer(rects[:, cx], ex) + np.outer(rects[:, cy], ey)
        xs.append(point[:, 0])
        ys.append(point[:, 1])
    left, right = np.min(xs, axis=0), np.max(xs, axis=0)
    top, bottom = np.min(ys, axis=0), np.max(ys, axis=0)
    return np.asarray(np.clip(np.stack([top, bottom, left, right], axis=1), 0.0, 1.0), dtype=np.float64)


def pdf(
    media: Media, where: str, room: int = MAX_PDF_PAGES
) -> tuple[list[np.ndarray], list[tuple[str, np.ndarray]], int]:
    """A PDF's pages, rendered and capped as an image is, their text layers with their characters' boxes, and its
    page count (mobius_media._read_pdf). ContextTooLong, before any page is drawn, for more pages than the `room` the
    request's PDFs have left of MAX_PDF_PAGES."""
    module = pdfium()
    try:
        document = module.PdfDocument(media.data)
    except module.PdfiumError as error:
        if "password" in str(error).lower():
            raise InvalidRequest(f"{where}: the PDF is password-protected; send it unlocked") from None
        raise InvalidRequest(f"{where}: not a PDF PDFium can read ({error})") from None
    try:
        count = len(document)
        if count < 1:
            raise InvalidRequest(f"{where}: the PDF has no pages")
        if count > room:
            raise ContextTooLong(f"{where}: the request's PDFs have over {MAX_PDF_PAGES} pages to read")
        document.init_forms()
        pages, texts = [], []
        for number in range(count):
            page = document[number]
            try:
                width, height = page.get_size()
                bitmap = page.render(
                    scale=LONG_SIDE / max(width, height),
                    may_draw_forms=True,
                    fill_color=(255, 255, 255, 255),
                    draw_annots=True,
                )
                pages.append(cap(bitmap.to_pil().convert("RGB"), IMAGE_PIXELS))
                texts.append(page_text(module, page, width, height))
            finally:
                page.close()
        return pages, texts, count
    finally:
        document.close()


def pdf_pieces(anchor: str, texts: Sequence[str]) -> Pieces:
    """A PDF's text layers as the state holds them, in pieces, each page's text from that page (mobius_media.
    _pdf_pieces): "[Page p of n]" and its text, "(no text layer)" for a page without, pages a blank line apart."""
    pieces: Pieces = []
    for page, text in enumerate(texts, 1):
        pieces += [("\n\n", None)] if pieces else []
        pieces += [(f"[Page {page} of {len(texts)}]\n", None), (text, (anchor, page)) if text else (NO_TEXT, None)]
    return pieces


def strings(value: Any) -> list[str]:
    """A state's strings in reading order, its object keys never read (mobius_media._strings)."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [s for item in value.values() for s in strings(item)]
    if isinstance(value, (list, tuple)):
        return [s for item in value for s in strings(item)]
    return []


def replaced(value: Any, swap: Callable[[str], str]) -> Any:
    """`value` with each of its strings (keys aside) through `swap`, in reading order."""
    if isinstance(value, str):
        return swap(value)
    if isinstance(value, Mapping):
        return {k: replaced(v, swap) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [replaced(v, swap) for v in value]
    return value


def place(request: Request, decoded: Decoded) -> Placed:
    """The request's media where its state places them (the module's docstring), each decoded once while `decoded`
    keeps it. InvalidRequest for a medium an object or array state names nowhere, a PDF over the pages a request may
    hold, or more pictures than 64."""
    media = {f"<image:{i}>": m for i, m in enumerate(request.images, 1)}
    media |= {f"<video:{i}>": m for i, m in enumerate(request.videos, 1)}
    if not media:
        return Placed(request.state, (), state_text(request.state, lambda text: [text], {}))
    state = request.state
    named = {f"<{kind}:{n}>" for text in strings(state) for kind, n in ANCHOR.findall(text)}
    unnamed = [anchor for anchor in media if anchor not in named]
    if unnamed and not isinstance(state, str):
        raise InvalidRequest(
            f"state: MOBIUS reads each medium where the state places it, and an object or array state has no front "
            f"to put it at: name {unnamed[0]} in one of its strings"
        )
    if unnamed and isinstance(state, str):
        state = " ".join(unnamed) + (" " + state if state else "")
    visuals: list[Visual] = []
    pages = 0
    read: dict[str, Any] = {}  # each medium decoded once, however often the state names it
    stood: list[str | Pieces] = []  # what stands for each use, in order
    layers: dict[tuple[str, int], tuple[str, np.ndarray]] = {}  # each PDF page's text layer, by its anchor and page
    assets: dict[str, Asset] = {}

    def stands(anchor: str) -> str | Pieces:
        """What one use of a medium puts in front of the state, and the text that stands for it there: a label, or a
        PDF's text in pieces."""
        nonlocal pages
        m = media[anchor]
        where = f"{'videos' if anchor.startswith('<video') else 'images'}[{anchor.split(':')[1][:-1]}]"
        first = len(visuals) + 1
        if m.kind == "video":
            if anchor not in read:
                read[anchor] = decoded.get(("video", m.sha256), lambda: video(m, where))
            frames, line, duration = read[anchor]
            visuals.extend(Visual(f, part(m, i), False) for i, f in enumerate(frames))
            assets.setdefault(anchor, Asset("video", len(frames), m, duration))
            return str(line).format(first=first, last=first + len(frames) - 1)
        if m.format == "pdf":
            if anchor not in read:
                most = MAX_PDF_PAGES - pages
                read[anchor] = decoded.get(("pdf", m.sha256, most), lambda: pdf(m, where, most))
                pages += read[anchor][2]
            rendered, found, _ = read[anchor]
            visuals.extend(Visual(p, part(m, i), True) for i, p in enumerate(rendered))
            assets.setdefault(anchor, Asset("pdf", len(rendered), m))
            layers.update({(anchor, page): layer for page, layer in enumerate(found, 1)})
            texts = [text for text, _ in found]
            if any(texts):
                return pdf_pieces(anchor, texts)
            last = first + len(rendered) - 1
            return f"[page {first}]" if first == last else f"[pages {first} to {last}]"
        if anchor not in read:
            read[anchor] = decoded.get(("image", m.sha256), lambda: image(m, where))
        visuals.append(Visual(read[anchor], m.sha256, True))
        assets.setdefault(anchor, Asset("image", 1, m))
        return f"[image {first}]"

    def swap(found: re.Match[str]) -> str:
        if found[0] not in media:
            return found[0]
        stood.append(stands(found[0]))
        made = stood[-1]
        return made if isinstance(made, str) else "".join(piece for piece, _ in made)

    placed = replaced(state, lambda text: ANCHOR.sub(swap, text))
    if len(visuals) > MAX_VISUALS:
        raise ContextTooLong(
            f"the state shows {len(visuals)} images (images, PDF pages and video frames), over {MAX_VISUALS}"
        )
    queue = iter(stood)

    def uses(text: str) -> list[str | tuple[str, str | Pieces]]:
        out: list[str | tuple[str, str | Pieces]] = []
        done = 0
        for found in ANCHOR.finditer(text):
            if found[0] in media:
                out += [text[done : found.start()], (found[0], next(queue))]
                done = found.end()
        return [*out, text[done:]]

    return Placed(placed, tuple(visuals), state_text(state, uses, layers), assets)


def part(media: Media, place: int | str) -> str:
    """The sha256 a video's frame or a PDF's page is known by: its medium's and its place (a track's moment: its
    rate, window and frame)."""
    return hashlib.sha256(f"{media.sha256}/{place}".encode()).hexdigest()
