"""vllm-sr MOBIUS's typed values: the text of a number or a date as people write it, and what it means. A port of
mobius_values.py (Apache-2.0, shipped in the model repository), which the Extract extension's answers go through.

normalize("number", "1.234,50 €", "de") is 1234.50, normalize("date", "16. März 2026") is 2026-03-16. No model works
here: these are rules, and a text that does not parse has no value.

- `parse_number`: signs, brackets for a loss, currencies and units, digits grouped by blanks, apostrophes, dots or
  commas, the decimal mark found from the text (one mark before exactly three digits is settled by the language),
  fractions, exponents, and words of scale (1.5k, 3 Mio., 2 lakh, 3億). A range is not a number.
- `parse_date`: year first, day first or month first (settled by impossible values, else by the language), names of
  months in seven languages, and a year with its month or alone. The value is ISO 8601; a day that does not exist is
  no date.
"""

# ruff: noqa: RUF001  (the blanks, dashes and marks people write numbers with are the point)

from __future__ import annotations

import datetime
import re
import unicodedata
from decimal import Decimal, InvalidOperation
from typing import Any

KINDS = ("text", "number", "date")
COMMA_GROUPS = ("en", "ja", "zh", "ko", "he", "th")  # locales whose comma groups thousands
# Locales whose currency has no minor unit in practice: a single mark before exactly three digits groups, whichever
# the mark (Indonesian receipts write both 28.000 and 28,000 for the same amount).
THREE_DIGIT_GROUPS = ("id", "vi")
MONTH_FIRST = ("en-us", "en-ph", "en-ca")
GROUP_CHARS = "    '’"
MONTHS = {
    1: "january jan januar janvier enero gennaio januari január janv ene gen",
    2: "february feb februar février fevrier febrero febbraio februari február févr fév",
    3: "march mar märz marz mars marzo maart március márc",
    4: "april apr avril abril aprile április ápr avr",
    5: "may mai mayo maggio mei május máj",
    6: "june jun juni juin junio giugno június jún",
    7: "july jul juli juillet julio luglio július júl juil",
    8: "august aug août aout agosto augustus augusztus",
    9: "september sep sept septembre septiembre settembre szeptember szept",
    10: "october oct oktober octobre octubre ottobre október okt ott",
    11: "november nov novembre noviembre novembre november",
    12: "december dec dezember décembre decembre diciembre dicembre december dez dic",
}
MONTH = {name: m for m, names in MONTHS.items() for name in names.split()}


def _lang(locale: str | None) -> str:
    return (locale or "").lower().replace("_", "-").split("-")[0]


# ---------------------------------------------------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------------------------------------------------

_CORE = re.compile(r"\d[\d.,    '’]*\d|\d")


_RANGE = re.compile(r"^\s*[-–—]\s*\d")
_EXP = re.compile(r"^[eE]([+-]?\d{1,3})(?![\w])")
_FRACTION = re.compile(r"(\d*)\s*([¼½¾⅐⅑⅒⅓⅔⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞])")
_WHOLE = (",--", ",-", ".-", ",–", ",—")
LONG_SCALE = ("de", "fr", "es", "it", "nl", "hu", "pl", "pt", "sv", "da", "no", "nb", "fi", "cs", "sk", "ro", "tr")
SCALES = {
    3: "thousand thousands tsd tsd. tausend mille 千",
    4: "万 萬",
    5: "lakh lakhs lac",
    6: "million millions mn mio mio. millionen millones milioni millió mln",
    7: "crore crores",
    8: "亿 億",
    9: "bn billion billions mrd mrd. milliard milliarde milliarden milliards miliardi milliárd mld",
    12: "trillion trillions billón billones billionen",
}
SCALE = {w: e for e, words in SCALES.items() for w in words.split()}
_SCALE_WORD = re.compile(r"^([万萬亿億千]|[^\W\d_]+\.?)")


def _scale(after_raw: str, lang: str) -> tuple[int, int] | None:
    """(power of ten, characters consumed) of a scale word right after the number, or None."""
    if after_raw[:1] in ("k", "K") and not after_raw[1:2].isalpha():
        return 3, 1  # attached only: "1.5k" (a spaced "5 K" may be kelvin)
    lead = len(after_raw) - len(after_raw.lstrip())
    m = _SCALE_WORD.match(after_raw[lead:])
    if not m:
        return None
    word = m.group(1).lower()
    e = SCALE.get(word) or SCALE.get(word.rstrip("."))
    if e == 9 and word.rstrip(".") in ("billion", "billions") and lang in LONG_SCALE:
        e = 12
    return (e, lead + len(m.group(1))) if e else None


def _fraction(s: str) -> tuple[str, Decimal | None]:
    """``s`` with its first vulgar fraction (and the integer right before it) replaced by ``0``, and their value."""
    m = _FRACTION.search(s)
    if not m:
        return s, None
    num, _, den = unicodedata.normalize("NFKC", m.group(2)).partition("⁄")
    part = (Decimal(num) / Decimal(den)).quantize(Decimal("0.000001")).normalize()
    return s[: m.start()] + "0" + s[m.end() :], Decimal(int(m.group(1) or 0)) + part


def parse_number(text: str, locale: str | None = None) -> dict[str, Any] | None:
    """{"value": decimal string, "unit": as written or None, "ambiguous": bool} (plus "scale", the power of ten, when
    a scale word multiplied the value), or None when no single number is found."""
    s, fraction = _fraction(text.strip() if text else "")
    s = unicodedata.normalize("NFKC", s).strip()
    s = s.replace("−", "-").replace("٫", ".").replace("٬", ",")
    m = _CORE.search(s)
    if not m:
        return None
    core = m.group(0).rstrip(GROUP_CHARS)
    before, after_raw = s[: m.start()], s[m.start() + len(core) :]
    if _RANGE.match(after_raw):
        return None
    if fraction is None and before[-1:] in (".", ",") and not before[-2:-1].isdigit() and core.isdigit():
        core, before = "0" + before[-1] + core, before[:-1]  # a leading decimal mark: ".5"
    exponent = 0
    em = _EXP.match(after_raw)
    if em and fraction is None:
        exponent, after_raw = int(em.group(1)), after_raw[em.end() :]
    scaled = _scale(after_raw, _lang(locale))
    if scaled:
        after_raw = after_raw[scaled[1] :]
    before, after = before.strip(), after_raw.strip()
    for dash in _WHOLE:
        if after.startswith(dash):
            after = after[len(dash) :].strip()
            break
    if before.endswith("+"):
        before = before[:-1].strip()
    negative = False
    if before.endswith("-") or before.startswith("-"):
        negative, before = True, before.replace("-", "", 1).strip()
    if before.startswith("(") and after.endswith(")"):
        negative, before, after = True, before[1:].strip(), after[:-1].strip()
    if after.startswith("-") and not after[1:2].isalnum():
        negative, after = True, after[1:].strip()
    value, ambiguous = (fraction, False) if fraction is not None else _decimal(core, locale)
    if value is None:
        return None
    power = exponent + (scaled[0] if scaled else 0)
    if power:
        value = value.scaleb(power)
        if value == value.to_integral_value():
            value = value.to_integral_value()  # as the creator's quantize(Decimal(1)), which raises past 28 digits
    if negative:
        value = -value
    unit = " ".join(x for x in (before, after) if x) or None
    out: dict[str, Any] = {"value": format(value, "f"), "unit": unit, "ambiguous": ambiguous}
    if scaled:
        out["scale"] = scaled[0]
    return out


def _decimal(core: str, locale: str | None) -> tuple[Decimal | None, bool]:
    """The value of a digit run with grouping and decimal marks, and whether the mark's reading was ambiguous."""
    for ch in GROUP_CHARS:
        core = core.replace(ch, "")
    dots, commas = core.count("."), core.count(",")
    ambiguous = False
    if dots and commas:
        dec = "." if core.rfind(".") > core.rfind(",") else ","
    elif dots + commas == 0:
        dec = None
    else:
        mark = "." if dots else ","
        if (dots or commas) > 1:
            dec = None  # repeated: grouping
        else:
            tail = core.split(mark)[1]
            if len(tail) == 3 and not core.startswith(("0" + mark, mark)):
                lang = _lang(locale)
                comma_groups = lang in COMMA_GROUPS if lang else True
                ambiguous = not lang
                dec = None if (mark == "," and comma_groups) or (mark == "." and not comma_groups) else mark
                if lang in THREE_DIGIT_GROUPS:
                    dec = None
            else:
                dec = mark
    group = {".", ","} - ({dec} if dec else set())
    for g in group:
        core = core.replace(g, "")
    if dec:
        core = core.replace(dec, ".")
    try:
        return Decimal(core), ambiguous
    except InvalidOperation:
        return None, False


# ---------------------------------------------------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------------------------------------------------


def _year(y: str) -> int:
    n = int(y)
    if len(y) == 2:
        return 2000 + n if n < 70 else 1900 + n
    return n


def _iso(y: int, m: int, d: int | None) -> str | None:
    try:
        if d is None:
            datetime.date(y, m, 1)
            return f"{y:04d}-{m:02d}"
        return datetime.date(y, m, d).isoformat()
    except ValueError:
        return None


def _month(word: str) -> int | None:
    w = word.lower().strip(".")
    return MONTH.get(w) or MONTH.get(unicodedata.normalize("NFKD", w).encode("ascii", "ignore").decode())


_YMD = re.compile(r"(\d{4})\s*[-/.年년]\s*(\d{1,2})\s*[-/.月월]\s*(\d{1,2})\s*[日일.]?")
_BASIC = re.compile(r"(?<![\d.,])((?:19|20)\d{2})(\d{2})(\d{2})(?![\d.,])")
_NUM = re.compile(r"(\d{1,2})\s*[/.\-]\s*(\d{1,2})\s*[/.\-]\s*(\d{4}|\d{2})(?!\d)")
_WORD = r"([^\W\d_]{3,}\.?)"
_DAY = r"(\d{1,2})(?:st|nd|rd|th|\.|er|º)?"
_D_M_Y = re.compile(rf"{_DAY}[\s\-/]*(?:of\s+|de\s+)?{_WORD}[\s\-/]*(?:de\s+)?,?\s*(\d{{4}}|\d{{2}})(?!\d)")
_M_D_Y = re.compile(rf"{_WORD}\s*{_DAY},?\s+(\d{{4}})")
_Y_M_D = re.compile(rf"(\d{{4}})\.?\s*{_WORD}\s*{_DAY}")
_CJK_YM = re.compile(r"(\d{4})\s*[年년]\s*(\d{1,2})\s*[月월]")
_ISO_YM = re.compile(r"(?<![\d/.\-])(\d{4})\s*[-/.]\s*(\d{1,2})(?![\d/.\-]*\d)")
_NUM_MY = re.compile(r"(?<![\d/.\-])(\d{1,2})\s*[/.\-]\s*(\d{4})(?!\d)")
_M_Y = re.compile(rf"{_WORD}\s+(\d{{4}})")
_Y = re.compile(r"(?<![\d.,])([12]\d{3})(?![\d.,]*\d)")


def parse_date(text: str, locale: str | None = None) -> dict[str, Any] | None:
    """{"value": ISO 8601 date, year-month or year, "ambiguous": bool}, or None when no valid date is found."""
    s = unicodedata.normalize("NFKC", text or "").strip()
    if not s:
        return None
    m = _YMD.search(s)
    if m:
        v = _iso(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        return {"value": v, "ambiguous": False} if v else None
    m = _BASIC.search(s)
    if m:
        v = _iso(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if v:
            return {"value": v, "ambiguous": False}
    m = _NUM.search(s)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), _year(m.group(3))
        loc = (locale or "").lower().replace("_", "-")
        if a > 12 >= b:
            order, amb = "dmy", False
        elif b > 12 >= a:
            order, amb = "mdy", False
        else:
            order = "mdy" if loc in MONTH_FIRST else "dmy"
            amb = not loc and a != b
        v = _iso(y, b, a) if order == "dmy" else _iso(y, a, b)
        return {"value": v, "ambiguous": amb} if v else None
    for rx, (yi, mi, di) in ((_Y_M_D, (1, 2, 3)), (_D_M_Y, (3, 2, 1)), (_M_D_Y, (3, 1, 2))):
        for m in rx.finditer(s):
            month = _month(m.group(mi))
            if month:
                v = _iso(_year(m.group(yi)), month, int(m.group(di)))
                if v:
                    return {"value": v, "ambiguous": False}
    for rx, (yi, mi) in ((_CJK_YM, (1, 2)), (_ISO_YM, (1, 2)), (_NUM_MY, (2, 1))):
        m = rx.search(s)
        if m:
            v = _iso(int(m.group(yi)), int(m.group(mi)), None)
            return {"value": v, "ambiguous": False} if v else None
    for m in _M_Y.finditer(s):
        month = _month(m.group(1))
        if month:
            return {"value": _iso(int(m.group(2)), month, None), "ambiguous": False}
    m = _Y.search(s)
    return {"value": m.group(1), "ambiguous": False} if m else None


# ---------------------------------------------------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------------------------------------------------


def normalize(kind: str, text: str, locale: str | None = None) -> dict[str, Any] | None:
    """The typed value of a value span's text (None when it does not parse as ``kind``)."""
    if kind not in KINDS:
        raise ValueError(f"value kind must be one of {KINDS}")
    if kind == "number":
        return parse_number(text, locale)
    if kind == "date":
        return parse_date(text, locale)
    t = " ".join((text or "").split())
    return {"value": t, "ambiguous": False} if t else None


def dates(text: str) -> list[tuple[int, int]]:
    """Where dates with a day stand in ``text``."""
    found = []
    for form, month in ((_M_D_Y, 1), (_D_M_Y, 2), (_Y_M_D, 2)):
        found += [m.span() for m in form.finditer(text) if _month(m.group(month)) is not None]
    return found + [m.span() for form in (_YMD, _NUM, _BASIC) for m in form.finditer(text)]
