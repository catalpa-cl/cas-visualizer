"""Text width without a font library, to lay out drawings before their font is known."""

from __future__ import annotations

import unicodedata

# Widths of the characters from space to '~' in 1/1000 of the font size, for Arial and the fonts
# that share its metrics (Helvetica, Liberation Sans)
# fmt: off
_REGULAR = (
    278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556,
    556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722,
    667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944,
    667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222,
    500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334,
    584,
)
_BOLD = (
    278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556,
    556, 556, 556, 556, 556, 556, 556, 333, 333, 584, 584, 584, 611, 975, 722, 722, 722, 722, 667,
    611, 778, 722, 278, 556, 722, 611, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667,
    667, 611, 333, 278, 333, 584, 556, 333, 556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556,
    278, 889, 611, 611, 611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584,
)
# fmt: on


# The first three have the same metrics, the others are fallbacks for PNG export on servers
DEFAULT_FONT = "Arial, Helvetica, Liberation Sans, DejaVu Sans, sans-serif"


def text_width(text: str, size: float, *, bold: bool = False) -> float:
    """Approximate width of the text in Arial. Non-Latin characters are estimated generously."""
    table = _BOLD if bold else _REGULAR
    total = 0
    for char in unicodedata.normalize("NFC", text):
        base = unicodedata.normalize("NFD", char)[0]  # without accents
        if " " <= base <= "~":
            total += table[ord(base) - 32]
        elif unicodedata.combining(base):
            continue
        elif unicodedata.east_asian_width(char) in "WF":
            total += 1000
        else:
            total += 700
    return total * size / 1000


def has_known_width(text: str) -> bool:
    """Whether `text_width` is exact for Arial, apart from kerning."""
    return all(
        " " <= char <= "~"
        for char in unicodedata.normalize("NFD", text)
        if not unicodedata.combining(char)
    )
