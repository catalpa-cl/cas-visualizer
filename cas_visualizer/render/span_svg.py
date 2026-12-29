from __future__ import annotations

import re
from dataclasses import dataclass
from html import escape
from itertools import groupby
from typing import TYPE_CHECKING

from cas_visualizer._base import VisualizerException
from cas_visualizer.render._colors import text_color
from cas_visualizer.render._segments import Segment, check_style, require_no_overlap, split_segments
from cas_visualizer.render._text_width import DEFAULT_FONT, has_known_width, text_width
from cas_visualizer.render.png import svg_to_png
from cas_visualizer.render.span_html import DEFAULT_COLOR, LABEL_SIZE, ROW_HEIGHT

if TYPE_CHECKING:
    from cas_visualizer.span import Span, SpanView

MARGIN = 12  # around the drawing
PADDING = 5  # highlight: before and after the text of a span
LABEL_GAP = 5  # highlight: before a label

# Units that are not broken across lines: words, but single characters in Chinese and Japanese
_CJK = r"\u3001-\u30ff\u3400-\u9fff\uff00-\uffef"
UNITS = re.compile(rf"\n|[^\S\n]+|[{_CJK}]|[^\s{_CJK}]+")
CHARACTERS = re.compile(r"[^\u0300-\u036f][\u0300-\u036f]*|.", re.DOTALL)


@dataclass(frozen=True)
class SpanStyle:
    highlight: bool
    size: float
    color: str
    background: str
    font: str

    @property
    def label_size(self) -> float:
        return self.size * 0.75 if self.highlight else LABEL_SIZE


@dataclass
class Piece:
    """Part of a unit that lies in one segment. x is set when the piece is put on a line."""

    text: str
    segment: Segment
    before: float  # space for padding
    after: float  # space for padding and labels
    width: float  # of the text only
    x: float = 0

    @property
    def total(self) -> float:
        return self.before + self.width + self.after


@dataclass
class Fragment:
    """Part of a span on one line (underline style)."""

    span: Span
    left: float
    right: float
    has_label: bool


def render_span_svg(
    view: SpanView,
    *,
    style: str = "underline",
    allow_overlap: bool = False,
    width: float = 800,
    font_size: float = 16,
    color: str = "#1f2328",
    background: str = "#ffffff",
    font: str = DEFAULT_FONT,
) -> str:
    """
    Render as SVG.

    - style: 'underline' stacks overlapping spans below the text, 'highlight' colors the text
    - allow_overlap: with 'highlight', draw overlapping spans instead of raising
    - width: lines are wrapped to this width
    - font_size: size of the text
    - color, background: of the text
    - font: font families; the layout is computed for Arial
    """
    check_style(style)
    if font_size <= 0:
        raise VisualizerException("font_size must be > 0")
    if width <= 2 * MARGIN:
        raise VisualizerException(f"width must be > {2 * MARGIN}")
    segments = split_segments(view)
    if style == "highlight" and not allow_overlap:
        require_no_overlap(segments)

    look = SpanStyle(style == "highlight", font_size, color, background, font)
    parts = []
    y: float = MARGIN
    right: float = 0
    labeled: set[int] = set()
    for line in wrap_text(view.text, segments, width - 2 * MARGIN, look):
        if look.highlight:
            shapes, line_right, height = _highlights(line, y, look)
        else:
            shapes, line_right, height = draw_underlines(line, y, width - MARGIN, look, labeled)
        parts += shapes
        parts += [draw_text(piece, y + look.size, look) for piece in line if piece.text.strip()]
        right = max(right, line_right)
        y += height

    total_width, total_height = round(right + MARGIN, 1), round(y + MARGIN, 1)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_width}" height="{total_height}" '
        f'viewBox="0 0 {total_width} {total_height}" font-family="{escape(font)}" '
        f'font-size="{font_size}" fill="{escape(color)}">\n'
        f'<rect width="100%" height="100%" fill="{escape(background)}"/>\n'
        + "\n".join(parts)
        + "\n</svg>"
    )


def render_span_png(
    view: SpanView,
    *,
    style: str = "underline",
    allow_overlap: bool = False,
    width: float = 800,
    font_size: float = 16,
    color: str = "#1f2328",
    background: str = "#ffffff",
    font: str = DEFAULT_FONT,
    scale: float = 2,
) -> bytes:
    """
    Render as PNG.

    - scale: pixels per SVG unit
    - other options: see `render_span_svg`
    """
    svg = render_span_svg(
        view,
        style=style,
        allow_overlap=allow_overlap,
        width=width,
        font_size=font_size,
        color=color,
        background=background,
        font=font,
    )
    return svg_to_png(svg, background=background, scale=scale, font=font)


# ---------- layout ----------


def wrap_text(
    text: str, segments: list[Segment], width: float, style: SpanStyle
) -> list[list[Piece]]:
    """Distribute the text over lines and set the position of each piece."""
    lines: list[list[Piece]] = [[]]
    x: float = 0

    def put(pieces: list[Piece]) -> None:
        nonlocal x
        for piece in pieces:
            piece.x = MARGIN + x + piece.before
            x += piece.total
            lines[-1].append(piece)

    def new_line() -> None:
        nonlocal x
        if lines[-1] and lines[-1][-1].text == " ":
            lines[-1][-1].text, lines[-1][-1].width = "", 0
        lines.append([])
        x = 0

    remaining = iter(segments)
    segment = next(remaining, None)
    for match in UNITS.finditer(text):
        pieces = []
        begin = match.start()
        while segment is not None and begin < match.end():
            end = min(match.end(), segment.end)
            pieces.append(_piece(text, begin, end, segment, style))
            if end == segment.end:
                segment = next(remaining, None)
            begin = end

        if match[0].isspace():
            # As in HTML: whitespace counts once, and not at all at the beginning of a line
            visible = 1 if lines[-1] and match[0] != "\n" else 0
            for piece in pieces[visible:]:
                piece.text, piece.width = "", 0
            put(pieces)
            if match[0] == "\n":
                new_line()
            continue

        if x > 0 and x + sum(piece.total for piece in pieces) > width:
            new_line()
        if sum(piece.total for piece in pieces) <= width:
            put(pieces)
            continue
        for piece in pieces:  # a word that is longer than a line
            for part in _characters(piece, style):
                if x > 0 and x + part.total > width:
                    new_line()
                put([part])

    new_line()
    while len(lines) > 1 and not any(piece.total for piece in lines[-1]):
        lines.pop()
    return lines


def _piece(text: str, begin: int, end: int, segment: Segment, style: SpanStyle) -> Piece:
    before = after = 0.0
    if style.highlight and segment.active:
        if begin == segment.begin and _starts(segment):
            before = PADDING
        if end == segment.end and _ending(segment):
            after = PADDING + sum(
                LABEL_GAP + _label_width(s.label, style) for s in _ending(segment) if s.label
            )
    content = " " if text[begin:end].isspace() else text[begin:end]
    return Piece(content, segment, before, after, text_width(content, style.size))


def _characters(piece: Piece, style: SpanStyle) -> list[Piece]:
    parts = [
        Piece(char, piece.segment, 0, 0, text_width(char, style.size))
        for char in CHARACTERS.findall(piece.text)
    ]
    parts[0].before, parts[-1].after = piece.before, piece.after
    return parts


def _starts(segment: Segment) -> bool:
    return any(span.begin == segment.begin for span in segment.active)


def _ending(segment: Segment) -> list[Span]:
    """Spans whose label comes after the segment, innermost first."""
    return [span for span in reversed(segment.active) if span.end == segment.end]


def _label_width(label: str, style: SpanStyle) -> float:
    return text_width(label, style.label_size, bold=True) + 6


# ---------- drawing ----------


def draw_text(piece: Piece, y: float, style: SpanStyle) -> str:
    # Makes other fonts fit the layout
    fit = f' textLength="{piece.width:.1f}"' if has_known_width(piece.text) else ""
    fill = ""
    if style.highlight and piece.segment.active:
        color = text_color(piece.segment.active[-1].color or DEFAULT_COLOR, style.color)
        fill = f' fill="{escape(color)}"' if color != style.color else ""
    return f'<text x="{piece.x:.1f}" y="{y:.1f}"{fit}{fill}>{escape(piece.text)}</text>'


def _label(label: str, x: float, y: float, style: SpanStyle, fill: str) -> str:
    size = style.label_size
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size:g}" font-weight="bold" '
        f'fill="{fill}">{escape(label)}</text>'
    )


def _highlights(line: list[Piece], y: float, style: SpanStyle) -> tuple[list[str], float, float]:
    """Boxes and labels of a line, its right end and its height."""
    shapes = []
    top, height = y - 0.15 * style.size, 1.5 * style.size
    for _, pieces in groupby(line, key=lambda piece: piece.segment.begin):
        group = [piece for piece in pieces if piece.total]
        if not group or not group[0].segment.active:
            continue
        segment = group[0].segment
        left = group[0].x - group[0].before
        right = group[-1].x + group[-1].width + group[-1].after
        fill = escape(segment.active[-1].color or DEFAULT_COLOR)
        r1, r2 = (4 if group[0].before else 0), (4 if group[-1].after else 0)
        shapes.append(
            f'<path fill="{fill}" d="M{left + r1:.1f} {top:.1f}H{right - r2:.1f}q{r2} 0 {r2} {r2}'
            f"v{height - 2 * r2:.1f}q0 {r2} -{r2} {r2}H{left + r1:.1f}q-{r1} 0 -{r1} -{r1}"
            f'v-{height - 2 * r1:.1f}q0 -{r1} {r1} -{r1}z"/>'
        )
        if group[-1].after:
            x = group[-1].x + group[-1].width
            for span in _ending(segment):
                if not span.label:
                    continue
                x += LABEL_GAP
                label_fill = escape(span.color or DEFAULT_COLOR)
                label_color = escape(text_color(span.color or DEFAULT_COLOR, style.color))
                width = _label_width(span.label, style)
                shapes.append(
                    f'<rect x="{x:.1f}" y="{y + 0.1 * style.size:.1f}" width="{width:.1f}" '
                    f'height="{style.size:.1f}" rx="3" fill="{label_fill}"/>'
                )
                baseline = y + 0.1 * style.size + 0.5 * style.size + 0.36 * style.label_size
                shapes.append(_label(span.label, x + 3, baseline, style, label_color))
                x += width
    right = max((piece.x + piece.width + piece.after for piece in line), default=0)
    return shapes, right, 1.8 * style.size


def draw_underlines(
    line: list[Piece], y: float, limit: float, style: SpanStyle, labeled: set[int]
) -> tuple[list[str], float, float]:
    """
    Lines and labels below a line of text, its right end and its height.

    `labeled` collects the spans that already have their label, on this or a previous line.
    """
    fragments = _fragments(line, labeled)
    right = max((piece.x + piece.width for piece in line if piece.text.strip()), default=0)
    taken: list[list[tuple[float, float]]] = []
    shapes = []
    for fragment in fragments:
        width = _label_width(fragment.span.label or "", style) if fragment.has_label else 0
        label_x = max(MARGIN, min(fragment.left, limit - width))
        begin, end = min(label_x, fragment.left), max(label_x + width, fragment.right)
        # Highest row with enough room for line and label
        for row, others in enumerate(taken):
            if all(end <= other[0] or begin >= other[1] for other in others):
                break
        else:
            row = len(taken)
            taken.append([])
        taken[row].append((begin, end))
        right = max(right, end)

        color = escape(fragment.span.color or DEFAULT_COLOR)
        top = y + 1.3 * style.size + row * ROW_HEIGHT
        shapes.append(
            f'<rect x="{fragment.left:.1f}" y="{top:.1f}" '
            f'width="{fragment.right - fragment.left:.1f}" height="3" fill="{color}"/>'
        )
        if fragment.has_label:
            shapes.append(
                f'<rect x="{label_x:.1f}" y="{top:.1f}" width="{width:.1f}" height="14" rx="2" '
                f'fill="{color}"/>'
            )
            fill = text_color(fragment.span.color or DEFAULT_COLOR)
            shapes.append(_label(fragment.span.label or "", label_x + 3, top + 11, style, fill))
    return shapes, right, 1.5 * style.size + (len(taken) * ROW_HEIGHT + 4 if taken else 0)


def _fragments(line: list[Piece], labeled: set[int]) -> list[Fragment]:
    fragments: dict[int, Fragment] = {}  # by identity, as equal spans may occur twice
    for piece in line:
        if not piece.width:
            continue
        for span in piece.segment.active:
            if id(span) not in fragments:
                has_label = bool(span.label) and id(span) not in labeled
                fragments[id(span)] = Fragment(span, piece.x, piece.x, has_label)
                labeled.add(id(span))
            fragments[id(span)].right = piece.x + piece.width
    return sorted(fragments.values(), key=lambda f: (f.span.begin, -f.span.end))
