from __future__ import annotations

from dataclasses import dataclass
from html import escape
from typing import TYPE_CHECKING, NamedTuple

from cas_visualizer._base import VisualizerException
from cas_visualizer.render._segments import split_segments
from cas_visualizer.render._text_width import DEFAULT_FONT, text_width
from cas_visualizer.render.png import svg_to_png
from cas_visualizer.render.span_svg import (
    MARGIN,
    Piece,
    SpanStyle,
    draw_text,
    draw_underlines,
    wrap_text,
)
from cas_visualizer.view import wrap_html_page

if TYPE_CHECKING:
    from cas_visualizer.relation import Relation, RelationView

LABEL_SIZE = 11
LEVEL_HEIGHT = 22  # between arcs above each other
LINE_GAP = 7  # between arcs ending at the same span, less if the span is too short
CORNER = 6  # radius
STUB = 8  # between corner and label of a relation to another line
MAX_NAME = 24  # characters of the span on the other line
ARROW = 4  # half the width of an arrowhead
LINE_SPACE = 10  # between lines of text


class Anchor(NamedTuple):
    line: int
    x: float  # center
    width: float


@dataclass
class Arc:
    """
    A relation above a line of text. If its spans are on different lines, there is a short arc at
    each of them, which is open on one side and has a label that names the other span.
    """

    relation: Relation
    label: str
    left: float
    right: float
    left_span: int | None  # None: open
    right_span: int | None
    level: int = 0


def render_relation_svg(
    view: RelationView,
    *,
    width: float = 800,
    font_size: float = 16,
    color: str = "#1f2328",
    line_color: str = "#6a737d",
    background: str = "#ffffff",
    font: str = DEFAULT_FONT,
) -> str:
    """
    Render as SVG, with the relations above the text and the labels of the spans below it.

    A relation between different lines is drawn as a short arc at both spans, with an arrow up or
    down and the text of the other span.

    - width: lines are wrapped to this width
    - font_size: size of the text
    - color, line_color, background: of the text and labels, of the arcs, and of the drawing
    - font: font families; the layout is computed for Arial
    """
    if font_size <= 0:
        raise VisualizerException("font_size must be > 0")
    if width <= 2 * MARGIN:
        raise VisualizerException(f"width must be > {2 * MARGIN}")
    style = SpanStyle(False, font_size, color, background, font)
    # Only uses text and spans, which both views have
    lines = wrap_text(view.text, split_segments(view), width - 2 * MARGIN, style)
    right = max((p.x + p.width for line in lines for p in line), default=0.0)
    anchors = _anchors(view, lines)
    arcs = _arcs(view, anchors, len(lines), width - MARGIN)

    parts = []
    y: float = MARGIN
    labeled: set[int] = set()
    for line, line_arcs in zip(lines, arcs):
        _spread_ends(line_arcs, anchors)
        _assign_levels(line_arcs, width - MARGIN)
        top = max((arc.level for arc in line_arcs), default=0) * LEVEL_HEIGHT
        if line_arcs:
            y += top + LABEL_SIZE
        # Longer arcs first, so that the labels of shorter ones stay on top
        for arc in sorted(line_arcs, key=lambda arc: -arc.level):
            parts.append(_draw_arc(arc, y, line_color, background, width - MARGIN))
            if arc.label:
                right = max(right, _place_label(arc, width - MARGIN)[1])
        shapes, line_right, height = draw_underlines(line, y, width - MARGIN, style, labeled)
        parts += shapes
        parts += [draw_text(piece, y + font_size, style) for piece in line if piece.text.strip()]
        right = max(right, line_right)
        y += height + LINE_SPACE

    total_width, total_height = round(right + MARGIN, 1), round(y - LINE_SPACE + MARGIN, 1)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_width}" height="{total_height}" '
        f'viewBox="0 0 {total_width} {total_height}" font-family="{escape(font)}" '
        f'font-size="{font_size}" fill="{escape(color)}">\n'
        f'<rect width="100%" height="100%" fill="{escape(background)}"/>\n'
        + "\n".join(parts)
        + "\n</svg>"
    )


def render_relation_html(
    view: RelationView,
    *,
    width: float = 800,
    font_size: float = 16,
    color: str = "#1f2328",
    line_color: str = "#6a737d",
    background: str = "#ffffff",
    font: str = DEFAULT_FONT,
    page: bool = False,
) -> str:
    """
    Render as HTML that contains the SVG.

    - page: return a full HTML document instead of a fragment
    - other options: see `render_relation_svg`
    """
    svg = render_relation_svg(
        view,
        width=width,
        font_size=font_size,
        color=color,
        line_color=line_color,
        background=background,
        font=font,
    )
    fragment = f'<div style="overflow-x: auto">{svg}</div>'
    return wrap_html_page(fragment, "Relations") if page else fragment


def render_relation_png(
    view: RelationView,
    *,
    width: float = 800,
    font_size: float = 16,
    color: str = "#1f2328",
    line_color: str = "#6a737d",
    background: str = "#ffffff",
    font: str = DEFAULT_FONT,
    scale: float = 2,
) -> bytes:
    """
    Render as PNG.

    - scale: pixels per SVG unit
    - other options: see `render_relation_svg`
    """
    svg = render_relation_svg(
        view,
        width=width,
        font_size=font_size,
        color=color,
        line_color=line_color,
        background=background,
        font=font,
    )
    return svg_to_png(svg, background=background, scale=scale, font=font)


# ---------- layout ----------


def _anchors(view: RelationView, lines: list[list[Piece]]) -> dict[int, Anchor]:
    """Where arcs end at each span; at its first part if it is wrapped."""
    extents: dict[int, tuple[int, float, float]] = {}
    for number, line in enumerate(lines):
        for piece in line:
            if not piece.width:
                continue
            for span in piece.segment.active:
                first, left, _ = extents.get(id(span), (number, piece.x, 0))
                if first == number:
                    extents[id(span)] = (first, left, piece.x + piece.width)
    anchors = {}
    for i, span in enumerate(view.spans):
        if id(span) in extents:
            line_number, left, right = extents[id(span)]
            anchors[i] = Anchor(line_number, (left + right) / 2, right - left)
    return anchors


def _arcs(
    view: RelationView, anchors: dict[int, Anchor], line_count: int, limit: float
) -> list[list[Arc]]:
    """The arcs above each line."""
    arcs: list[list[Arc]] = [[] for _ in range(line_count)]
    for relation in view.relations:
        if relation.source not in anchors or relation.target not in anchors:
            continue  # spans without visible text
        first, last = sorted((relation.source, relation.target), key=lambda i: anchors[i][:2])
        (first_line, x1, _), (last_line, x2, _) = anchors[first], anchors[last]
        if first_line == last_line:
            arcs[first_line].append(Arc(relation, relation.label or "", x1, x2, first, last))
            continue
        below = " ".join(filter(None, [relation.label, "↓", _short_text(view, last)]))
        above = " ".join(filter(None, [relation.label, "↑", _short_text(view, first)]))
        arcs[first_line].append(_open_arc(relation, below, first, x1, limit, to_right=True))
        arcs[last_line].append(_open_arc(relation, above, last, x2, limit, to_right=False))
    return arcs


def _open_arc(
    relation: Relation, label: str, span: int, x: float, limit: float, to_right: bool
) -> Arc:
    """The arc at one end of a relation to another line, turned around if there is no room."""
    width = CORNER + STUB + _label_width(label)
    fits_left, fits_right = x - width >= MARGIN, x + width <= limit
    if fits_left != fits_right:
        to_right = fits_right
    if to_right:
        return Arc(relation, label, x, x + width, span, None)
    return Arc(relation, label, x - width, x, None, span)


def _short_text(view: RelationView, index: int) -> str:
    span = view.spans[index]
    text = " ".join(view.text[span.begin : span.end].split())
    return text if len(text) <= MAX_NAME else text[: MAX_NAME - 1].rstrip() + "…"


def _label_width(label: str) -> float:
    return text_width(label, LABEL_SIZE) + 6


def _spread_ends(arcs: list[Arc], anchors: dict[int, Anchor]) -> None:
    """Move the ends of arcs at the same position apart, such that the arcs do not cross there."""
    # Spans can share their center, so the position counts and not the span
    ends: dict[float, tuple[list[Arc], list[Arc], list[Arc]]] = {}
    for arc in arcs:
        left, right = round(arc.left, 1), round(arc.right, 1)
        if arc.left_span is not None and left == right:
            ends.setdefault(left, ([], [], []))[1].append(arc)
            continue
        if arc.right_span is not None:
            ends.setdefault(right, ([], [], []))[0].append(arc)
        if arc.left_span is not None:
            ends.setdefault(left, ([], [], []))[2].append(arc)

    moves: list[tuple[Arc, str, float]] = []
    for to_left, loops, to_right in ends.values():
        # Shorter arcs are inside longer ones
        to_left.sort(key=lambda arc: arc.right - arc.left)
        to_right.sort(key=lambda arc: arc.left - arc.right)
        order = [(arc, "right") for arc in to_left]
        order += [(arc, "left") for arc in loops]
        order += [(arc, "right") for arc in reversed(loops)]
        order += [(arc, "left") for arc in to_right]
        if len(order) == 1:
            continue
        spans = [arc.left_span if side == "left" else arc.right_span for arc, side in order]
        width = max(8, *(anchors[span].width for span in spans if span is not None))
        gap = min(LINE_GAP, width / (len(order) - 1))
        middle = (len(order) - 1) / 2
        moves += [(arc, side, (k - middle) * gap) for k, (arc, side) in enumerate(order)]
    # Only now, as the order depends on the original lengths
    for arc, side, move in moves:
        setattr(arc, side, getattr(arc, side) + move)
    for arc in arcs:
        if arc.left > arc.right:  # overlapping spans with almost the same center
            arc.left = arc.right = (arc.left + arc.right) / 2


def _place_label(arc: Arc, limit: float) -> tuple[float, float]:
    """Left and right end of the label: at the open end or centered, moved if it does not fit."""
    width = _label_width(arc.label)
    if arc.right_span is None:
        left = arc.left + CORNER + STUB
    elif arc.left_span is None:
        left = arc.right - CORNER - STUB - width
    else:
        left = (arc.left + arc.right - width) / 2
    left = max(MARGIN, min(left, limit - width))
    return left, left + width


def _assign_levels(arcs: list[Arc], limit: float) -> None:
    """Each arc is above all shorter ones it overlaps, including their labels."""
    done: list[tuple[float, float, int]] = []
    for arc in sorted(arcs, key=lambda arc: arc.right - arc.left):
        left, right = arc.left, arc.right
        if arc.label:
            label_left, label_right = _place_label(arc, limit)
            left, right = min(left, label_left), max(right, label_right)
        arc.level = 1 + max((lv for a, b, lv in done if a < right and b > left), default=0)
        done.append((left, right, arc.level))


# ---------- drawing ----------


def _draw_arc(arc: Arc, bottom: float, line_color: str, background: str, limit: float) -> str:
    """An arc whose ends are at `bottom`, just above the text."""
    line_color = arc.relation.color or line_color
    y = bottom - arc.level * LEVEL_HEIGHT + 4
    corner = min(CORNER, (arc.right - arc.left) / 2)
    label_left, label_right = _place_label(arc, limit) if arc.label else (arc.left, arc.right)
    up, down = f"V{y + corner:.1f}q0 -{corner:.1f} ", f"V{bottom:.1f}"
    if arc.right_span is None:
        path = f"M{arc.left:.1f} {bottom:.1f}"
        # Straight up to the label if there is no room next to it
        path += (
            f"{up}{corner:.1f} -{corner:.1f}H{label_left:.1f}"
            if label_left >= arc.left + corner
            else f"V{y:.1f}"
        )
    elif arc.left_span is None:
        path = f"M{arc.right:.1f} {bottom:.1f}"
        path += (
            f"{up}-{corner:.1f} -{corner:.1f}H{label_right:.1f}"
            if label_right <= arc.right - corner
            else f"V{y:.1f}"
        )
    else:
        path = f"M{arc.left:.1f} {bottom:.1f}{up}{corner:.1f} -{corner:.1f}"
        path += f"H{arc.right - corner:.1f}q{corner:.1f} 0 {corner:.1f} {corner:.1f}{down}"
    parts = [f'<path d="{path}" fill="none" stroke="{escape(line_color)}" stroke-width="1.2"/>']

    if arc.relation.directed:
        for span, x in ((arc.right_span, arc.right), (arc.left_span, arc.left)):
            if span == arc.relation.target:
                parts.append(
                    f'<path d="M{x:.1f} {bottom + 1:.1f}l-{ARROW} -7h{2 * ARROW}z" '
                    f'fill="{escape(line_color)}"/>'
                )
                break

    if arc.label:
        left, right = label_left, label_right
        is_open = arc.left_span is None or arc.right_span is None
        # In the line, or above if the line is too short
        fits = is_open or right - left + 2 * CORNER + 4 <= arc.right - arc.left
        baseline = y + 4 if fits else y - 4
        # Hides the line, and those of longer arcs that cross the label
        parts.append(
            f'<rect x="{left:.1f}" y="{baseline - 10:.1f}" width="{right - left:.1f}" '
            f'height="13" fill="{escape(background)}"/>'
        )
        parts.append(
            f'<text x="{(left + right) / 2:.1f}" y="{baseline:.1f}" font-size="{LABEL_SIZE}" '
            f'text-anchor="middle">{escape(arc.label)}</text>'
        )
    return "\n".join(parts)
