from __future__ import annotations

from dataclasses import dataclass
from html import escape
from itertools import chain
from typing import TYPE_CHECKING, Any, Sequence

from cas_visualizer._base import VisualizerException
from cas_visualizer.render._table_layout import Cells, cells, select_columns, sentences
from cas_visualizer.render._text_width import DEFAULT_FONT, has_known_width, text_width
from cas_visualizer.render.png import svg_to_png

if TYPE_CHECKING:
    from cas_visualizer.table import TableView

MARGIN = 12  # around the drawing
SIZE = 13  # of the text
LINE = 18  # height of a line of text
GAP = 14  # between columns
SENTENCE_GAP = 22  # between sentences of a horizontal table
WRAP_GAP = 8  # between the parts of a wrapped sentence
MAX_CELL = 260  # width at which cells of a vertical table are wrapped


@dataclass(frozen=True)
class Style:
    color: str
    line_color: str


@dataclass(frozen=True)
class Drawing:
    parts: list[str]
    width: float
    height: float


def render_table_svg(
    view: TableView,
    *,
    horizontal: bool = False,
    columns: Sequence[str] | None = None,
    width: float = 800,
    color: str = "#1f2328",
    line_color: str = "#6a737d",
    background: str = "#ffffff",
    font: str = DEFAULT_FONT,
) -> str:
    """
    Render as SVG.

    - horizontal: swap rows and columns; each sentence starts on a new line
    - columns: names of the columns to show, in this order
    - width: with `horizontal`, sentences are wrapped to this width
    - color, line_color, background: of values, of column names and lines, and of the drawing
    - font: font families; the layout is computed for Arial
    """
    if width <= 2 * MARGIN:
        raise VisualizerException(f"width must be > {2 * MARGIN}")
    selected = select_columns(view, columns, horizontal)
    style = Style(color, line_color)
    if horizontal:
        drawing = _horizontal(sentences(view, selected), selected, width - 2 * MARGIN, style)
    else:
        drawing = _vertical(cells(view, selected), selected, style)
    total_width = round(drawing.width + 2 * MARGIN, 1)
    total_height = round(drawing.height + 2 * MARGIN, 1)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_width}" height="{total_height}" '
        f'viewBox="0 0 {total_width} {total_height}" font-family="{escape(font)}" '
        f'font-size="{SIZE}" fill="{escape(color)}">\n'
        f'<rect width="100%" height="100%" fill="{escape(background)}"/>\n'
        f'<g transform="translate({MARGIN} {MARGIN})">\n'
        + "\n".join(drawing.parts)
        + "\n</g>\n</svg>"
    )


def render_table_png(
    view: TableView,
    *,
    background: str = "#ffffff",
    font: str = DEFAULT_FONT,
    scale: float = 2,
    **options: Any,
) -> bytes:
    """
    Render as PNG.

    - scale: pixels per SVG unit
    - other options: see `render_table_svg`
    """
    svg = render_table_svg(view, background=background, font=font, **options)
    return svg_to_png(svg, background=background, scale=scale, font=font)


def _horizontal(groups: list[Cells], columns: list[str], width: float, style: Style) -> Drawing:
    names = max((text_width(column, SIZE) for column in columns), default=0) + GAP
    parts: list[str] = []
    right = y = 0.0
    for rows in groups:
        x = 0.0  # 0: a new block is needed
        for row in rows:
            row_width = max(
                (
                    text_width(value, SIZE, bold=column == "text")
                    for value, column in zip(row, columns)
                ),
                default=0,
            )
            if x > names and x + row_width > width:
                y += len(columns) * LINE + WRAP_GAP
                x = 0
            if x == 0:
                x = names
                for i, column in enumerate(columns):
                    parts.append(_text(column, 0, y + i * LINE, fill=style.line_color))
            for i, (value, column) in enumerate(zip(row, columns)):
                parts.append(_text(value, x, y + i * LINE, bold=column == "text"))
            right = max(right, x + row_width)
            x += row_width + GAP
        y += len(columns) * LINE + SENTENCE_GAP
    parts = [part for part in parts if part]
    return Drawing(parts, right, max(y - SENTENCE_GAP, 0))


def _vertical(rows: Cells, columns: list[str], style: Style) -> Drawing:
    wrapped = [[_wrap(value) for value in row] for row in rows]
    widths = [
        max(
            text_width(line, SIZE)
            for line in [column, *chain.from_iterable(row[i] for row in wrapped)]
        )
        for i, column in enumerate(columns)
    ]
    lefts = [sum(widths[:i]) + i * GAP for i in range(len(columns))]
    total = sum(widths) + GAP * max(len(columns) - 1, 0)

    parts = [_text(column, x, 0, fill=style.line_color) for column, x in zip(columns, lefts)]
    y = LINE + 4.0
    for row in wrapped:
        parts.append(
            f'<path d="M0 {y - 2:g}H{total:.1f}" stroke="{escape(style.line_color)}" '
            'stroke-opacity="0.35"/>'
        )
        for lines, x in zip(row, lefts):
            parts += [_text(line, x, y + i * LINE) for i, line in enumerate(lines)]
        y += max((len(lines) for lines in row), default=1) * LINE + 4
    return Drawing([part for part in parts if part], total, y)


def _wrap(value: str) -> list[str]:
    lines = [""]
    for word in value.split(" "):
        candidate = f"{lines[-1]} {word}".strip()
        if lines[-1] and text_width(candidate, SIZE) > MAX_CELL:
            lines.append(word)
        else:
            lines[-1] = candidate
    return lines


def _text(value: str, x: float, y: float, *, bold: bool = False, fill: str | None = None) -> str:
    if not value:
        return ""
    attributes = f'x="{x:.1f}" y="{y + SIZE:g}"'
    if has_known_width(value):  # makes other fonts fit the layout
        attributes += f' textLength="{text_width(value, SIZE, bold=bold):.1f}"'
    if bold:
        attributes += ' font-weight="bold"'
    if fill is not None:
        attributes += f' fill="{escape(fill)}"'
    return f"<text {attributes}>{escape(value)}</text>"
