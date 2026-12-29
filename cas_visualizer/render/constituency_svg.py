from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING

from cas_visualizer.render._drawing import Drawing, Style, scrollable, stack
from cas_visualizer.render._text_width import DEFAULT_FONT, text_width
from cas_visualizer.render.png import svg_to_png
from cas_visualizer.view import wrap_html_page

if TYPE_CHECKING:
    from cas_visualizer.constituency import ConstituencyNode, ConstituencyView

SIZE = 13  # of words and labels
TAG_SIZE = 11
MARGIN = 12  # around the drawing
GAP = 14  # between words
LEVEL_HEIGHT = 36
CORNER = 6  # radius


def render_constituency_svg(
    view: ConstituencyView,
    *,
    color: str = "#1f2328",
    line_color: str = "#6a737d",
    background: str = "#ffffff",
    font: str = DEFAULT_FONT,
) -> str:
    """
    Render as a single SVG with the trees below each other. The words of a tree are on one line.

    - color: words and labels
    - line_color: lines and part-of-speech tags
    - background: of the drawing
    - font: font families; spacing is computed for Arial
    """
    style = Style(color, line_color, background, font)
    return stack([_draw(tree, style) for tree in view.trees], style)


def render_constituency_html(
    view: ConstituencyView,
    *,
    color: str = "#1f2328",
    line_color: str = "#6a737d",
    background: str = "#ffffff",
    font: str = DEFAULT_FONT,
    page: bool = False,
) -> str:
    """
    Render as HTML with one SVG per tree; wide trees can be scrolled.

    - page: return a full HTML document instead of a fragment
    - other options: see `render_constituency_svg`
    """
    style = Style(color, line_color, background, font)
    fragment = scrollable([_draw(tree, style) for tree in view.trees], style)
    return wrap_html_page(fragment, "Constituents") if page else fragment


def render_constituency_png(
    view: ConstituencyView,
    *,
    color: str = "#1f2328",
    line_color: str = "#6a737d",
    background: str = "#ffffff",
    font: str = DEFAULT_FONT,
    scale: float = 2,
) -> bytes:
    """
    Render as a single PNG with the trees below each other.

    - scale: pixels per SVG unit
    - other options: see `render_constituency_svg`
    """
    svg = render_constituency_svg(
        view, color=color, line_color=line_color, background=background, font=font
    )
    return svg_to_png(svg, background=background, scale=scale, font=font)


def _draw(tree: ConstituencyNode, style: Style) -> Drawing:
    bottom = MARGIN + _depth(tree) * LEVEL_HEIGHT  # top of the tags
    lines: list[str] = []
    labels: list[str] = []

    def place(node: ConstituencyNode, left: float, level: int) -> float:
        """Draw the node and everything below it; returns its horizontal center."""
        width = _width(node)
        if not node.children:
            x = left + width / 2
            labels.append(_text(node.label, x, bottom + 11, TAG_SIZE, fill=style.line_color))
            labels.append(_text(node.word or "", x, bottom + 28, SIZE, bold=True))
            return x

        child_left = left + (width - sum(_width(child) for child in node.children)) / 2
        centers = []
        for child in node.children:
            centers.append(place(child, child_left, level + 1))
            child_left += _width(child)

        half = _label_width(node) / 2
        x = min(max((centers[0] + centers[-1]) / 2, left + half), left + width - half)
        top = MARGIN + level * LEVEL_HEIGHT
        labels.append(_text(node.label, x, top + 12, SIZE))
        bar = top + 17 + CORNER
        for child, center in zip(node.children, centers):
            end = MARGIN + (level + 1) * LEVEL_HEIGHT - 1 if child.children else bottom - 1
            if not child.children and not child.label:
                end = bottom + 14  # down to the word
            lines.append(_line(x, top + 17, center, bar, end))
        return x

    place(tree, MARGIN, 0)
    content = "\n".join(
        [
            f'<path d="{"".join(lines)}" fill="none" stroke="{escape(style.line_color)}" '
            'stroke-width="1.2"/>',
            *(label for label in labels if label),
        ]
    )
    return Drawing(content, round(_width(tree) + 2 * MARGIN, 1), bottom + 32 + MARGIN)


def _line(x: float, top: float, child_x: float, bar: float, end: float) -> str:
    """From a node down to the bar, along it, and down to a child."""
    distance = child_x - x
    if abs(distance) < 0.5:
        return f"M{x:.1f} {top}V{end}"
    corner = min(CORNER, abs(distance))
    step = corner if distance > 0 else -corner
    return f"M{x:.1f} {top}V{bar}H{child_x - step:.1f}q{step:.1f} 0 {step:.1f} {corner:.1f}V{end}"


def _depth(node: ConstituencyNode) -> int:
    return 1 + max(_depth(child) for child in node.children) if node.children else 0


def _label_width(node: ConstituencyNode) -> float:
    if node.children:
        return text_width(node.label, SIZE) + GAP
    return max(text_width(node.label, TAG_SIZE), text_width(node.word or "", SIZE, bold=True)) + GAP


def _width(node: ConstituencyNode) -> float:
    return max(_label_width(node), sum(_width(child) for child in node.children))


def _text(
    text: str, x: float, y: float, size: float, *, bold: bool = False, fill: str | None = None
) -> str:
    if not text:
        return ""
    weight = ' font-weight="bold"' if bold else ""
    color = f' fill="{escape(fill)}"' if fill is not None else ""
    return f'<text x="{x:.1f}" y="{y}" font-size="{size}"{weight}{color}>{escape(text)}</text>'
