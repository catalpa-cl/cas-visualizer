from __future__ import annotations

from dataclasses import dataclass
from html import escape
from typing import TYPE_CHECKING

from cas_visualizer.render._text_width import text_width
from cas_visualizer.render.png import svg_to_png
from cas_visualizer.view import wrap_html_page

if TYPE_CHECKING:
    from cas_visualizer.dependency import DependencySentence, DependencyToken, DependencyView

# The first three have the same metrics, the others are fallbacks for PNG export on servers
DEFAULT_FONT = "Arial, Helvetica, Liberation Sans, DejaVu Sans, sans-serif"

WORD_SIZE = 13
SMALL_SIZE = 11  # tags and labels
MARGIN = 12  # around the drawing
WORD_PADDING = 7  # left and right of a word
LEVEL_HEIGHT = 26  # between arcs above each other
LINE_GAP = 7  # between arcs ending at the same word
CORNER = 8  # radius
ARROW = 4  # half the width of an arrowhead


@dataclass(frozen=True)
class Arc:
    """An arc from head to dependent (indices of tokens); level 1 is the lowest."""

    head: int
    dependent: int
    label: str
    level: int

    @property
    def left(self) -> int:
        return min(self.head, self.dependent)

    @property
    def right(self) -> int:
        return max(self.head, self.dependent)


@dataclass(frozen=True)
class Style:
    color: str
    line_color: str
    background: str
    font: str


@dataclass(frozen=True)
class Drawing:
    content: str
    width: float
    height: float


def render_dependency_svg(
    view: DependencyView,
    *,
    color: str = "#1f2328",
    line_color: str = "#6a737d",
    background: str = "#ffffff",
    font: str = DEFAULT_FONT,
) -> str:
    """
    Render as a single SVG with the sentences below each other.

    Hovering over a word shows its lemma, tags and morphology.

    - color: words and labels
    - line_color: arcs and tags
    - background: also behind the labels, so it should not be transparent
    - font: font families; spacing is computed for Arial
    """
    style = Style(color, line_color, background, font)
    return _svg([_draw(sentence, style) for sentence in view.sentences], style)


def render_dependency_html(
    view: DependencyView,
    *,
    color: str = "#1f2328",
    line_color: str = "#6a737d",
    background: str = "#ffffff",
    font: str = DEFAULT_FONT,
    page: bool = False,
) -> str:
    """
    Render as HTML with one SVG per sentence; wide sentences can be scrolled.

    - page: return a full HTML document instead of a fragment
    - other options: see `render_dependency_svg`
    """
    style = Style(color, line_color, background, font)
    fragment = "\n".join(
        f'<div style="overflow-x: auto; margin-bottom: 1em">{_svg([_draw(s, style)], style)}</div>'
        for s in view.sentences
    )
    return wrap_html_page(fragment, "Dependencies") if page else fragment


def render_dependency_png(
    view: DependencyView,
    *,
    color: str = "#1f2328",
    line_color: str = "#6a737d",
    background: str = "#ffffff",
    font: str = DEFAULT_FONT,
    scale: float = 2,
) -> bytes:
    """
    Render as a single PNG with the sentences below each other.

    - scale: pixels per SVG unit
    - other options: see `render_dependency_svg`
    """
    svg = render_dependency_svg(
        view, color=color, line_color=line_color, background=background, font=font
    )
    return svg_to_png(svg, background=background, scale=scale, font=font)


# ---------- layout ----------


def _arcs(sentence: DependencySentence) -> list[Arc]:
    """
    All arcs except those to the root, lowest first.

    Each arc is above all shorter arcs it shares a gap between words with. So neither nested nor
    crossing arcs are drawn on top of each other.
    """
    relations = [
        (token.head - 1, i, token.label or "")
        for i, token in enumerate(sentence.tokens)
        if token.head
    ]
    relations.sort(key=lambda r: (abs(r[0] - r[1]), min(r[0], r[1])))
    highest = [0] * len(sentence.tokens)  # level of the highest arc above the gap after a token
    arcs = []
    for head, dependent, label in relations:
        left, right = min(head, dependent), max(head, dependent)
        level = max(highest[left:right]) + 1
        highest[left:right] = [level] * (right - left)
        arcs.append(Arc(head, dependent, label, level))
    return sorted(arcs, key=lambda arc: arc.level)


def _line_offsets(
    tokens: tuple[DependencyToken, ...], arcs: list[Arc]
) -> list[dict[Arc | None, float]]:
    """
    For each token, the horizontal positions of the lines ending there, relative to its center.
    None stands for the line from the root.
    """
    offsets = []
    for i, token in enumerate(tokens):
        # Lower arcs further out, so that lines at the same word do not cross
        lines: list[Arc | None] = [arc for arc in arcs if arc.right == i]
        if token.head == 0:
            lines.append(None)
        lines += [arc for arc in reversed(arcs) if arc.left == i]
        middle = (len(lines) - 1) / 2
        offsets.append({line: (k - middle) * LINE_GAP for k, line in enumerate(lines)})
    return offsets


def _word_widths(
    tokens: tuple[DependencyToken, ...], arcs: list[Arc], offsets: list[dict[Arc | None, float]]
) -> list[float]:
    """Room for each token, such that words, tags, lines and labels fit."""
    widths = [
        max(
            text_width(token.text, WORD_SIZE, bold=True),
            text_width(_tag(token), SMALL_SIZE),
            len(lines) * LINE_GAP,
        )
        + 2 * WORD_PADDING
        for token, lines in zip(tokens, offsets)
    ]
    for arc in sorted(arcs, key=lambda arc: arc.right - arc.left):
        left, right = arc.left, arc.right
        needed = text_width(arc.label, SMALL_SIZE) + 2 * CORNER + 10
        length = (
            (widths[left] + widths[right]) / 2
            + sum(widths[left + 1 : right])
            + offsets[right][arc]
            - offsets[left][arc]
        )
        if length < needed:
            widths[left] += needed - length
            widths[right] += needed - length
    return widths


# ---------- drawing ----------


def _draw(sentence: DependencySentence, style: Style) -> Drawing:
    tokens = sentence.tokens
    arcs = _arcs(sentence)
    offsets = _line_offsets(tokens, arcs)

    centers = []
    x: float = MARGIN
    for width in _word_widths(tokens, arcs, offsets):
        centers.append(x + width / 2)
        x += width

    has_root = any(token.head == 0 for token in tokens)
    top = MARGIN + (18 if has_root else 0)
    bottom = top + max((arc.level for arc in arcs), default=0) * LEVEL_HEIGHT + 6

    lines, labels = [], []
    for arc in reversed(arcs):
        x1 = centers[arc.left] + offsets[arc.left][arc]
        x2 = centers[arc.right] + offsets[arc.right][arc]
        y = bottom - arc.level * LEVEL_HEIGHT
        lines.append(
            f"M{x1:.1f} {bottom}V{y + CORNER}q0 -{CORNER} {CORNER} -{CORNER}"
            f"H{x2 - CORNER:.1f}q{CORNER} 0 {CORNER} {CORNER}V{bottom}"
        )
        if arc.label:
            labels.append((arc.label, (x1 + x2) / 2, y))
    arrows = [centers[arc.dependent] + offsets[arc.dependent][arc] for arc in arcs]
    for i, token in enumerate(tokens):
        if token.head == 0:
            root_x = centers[i] + offsets[i][None]
            lines.append(f"M{root_x:.1f} {MARGIN}V{bottom}")
            labels.append((token.label or "root", root_x, MARGIN))
            arrows.append(root_x)

    heads = "".join(f"M{x:.1f} {bottom + 1}l-{ARROW} -7h{2 * ARROW}z" for x in arrows)
    parts = [
        f'<path d="{"".join(lines)}" fill="none" stroke="{escape(style.line_color)}" '
        'stroke-width="1.2"/>',
        f'<path d="{heads}" fill="{escape(style.line_color)}"/>',
    ]
    parts += [_label(text, center, y, style) for text, center, y in labels]
    parts += [_word(token, center, bottom, style) for token, center in zip(tokens, centers)]
    return Drawing("\n".join(parts), round(x + MARGIN, 1), bottom + 36 + MARGIN)


def _label(text: str, x: float, y: float, style: Style) -> str:
    width = text_width(text, SMALL_SIZE) + 6
    return (
        f'<rect x="{x - width / 2:.1f}" y="{y - 7}" width="{width:.1f}" height="14" '
        f'fill="{escape(style.background)}"/>'
        f'<text x="{x:.1f}" y="{y + 4}" font-size="{SMALL_SIZE}">{escape(text)}</text>'
    )


def _word(token: DependencyToken, x: float, y: float, style: Style) -> str:
    details = {"lemma": token.lemma, "upos": token.upos, "pos": token.pos, "morph": token.morph}
    tooltip = "\n".join([token.text, *(f"{k}: {v}" for k, v in details.items() if v)])
    return (
        f"<g><title>{escape(tooltip)}</title>"
        f'<text x="{x:.1f}" y="{y + 18}" font-size="{WORD_SIZE}" font-weight="bold">'
        f"{escape(token.text)}</text>"
        f'<text x="{x:.1f}" y="{y + 34}" font-size="{SMALL_SIZE}" '
        f'fill="{escape(style.line_color)}">{escape(_tag(token))}</text></g>'
    )


def _tag(token: DependencyToken) -> str:
    return token.upos or token.pos or ""


def _svg(drawings: list[Drawing], style: Style) -> str:
    parts = []
    y: float = 0
    for drawing in drawings:
        parts.append(f'<g transform="translate(0 {y})">\n{drawing.content}\n</g>')
        y += drawing.height
    width = max((drawing.width for drawing in drawings), default=0)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{y}" '
        f'viewBox="0 0 {width} {y}" font-family="{escape(style.font)}" '
        f'fill="{escape(style.color)}" text-anchor="middle">\n'
        f'<rect width="100%" height="100%" fill="{escape(style.background)}"/>\n'
        + "\n".join(parts)
        + "\n</svg>"
    )
