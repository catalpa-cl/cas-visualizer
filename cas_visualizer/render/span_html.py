from __future__ import annotations

from dataclasses import dataclass
from html import escape
from typing import TYPE_CHECKING

from cas_visualizer.render._colors import text_color
from cas_visualizer.render._segments import check_style, require_no_overlap, split_segments
from cas_visualizer.render._text_width import text_width
from cas_visualizer.view import wrap_html_page

if TYPE_CHECKING:
    from cas_visualizer.span import Span, SpanView

DEFAULT_COLOR = "#ddd"

# Underline style, in pixels
ROW_HEIGHT = 16  # line and label of a span
LABEL_SIZE = 9
TEXT_SIZE = 16  # assumed, to estimate where labels would collide
MAX_GAP = 32  # additional space between words, so that a long label fits below a short word
TOLERANCE = 0.01  # for rounding errors, as spans often begin exactly where another one ends


def render_span_html(
    view: SpanView,
    *,
    style: str = "underline",
    allow_overlap: bool = False,
    page: bool = False,
) -> str:
    """
    Render spans as HTML.

    - style: 'underline' stacks overlapping spans below the text, 'highlight' colors the text
    - allow_overlap: with 'highlight', draw overlapping spans instead of raising; the innermost
      span determines the color
    - page: return a full HTML document instead of a fragment
    """
    check_style(style)
    if style == "highlight":
        fragment = _highlight(view, allow_overlap)
    else:
        fragment = _underline(view)
    return wrap_html_page(fragment, "Spans") if page else fragment


def _highlight(view: SpanView, allow_overlap: bool) -> str:
    segments = split_segments(view)
    if not allow_overlap:
        require_no_overlap(segments)

    parts = []
    for segment in segments:
        text = escape(view.text[segment.begin : segment.end]).replace("\n", "<br>")
        if not segment.active:
            parts.append(text)
            continue

        # Only the outer edges of a span get spacing, so that split spans stay connected
        starts = any(s.begin == segment.begin for s in segment.active)
        ending = [s for s in reversed(segment.active) if s.end == segment.end]
        color = escape(segment.active[-1].color or DEFAULT_COLOR)
        left, right = ("0.35em" if starts else "0"), ("0.35em" if ending else "0")
        labels = "".join(
            f'<span style="background: {escape(s.color or DEFAULT_COLOR)}; '
            f"color: {text_color(s.color or DEFAULT_COLOR)}; font-size: 0.8em; "
            "font-weight: bold; line-height: 1; border-radius: 0.35em; padding: 0.2em; "
            f'vertical-align: middle; margin-left: 0.4em">{escape(s.label)}</span>'
            for s in ending
            if s.label
        )
        parts.append(
            f'<mark class="entity" style="background: {color}; '
            f"color: {text_color(segment.active[-1].color or DEFAULT_COLOR)}; line-height: 1; "
            f"padding: 0.45em {right} 0.45em {left}; "
            f'border-radius: {left} {right} {right} {left}">{text}{labels}</mark>'
        )
    return f'<div class="entities" style="line-height: 2.5">{"".join(parts)}</div>'


def _underline(view: SpanView) -> str:
    """
    One line per span below the text, with the label under its beginning.

    Everything is inline, so that the text wraps as usual. Lines of text only get as much extra
    space as the spans on them need.
    """
    rows, gaps = _assign_rows(view)
    parts = []
    for segment in split_segments(view):
        gap = f"padding-right: {gaps[segment.end]:.1f}px" if segment.end in gaps else ""
        text = escape(view.text[segment.begin : segment.end]).replace("\n", "<br>")
        if not segment.active:
            parts.append(f'<span style="{gap}">{text}</span>' if gap else text)
            continue

        lines, labels = [], []
        for span in segment.active:
            color = escape(span.color or DEFAULT_COLOR)
            top = f"1.25em + {rows[span] * ROW_HEIGHT}px"
            lines.append(f"linear-gradient({color}, {color}) 0 calc({top}) / 100% 3px no-repeat")
            if span.label and span.begin == segment.begin:
                labels.append(
                    # Two elements, because em refers to the font size of the text
                    f'<span style="position: absolute; left: 0; top: calc({top})">'
                    f'<span style="display: block; background: {color}; '
                    f"color: {text_color(span.color or DEFAULT_COLOR)}; "
                    f"font: bold {LABEL_SIZE}px/11px Arial, sans-serif; padding: 3px 3px 0; "
                    "border-radius: 0 0 3px 3px; white-space: nowrap; user-select: none"
                    f'">{escape(span.label)}</span></span>'
                )
        # The outer element makes room below the text, the inner one moves the text back up
        room = (max(rows[span] for span in segment.active) + 1) * ROW_HEIGHT + 6
        parts.append(
            f'<span style="line-height: calc(1.2em + {room}px); vertical-align: -{room / 2}px">'
            f'<span style="position: relative; line-height: 1.2; vertical-align: {room / 2}px; '
            f'padding-bottom: {room}px; {gap + "; " if gap else ""}background: {", ".join(lines)}">'
            f'{"".join(labels)}{text}</span></span>'
        )
    return f'<div class="entities" style="line-height: 1.5">{"".join(parts)}</div>'


@dataclass
class _Row:
    """How far the spans in a row reach so far."""

    begin: int  # of the last span, as position in the text
    line_end: float
    label_end: float


def _assign_rows(view: SpanView) -> tuple[dict[Span, int], dict[int, float]]:
    """
    Highest free row (0 = directly below the text) for each span, including its label.

    If only a label is in the way, the space before the span is made wider instead of using the next
    row. Also returns these gaps: the additional width, by the position after the space.
    """
    used: list[_Row] = []
    rows: dict[Span, int] = {}
    gaps: dict[int, float] = {}
    # The width before the spans is added up, as measuring it from the start each time would be slow
    # for long texts. At size 1000 the widths are whole numbers, so there are no rounding errors.
    position, width, all_gaps = 0, 0.0, 0.0
    for span in sorted(view.spans, key=lambda s: (s.begin, -s.end)):
        width += text_width(view.text[position : span.begin], 1000)
        position = span.begin
        begin = width * TEXT_SIZE / 1000 + all_gaps
        after_space = view.text[max(span.begin - 1, 0) : span.begin] == " "

        row, gap = len(used), 0.0
        for i, other in enumerate(used):
            missing = max(other.line_end, other.label_end) - begin
            if missing <= TOLERANCE:
                row = i
                break
            if after_space and other.line_end <= begin + TOLERANCE and missing <= MAX_GAP:
                row, gap = i, missing
                break
        if gap:
            gaps[span.begin] = gaps.get(span.begin, 0) + gap
            all_gaps += gap
            for other in used:
                if other.line_end > begin + TOLERANCE:  # its span contains the gap
                    other.line_end += gap
                if other.begin == span.begin:  # its label moves together with this span
                    other.label_end += gap
            begin += gap

        end = begin + text_width(view.text[span.begin : span.end], TEXT_SIZE)
        label_end = begin
        if span.label:
            label_end += text_width(span.label, LABEL_SIZE, bold=True) + 8
        used[row : row + 1] = [_Row(span.begin, end, label_end)]
        rows[span] = row
    return rows, gaps
