from __future__ import annotations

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
    rows = _assign_rows(view)
    parts = []
    for segment in split_segments(view):
        text = escape(view.text[segment.begin : segment.end]).replace("\n", "<br>")
        if not segment.active:
            parts.append(text)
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
            f'padding-bottom: {room}px; background: {", ".join(lines)}">'
            f'{"".join(labels)}{text}</span></span>'
        )
    return f'<div class="entities" style="line-height: 1.5">{"".join(parts)}</div>'


def _assign_rows(view: SpanView) -> dict[Span, int]:
    """Highest free row (0 = directly below the text) for each span, including its label."""
    free_from: list[float] = []  # per row, the position after its last span
    rows = {}
    # The width before the spans is added up, as measuring it from the start each time would be slow
    # for long texts. At size 1000 the widths are whole numbers, so there are no rounding errors.
    position, width = 0, 0.0
    for span in sorted(view.spans, key=lambda s: (s.begin, -s.end)):
        width += text_width(view.text[position : span.begin], 1000)
        position = span.begin
        begin = width * TEXT_SIZE / 1000
        end = begin + text_width(view.text[span.begin : span.end], TEXT_SIZE)
        if span.label:
            end = max(end, begin + text_width(span.label, LABEL_SIZE, bold=True) + 8)
        row = next((i for i, free in enumerate(free_from) if free <= begin), len(free_from))
        free_from[row : row + 1] = [end]
        rows[span] = row
    return rows
