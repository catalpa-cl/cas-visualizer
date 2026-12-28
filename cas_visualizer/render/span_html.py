from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING

from cas_visualizer.render._segments import (
    boundaries,
    check_style,
    require_no_overlap,
    split_segments,
)
from cas_visualizer.view import wrap_html_page

if TYPE_CHECKING:
    from cas_visualizer.span import SpanView

DEFAULT_COLOR = "#ddd"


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
            f'<span style="background: {escape(s.color or DEFAULT_COLOR)}; font-size: 0.8em; '
            "font-weight: bold; line-height: 1; border-radius: 0.35em; padding: 0.2em; "
            f'vertical-align: middle; margin-left: 0.4em">{escape(s.label)}</span>'
            for s in ending
            if s.label
        )
        parts.append(
            f'<mark class="entity" style="background: {color}; line-height: 1; '
            f"padding: 0.45em {right} 0.45em {left}; "
            f'border-radius: {left} {right} {right} {left}">{text}{labels}</mark>'
        )
    return f'<div class="entities" style="line-height: 2.5">{"".join(parts)}</div>'


def _underline(view: SpanView) -> str:
    """
    Delegates to displaCy, which assigns colors by (case-insensitive) label: spans that share a
    label also share a color here, even if they belong to different types.
    """
    from spacy.displacy import SpanRenderer

    # displaCy draws whole tokens, so cut at span boundaries and after whitespace
    points = sorted(
        set(boundaries(view)) | {i + 1 for i, char in enumerate(view.text) if char.isspace()}
    )
    tokens = [view.text[begin:end] for begin, end in zip(points, points[1:])]
    index = {offset: i for i, offset in enumerate(points)}

    spans = []
    colors = {}
    for span in view.spans:
        label = escape(span.label or "")  # displaCy escapes the text, but not the labels
        colors[label] = escape(span.color or DEFAULT_COLOR)
        spans.append(
            {"start_token": index[span.begin], "end_token": index[span.end], "label": label}
        )
    return str(SpanRenderer({"colors": colors}).render_spans(tokens, spans, None))
