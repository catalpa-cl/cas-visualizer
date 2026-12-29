from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from cas_visualizer.render.png import svg_to_png
from cas_visualizer.view import wrap_html_page

if TYPE_CHECKING:
    from cas_visualizer.dependency import DependencySentence, DependencyView


def render_dependency_html(
    view: DependencyView, *, options: dict[str, Any] | None = None, page: bool = False
) -> str:
    """
    Render as HTML with one SVG per sentence, using displaCy.

    - options: displaCy options, e.g. {'compact': True, 'distance': 100}
    - page: return a full HTML document instead of a fragment
    """
    drawings = [svg for svg, _, _ in _draw(view, options)]
    fragment = "\n".join(f'<div style="overflow-x: auto">{svg}</div>' for svg in drawings)
    return wrap_html_page(fragment, "Dependencies") if page else fragment


def render_dependency_svg(view: DependencyView, *, options: dict[str, Any] | None = None) -> str:
    """
    Render as a single SVG with the sentences below each other, using displaCy.

    - options: displaCy options, e.g. {'compact': True, 'distance': 100}
    """
    drawings = _draw(view, options)
    if len(drawings) == 1:
        return drawings[0][0]

    parts = []
    y = 0.0
    for svg, _, height in drawings:
        parts.append(svg.replace("<svg ", f'<svg y="{y}" ', 1))
        y += height
    width = max((width for _, width, _ in drawings), default=0)
    background = escape(str((options or {}).get("bg", "#ffffff")))
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{y}" '
        f'style="background: {background}">\n{"".join(parts)}</svg>'
    )


def render_dependency_png(
    view: DependencyView, *, options: dict[str, Any] | None = None, scale: float = 1
) -> bytes:
    """
    Render as a single PNG with the sentences below each other, using displaCy.

    - options: displaCy options, e.g. {'compact': True, 'distance': 100}
    - scale: pixels per SVG unit; use 2 or more for print
    """
    options = options or {}
    return svg_to_png(
        render_dependency_svg(view, options=options),
        background=options.get("bg", "#ffffff"),
        scale=scale,
        font=options.get("font", "Arial"),
    )


def _draw(view: DependencyView, options: dict[str, Any] | None) -> list[tuple[str, float, float]]:
    """SVG, width and height for each sentence."""
    from spacy.displacy import DependencyRenderer

    renderer = DependencyRenderer(options or {})
    prefix = uuid4().hex  # ids must be unique if several drawings end up on the same page
    drawings = []
    for i, sentence in enumerate(view.sentences):
        svg = renderer.render_svg(f"{prefix}-{i}", _words(sentence), _arcs(sentence))
        drawings.append((svg.strip(), renderer.width, renderer.height))
    return drawings


# displaCy escapes the words, but neither tags nor labels


def _words(sentence: DependencySentence) -> list[dict[str, str]]:
    return [{"text": t.text, "tag": escape(t.upos or t.pos or "")} for t in sentence.tokens]


def _arcs(sentence: DependencySentence) -> list[dict[str, Any]]:
    arcs = []
    for i, token in enumerate(sentence.tokens):
        if not token.head:
            continue
        head = token.head - 1
        arcs.append(
            {
                "start": min(i, head),
                "end": max(i, head),
                "label": escape(token.label or ""),
                "dir": "right" if head < i else "left",
            }
        )
    return arcs
