from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, cast

from cassis import Cas

from cas_visualizer._base import AnnotationSelection, VisualizerException, resolve_range
from cas_visualizer.render.span_docx import render_span_docx
from cas_visualizer.render.span_html import render_span_html
from cas_visualizer.render.span_svg import render_span_png, render_span_svg
from cas_visualizer.view import View


@dataclass(frozen=True)
class Span:
    """A labeled stretch of text; offsets refer to the text of the view."""

    begin: int
    end: int
    label: str | None = None
    color: str | None = None


@dataclass(frozen=True)
class SpanView(View):
    """A text with labeled, possibly overlapping spans."""

    text: str
    spans: tuple[Span, ...]

    def to_html(
        self, *, style: str = "underline", allow_overlap: bool = False, page: bool = False
    ) -> str:
        """Render as HTML, see `render_span_html`."""
        return cast(str, self.render("html", style=style, allow_overlap=allow_overlap, page=page))

    def to_svg(
        self, *, style: str = "underline", allow_overlap: bool = False, **options: Any
    ) -> str:
        """Render as SVG, see `render_span_svg`."""
        return cast(str, self.render("svg", style=style, allow_overlap=allow_overlap, **options))

    def to_png(
        self,
        *,
        style: str = "underline",
        allow_overlap: bool = False,
        scale: float = 2,
        **options: Any,
    ) -> bytes:
        """Render as PNG, see `render_span_png`."""
        return cast(
            bytes,
            self.render("png", style=style, allow_overlap=allow_overlap, scale=scale, **options),
        )

    def to_docx(self, *, style: str = "highlight", allow_overlap: bool = False) -> bytes:
        """Render as a Word document, see `render_span_docx`."""
        return cast(bytes, self.render("docx", style=style, allow_overlap=allow_overlap))


SpanView.register("html", render_span_html)
SpanView.register("svg", render_span_svg)
SpanView.register("png", render_span_png)
SpanView.register("docx", render_span_docx)


class SpanVisualizer(AnnotationSelection):
    """
    Shows annotations as labeled spans in the text.

    Parameters:
    - types: names of the annotation types to show; use add_type / add_feature for more control
    - strict: raise if there is nothing to show, instead of returning a view without annotations
    """

    def __init__(self, types: Iterable[str] = (), *, strict: bool = False):
        super().__init__()
        self._strict = strict
        for name in types:
            self.add_type(name)

    def build(self, cas: Cas, *, start: int = 0, end: int = -1) -> SpanView:
        """
        Collect the configured annotations that lie fully inside [start, end).

        The view contains only the text of that range (end = -1 means end of document), and its
        span offsets are relative to `start`.
        """
        text = cas.sofa_string or ""
        start, end = resolve_range(cas, start, end)

        spans = []
        for name in self.list_types():
            for fs in cas.select(name):
                if fs.begin < start or fs.end > end:
                    continue
                label = self.resolve_label(fs, name)
                color = self.resolve_color(name, label)
                spans.append(Span(fs.begin - start, fs.end - start, label, color))

        if self._strict and not spans:
            raise VisualizerException(
                f"No annotations of types {self.list_types()} in range [{start}, {end}]."
            )
        spans.sort(key=lambda s: (s.begin, s.end))
        return SpanView(text[start:end], tuple(spans))
