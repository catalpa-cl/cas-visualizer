from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, cast

from cassis import Cas

from cas_visualizer._base import AnnotationSelection, VisualizerException
from cas_visualizer.render.span_docx import render_span_docx
from cas_visualizer.render.span_html import render_span_html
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

    def to_docx(self, *, style: str = "highlight", allow_overlap: bool = False) -> bytes:
        """Render as a Word document, see `render_span_docx`."""
        return cast(bytes, self.render("docx", style=style, allow_overlap=allow_overlap))


SpanView.register("html", render_span_html)
SpanView.register("docx", render_span_docx)


class SpanVisualizer(AnnotationSelection):
    """
    Shows annotations as labeled spans in the text.

    Parameters:
    - types: names of the annotation types to show; use add_type / add_feature for more control
    - strict: raise if there is nothing to show
    """

    def __init__(self, types: Iterable[str] = (), *, strict: bool = True):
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
        if end == -1:
            end = len(text)
        if not 0 <= start <= end <= len(text):
            raise VisualizerException(
                f"Invalid range [{start}, {end}] for document length {len(text)}."
            )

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
