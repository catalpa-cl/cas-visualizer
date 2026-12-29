from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import accumulate
from typing import Any, Iterable, cast

from cassis import Cas
from cassis.typesystem import FeatureStructure

from cas_visualizer._base import (
    DKPRO,
    AnnotationSelection,
    VisualizerException,
    require_type,
    resolve_range,
)
from cas_visualizer.render.heatmap_svg import (
    render_heatmap_html,
    render_heatmap_png,
    render_heatmap_svg,
)
from cas_visualizer.view import View


@dataclass(frozen=True)
class HeatmapView(View):
    """Rows of tokens, each given as the number of annotations overlapping it."""

    rows: tuple[tuple[int, ...], ...]

    def to_svg(self, **options: Any) -> str:
        """Render as SVG, see `render_heatmap_svg` for the options."""
        return cast(str, self.render("svg", **options))

    def to_html(self, *, title: str = "Heat map", page: bool = False, **options: Any) -> str:
        """Render as HTML with a heading, see `render_heatmap_svg` for the options."""
        return cast(str, self.render("html", title=title, page=page, **options))

    def to_png(self, *, scale: float = 1, **options: Any) -> bytes:
        """Render as PNG, see `render_heatmap_svg` for the options."""
        return cast(bytes, self.render("png", scale=scale, **options))


HeatmapView.register("svg", render_heatmap_svg)
HeatmapView.register("html", render_heatmap_html)
HeatmapView.register("png", render_heatmap_png)


class HeatmapVisualizer(AnnotationSelection):
    """
    Shows where in the document annotations occur, one cell per token. The defaults fit DKPro Core.

    Parameters:
    - types: names of the annotation types to count
    - row_mode: 'sentence' (one row per sentence) or 'flat' (a new row after `max_cols` tokens)
    - max_cols: tokens per row, only used by row_mode 'flat'
    - sentence_type: only used by row_mode 'sentence'
    - strict: raise if there is nothing to show
    """

    def __init__(
        self,
        types: Iterable[str] = (),
        *,
        row_mode: str = "sentence",
        max_cols: int = 40,
        sentence_type: str = f"{DKPRO}.segmentation.type.Sentence",
        token_type: str = f"{DKPRO}.segmentation.type.Token",
        strict: bool = True,
    ):
        super().__init__()
        if row_mode not in ("sentence", "flat"):
            raise VisualizerException(f"row_mode must be 'sentence' or 'flat', not '{row_mode}'")
        if max_cols <= 0:
            raise VisualizerException("max_cols must be > 0")
        self._row_mode = row_mode
        self._max_cols = max_cols
        self._sentence_type = sentence_type
        self._token_type = token_type
        self._strict = strict
        for name in types:
            self.add_type(name)

    def build(self, cas: Cas, *, start: int = 0, end: int = -1) -> HeatmapView:
        """
        Count the configured annotations for each token that lies fully inside [start, end).

        With row_mode 'sentence', only sentences fully inside the range are shown. Annotations
        count for every token they overlap, even if they reach beyond the sentence or the range.
        """
        start, end = resolve_range(cas, start, end)
        if not self.list_types():
            raise VisualizerException("No annotation types configured, use add_type().")

        require_type(cas, self._token_type)
        tokens = [t for t in cas.select(self._token_type) if t.begin >= start and t.end <= end]
        counts = self._count_overlaps(cas, tokens, start, end)

        if self._row_mode == "flat":
            rows = [
                tuple(counts[i : i + self._max_cols]) for i in range(0, len(counts), self._max_cols)
            ]
        else:
            require_type(cas, self._sentence_type)
            by_offsets = {(t.begin, t.end): count for t, count in zip(tokens, counts)}
            rows = [
                tuple(
                    by_offsets[t.begin, t.end] for t in cas.select_covered(self._token_type, sent)
                )
                for sent in cas.select(self._sentence_type)
                if sent.begin >= start and sent.end <= end
            ]

        if self._strict:
            where = f"in range [{start}, {end}]"
            if not rows and self._row_mode == "sentence":
                raise VisualizerException(f"No sentences of type {self._sentence_type} {where}.")
            if not any(rows):
                raise VisualizerException(f"No tokens of type {self._token_type} {where}.")
            if not any(count for row in rows for count in row):
                raise VisualizerException(f"No annotations of types {self.list_types()} {where}.")
        return HeatmapView(tuple(rows))

    def _count_overlaps(
        self, cas: Cas, tokens: list[FeatureStructure], start: int, end: int
    ) -> list[int]:
        """For each token, count the configured annotations overlapping it within [start, end)."""
        begins = [t.begin for t in tokens]
        ends = [t.end for t in tokens]
        diff = [0] * (len(tokens) + 1)
        for type_name in self.list_types():
            for fs in cas.select(type_name):
                fb = max(fs.begin, start)
                fe = min(fs.end, end)
                if fb >= fe:
                    continue
                first = bisect_right(ends, fb)
                last_excl = bisect_left(begins, fe)
                if first < last_excl:
                    diff[first] += 1
                    diff[last_excl] -= 1
        return list(accumulate(diff[:-1]))
