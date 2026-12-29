from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, cast

from cassis import Cas

from cas_visualizer._base import (
    DKPRO,
    AnnotationSelection,
    VisualizerException,
    overlapping_tokens,
    require_type,
    resolve_range,
)
from cas_visualizer.render.table_html import render_table_html
from cas_visualizer.render.table_pandas import (
    render_table_csv,
    render_table_json,
    render_table_latex,
)
from cas_visualizer.render.table_svg import render_table_png, render_table_svg
from cas_visualizer.view import View

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True)
class TableView(View):
    """
    A table of annotations or of tokens.

    The columns 'sentence', 'begin' and 'end' describe the position in the document. Horizontal
    drawings leave them out by default, and start a new block for each sentence.
    """

    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]

    def to_dataframe(self) -> pd.DataFrame:
        """The table as pandas DataFrame, e.g. for filtering or further analysis."""
        import pandas as pd

        df = pd.DataFrame(list(self.rows), columns=list(self.columns), dtype=object)
        # Columns with missing values stay as they are, otherwise pandas turns 1 into 1.0
        for i, column in enumerate(self.columns):
            if all(row[i] is not None for row in self.rows):
                df[column] = df[column].infer_objects()
        return df

    def to_html(
        self,
        *,
        horizontal: bool = False,
        title: str = "Annotations",
        page: bool = False,
        **options: Any,
    ) -> str:
        """Render as HTML table, see `render_table_html`."""
        return cast(
            str, self.render("html", horizontal=horizontal, title=title, page=page, **options)
        )

    def to_svg(self, *, horizontal: bool = False, **options: Any) -> str:
        """Render as SVG, see `render_table_svg`."""
        return cast(str, self.render("svg", horizontal=horizontal, **options))

    def to_png(self, *, horizontal: bool = False, scale: float = 2, **options: Any) -> bytes:
        """Render as PNG, see `render_table_png`."""
        return cast(bytes, self.render("png", horizontal=horizontal, scale=scale, **options))

    def to_csv(self, **options: Any) -> str:
        """Render as CSV, see `render_table_csv`."""
        return cast(str, self.render("csv", **options))

    def to_json(self, **options: Any) -> str:
        """Render as JSON, see `render_table_json`."""
        return cast(str, self.render("json", **options))

    def to_latex(self, **options: Any) -> str:
        """Render as LaTeX, see `render_table_latex`."""
        return cast(str, self.render("latex", **options))


TableView.register("html", render_table_html)
TableView.register("svg", render_table_svg)
TableView.register("png", render_table_png)
TableView.register("csv", render_table_csv)
TableView.register("json", render_table_json)
TableView.register("latex", render_table_latex)
TableView.register("tex", render_table_latex)  # file extension


class TableVisualizer(AnnotationSelection):
    """
    Lists annotations in a table.

    Parameters:
    - types: names of the annotation types to list; use add_type to also show a feature
    - level: what a row of the table is
      - 'annotation': columns text, type, feature, value, begin, end
      - 'token': columns sentence, text, one per annotation type, begin, end. The columns are named
        after the types; use the `label` of add_type for a different name.
    - sort: order annotations by position; otherwise, the types are listed one after the other
    - sentence_type, token_type: only used by level 'token'; sentences are optional
    - strict: raise if there is nothing to show, instead of returning a view without annotations
    """

    def __init__(
        self,
        types: Iterable[str] = (),
        *,
        level: str = "annotation",
        sort: bool = True,
        sentence_type: str = f"{DKPRO}.segmentation.type.Sentence",
        token_type: str = f"{DKPRO}.segmentation.type.Token",
        strict: bool = False,
    ):
        super().__init__()
        if level not in ("annotation", "token"):
            raise VisualizerException(f"level must be 'annotation' or 'token', not '{level}'")
        self._level = level
        self._sort = sort
        self._sentence_type = sentence_type
        self._token_type = token_type
        self._strict = strict
        for name in types:
            self.add_type(name)

    def build(self, cas: Cas, *, start: int = 0, end: int = -1) -> TableView:
        """
        Collect the configured annotations, or the tokens, that lie fully inside [start, end).

        With level 'token', a cell contains the feature value of the annotation that overlaps the
        token, or the name of its column if no feature is configured. Different values of several
        annotations are joined with commas.
        """
        start, end = resolve_range(cas, start, end)
        if self._level == "token":
            return self._build_tokens(cas, start, end)
        return self._build_annotations(cas, start, end)

    def _build_annotations(self, cas: Cas, start: int, end: int) -> TableView:
        rows: list[tuple[Any, ...]] = []
        for name, config in self.iter_type_configs():
            for fs in cas.select(name):
                if fs.begin < start or fs.end > end:
                    continue
                value = self._get_feature_value(fs, config.feature)
                # fs.type may be a subtype of the configured type
                rows.append(
                    (fs.get_covered_text(), fs.type.name, config.feature, value, fs.begin, fs.end)
                )
        if self._strict and not rows:
            self._raise_empty(start, end)
        if self._sort:
            rows.sort(key=lambda row: row[-2:])
        return TableView(("text", "type", "feature", "value", "begin", "end"), tuple(rows))

    def _build_tokens(self, cas: Cas, start: int, end: int) -> TableView:
        require_type(cas, self._token_type)
        text = cas.sofa_string or ""
        tokens = [
            t
            for t in cas.select(self._token_type)
            if t.begin >= start and t.end <= end and text[t.begin : t.end].strip()
        ]
        if self._strict and not tokens:
            raise VisualizerException(
                f"No tokens of type {self._token_type} in range [{start}, {end}]."
            )
        begins, ends = [t.begin for t in tokens], [t.end for t in tokens]

        sentences: list[int | None] = [None] * len(tokens)
        if cas.typesystem.contains_type(self._sentence_type):
            for number, sentence in enumerate(cas.select(self._sentence_type), start=1):
                for i in overlapping_tokens(begins, ends, sentence.begin, sentence.end):
                    sentences[i] = number

        names = self._column_names()
        layers = []
        for name, config in self.iter_type_configs():
            cells: list[list[Any]] = [[] for _ in tokens]
            for fs in cas.select(name):
                if config.feature is None:
                    value = names[name]
                else:
                    value = self._get_feature_value(fs, config.feature)
                for i in overlapping_tokens(begins, ends, fs.begin, fs.end):
                    if value is not None and value not in cells[i]:
                        cells[i].append(value)
            layers.append([_join(values) for values in cells])
        if self._strict and all(cell is None for layer in layers for cell in layer):
            self._raise_empty(start, end)

        return TableView(
            ("sentence", "text", *names.values(), "begin", "end"),
            tuple(zip(sentences, (text[b:e] for b, e in zip(begins, ends)), *layers, begins, ends)),
        )

    def _column_names(self) -> dict[str, str]:
        """Type -> its label, or the full type name if the label is ambiguous."""
        labels = {
            name: config.default_label or name.split(".")[-1]
            for name, config in self.iter_type_configs()
        }
        used = Counter([*labels.values(), "sentence", "text", "begin", "end"])
        return {name: label if used[label] == 1 else name for name, label in labels.items()}

    def _raise_empty(self, start: int, end: int) -> None:
        raise VisualizerException(
            f"No annotations of types {self.list_types()} in range [{start}, {end}]."
        )


def _join(values: list[Any]) -> Any:
    if len(values) > 1:
        return ", ".join(str(value) for value in values)
    return values[0] if values else None
