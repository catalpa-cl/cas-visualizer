from __future__ import annotations

from dataclasses import astuple, dataclass, fields
from typing import TYPE_CHECKING, Any, Iterable, cast

from cassis import Cas

from cas_visualizer._base import AnnotationSelection, VisualizerException, resolve_range
from cas_visualizer.render.table_pandas import (
    render_table_csv,
    render_table_html,
    render_table_json,
    render_table_latex,
)
from cas_visualizer.view import View

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True)
class TableRow:
    """An annotation; `type` is its full type name, `begin` and `end` are document offsets."""

    text: str
    type: str
    feature: str | None
    value: Any
    begin: int
    end: int


@dataclass(frozen=True)
class TableView(View):
    """A list of annotations."""

    rows: tuple[TableRow, ...]

    def to_dataframe(self) -> pd.DataFrame:
        """The rows as pandas DataFrame, e.g. for filtering or further analysis."""
        import pandas as pd

        columns = [field.name for field in fields(TableRow)]
        return pd.DataFrame.from_records([astuple(row) for row in self.rows], columns=columns)

    def to_html(self, *, title: str = "Annotations", page: bool = False, **options: Any) -> str:
        """Render as HTML table, see `render_table_html`."""
        return cast(str, self.render("html", title=title, page=page, **options))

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
TableView.register("csv", render_table_csv)
TableView.register("json", render_table_json)
TableView.register("latex", render_table_latex)
TableView.register("tex", render_table_latex)  # file extension


class TableVisualizer(AnnotationSelection):
    """
    Lists annotations in a table.

    Parameters:
    - types: names of the annotation types to list; use add_type to also show a feature
    - sort: order by position in the text; otherwise, the types are listed one after the other
    - strict: raise if there is nothing to show
    """

    def __init__(self, types: Iterable[str] = (), *, sort: bool = True, strict: bool = True):
        super().__init__()
        self._sort = sort
        self._strict = strict
        for name in types:
            self.add_type(name)

    def build(self, cas: Cas, *, start: int = 0, end: int = -1) -> TableView:
        """Collect the configured annotations that lie fully inside [start, end)."""
        start, end = resolve_range(cas, start, end)
        rows = []
        for name, config in self.iter_type_configs():
            for fs in cas.select(name):
                if fs.begin < start or fs.end > end:
                    continue
                value = self._get_feature_value(fs, config.feature)
                rows.append(
                    TableRow(
                        text=fs.get_covered_text(),
                        type=fs.type.name,  # may be a subtype of the configured type
                        feature=config.feature,
                        value=value,
                        begin=fs.begin,
                        end=fs.end,
                    )
                )

        if self._strict and not rows:
            raise VisualizerException(
                f"No annotations of types {self.list_types()} in range [{start}, {end}]."
            )
        if self._sort:
            rows.sort(key=lambda row: (row.begin, row.end))
        return TableView(tuple(rows))
