"""What the HTML and SVG drawings of tables have in common."""

from __future__ import annotations

from itertools import groupby
from typing import TYPE_CHECKING, Any, Sequence

from cas_visualizer._base import VisualizerException

if TYPE_CHECKING:
    from cas_visualizer.table import TableView

POSITION_COLUMNS = ("sentence", "begin", "end")

Cells = list[list[str]]


def select_columns(view: TableView, columns: Sequence[str] | None, horizontal: bool) -> list[str]:
    """The columns to draw; horizontal drawings show the position by their layout."""
    if columns is None:
        return [c for c in view.columns if not horizontal or c not in POSITION_COLUMNS]
    unknown = [c for c in columns if c not in view.columns]
    if unknown:
        raise VisualizerException(
            f"Unknown columns: {', '.join(unknown)}. Available: {', '.join(view.columns)}"
        )
    return list(columns)


def cells(view: TableView, columns: list[str]) -> Cells:
    """The rows as text; whitespace is normalized, missing values are empty."""
    indices = [view.columns.index(column) for column in columns]
    return [[_text(row[i]) for i in indices] for row in view.rows]


def sentences(view: TableView, columns: list[str]) -> list[Cells]:
    """The rows as text, grouped by sentence if there is such a column."""
    rows = cells(view, columns)
    if "sentence" not in view.columns:
        return [rows] if rows else []
    i = view.columns.index("sentence")
    groups = groupby(zip(view.rows, rows), key=lambda pair: pair[0][i])
    return [[row for _, row in group] for _, group in groups]


def _text(value: Any) -> str:
    return "" if value is None else " ".join(str(value).split())
