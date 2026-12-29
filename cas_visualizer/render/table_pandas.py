from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from cas_visualizer.table import TableView


def render_table_csv(view: TableView, **options: Any) -> str:
    """Render as CSV, see `pandas.DataFrame.to_csv` for the options."""
    defaults = {"index": False, "lineterminator": "\n"}
    return cast(str, view.to_dataframe().to_csv(**{**defaults, **options}))


def render_table_json(view: TableView, **options: Any) -> str:
    """Render as JSON list of rows, see `pandas.DataFrame.to_json` for the options."""
    return cast(str, view.to_dataframe().to_json(**{"orient": "records", **options}))


def render_table_latex(view: TableView, **options: Any) -> str:
    """Render as LaTeX tabular, see `pandas.DataFrame.to_latex` for the options."""
    defaults = {"index": False, "escape": True}
    return cast(str, view.to_dataframe().to_latex(**{**defaults, **options}))
