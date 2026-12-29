from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from cas_visualizer.view import wrap_html_page

if TYPE_CHECKING:
    from cas_visualizer.table import TableView


def render_table_html(
    view: TableView, *, title: str = "Annotations", page: bool = False, **options: Any
) -> str:
    """
    Render as HTML table.

    - title: title of the page
    - page: return a full HTML document instead of a fragment
    - options: see `pandas.DataFrame.to_html`
    """
    fragment = cast(str, view.to_dataframe().to_html(**{"index": False, **options}))
    return wrap_html_page(fragment, title) if page else fragment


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
