from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING, Any, Sequence, cast

from cas_visualizer._base import VisualizerException
from cas_visualizer.render._table_layout import select_columns, sentences
from cas_visualizer.view import wrap_html_page

if TYPE_CHECKING:
    from cas_visualizer.table import TableView


def render_table_html(
    view: TableView,
    *,
    horizontal: bool = False,
    columns: Sequence[str] | None = None,
    title: str = "Annotations",
    page: bool = False,
    **options: Any,
) -> str:
    """
    Render as HTML table.

    - horizontal: swap rows and columns, with one table per sentence; wide ones can be scrolled
    - columns: names of the columns to show, in this order
    - title: title of the page
    - page: return a full HTML document instead of a fragment
    - options: see `pandas.DataFrame.to_html`, not available with `horizontal`
    """
    selected = select_columns(view, columns, horizontal)
    if horizontal:
        if options:
            raise VisualizerException(f"Not available with horizontal: {', '.join(options)}")
        fragment = _horizontal(view, selected)
    else:
        df = view.to_dataframe()[selected]
        df = df.astype(object).where(df.notna(), "")  # instead of None or NaN
        fragment = cast(str, df.to_html(**{"index": False, **options}))
    return wrap_html_page(fragment, title) if page else fragment


def _horizontal(view: TableView, columns: list[str]) -> str:
    tables = []
    for rows in sentences(view, columns):
        lines = []
        for i, column in enumerate(columns):
            weight = "bold" if column == "text" else "normal"
            style = (
                f"padding: 1px 8px; text-align: left; white-space: nowrap; font-weight: {weight}"
            )
            values = "".join(f'<td style="{style}">{escape(row[i])}</td>' for row in rows)
            head = f'<th style="{style}; font-weight: normal; color: #6a737d">{escape(column)}</th>'
            lines.append(f"<tr>{head}{values}</tr>")
        tables.append(
            '<div style="overflow-x: auto; margin-bottom: 1em">\n'
            '<table style="border-collapse: collapse">\n' + "\n".join(lines) + "\n</table></div>"
        )
    return "\n".join(tables)
