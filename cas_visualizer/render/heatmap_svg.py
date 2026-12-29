from __future__ import annotations

import re
from html import escape
from itertools import groupby
from typing import TYPE_CHECKING, Any

from cas_visualizer._base import VisualizerException
from cas_visualizer.render.png import svg_to_png
from cas_visualizer.view import wrap_html_page

if TYPE_CHECKING:
    from cas_visualizer.heatmap import HeatmapView


def render_heatmap_svg(
    view: HeatmapView,
    *,
    mode: str = "binary",
    color: str = "#FF4500",
    unannotated: str | None = None,
    background: str = "#FFFFFF",
    ann_alpha_max: float = 0.9,
    unann_alpha: float = 0.25,
    cell_px: int = 2,
    width_px: int | None = None,
) -> str:
    """
    Render as SVG with one square per token.

    - mode: 'binary' (annotated or not) or 'density' (opacity grows with the number of annotations)
    - color: annotated tokens
    - unannotated: other tokens; defaults to the complement of `color`, which must then be #RRGGBB
    - background: behind the tokens and after the end of short rows
    - ann_alpha_max: opacity of annotated tokens (in density mode, of those with most annotations)
    - unann_alpha: opacity of the other tokens
    - cell_px: size of a square
    - width_px: maximum width; squares get smaller if needed, but not below 1 pixel
    """
    if mode not in ("binary", "density"):
        raise VisualizerException(f"mode must be 'binary' or 'density', not '{mode}'")
    for name, alpha in (("ann_alpha_max", ann_alpha_max), ("unann_alpha", unann_alpha)):
        if not 0 < alpha <= 1:
            raise VisualizerException(f"{name} must be in (0, 1]")
    if cell_px <= 0:
        raise VisualizerException("cell_px must be > 0")
    if width_px is not None and width_px <= 0:
        raise VisualizerException("width_px must be > 0")
    if unannotated is None:
        unannotated = _complement(color)

    cols = max((len(row) for row in view.rows), default=0)
    size = cell_px
    if width_px is not None and cols:
        size = min(cell_px, max(width_px // cols, 1))
    # Without tokens, an image of size 0 would be invalid
    width, height = max(cols, 1) * size, max(len(view.rows), 1) * size

    # One path per look, made of horizontal bars: compact, and no seams between neighbours
    top = max((count for row in view.rows for count in row), default=0)
    bars: dict[tuple[str, float], list[str]] = {}
    for y, row in enumerate(view.rows):
        x = 0
        for count, group in groupby(min(count, 1) if mode == "binary" else count for count in row):
            length = len(list(group))
            if count == 0:
                look = (unannotated, unann_alpha)
            elif mode == "binary":
                look = (color, ann_alpha_max)
            else:
                alpha = 0.1 + (ann_alpha_max - 0.1) * count / top
                look = (color, round(min(ann_alpha_max, alpha), 3))
            bars.setdefault(look, []).append(
                f"M{x * size} {y * size}h{length * size}v{size}h-{length * size}z"
            )
            x += length

    paths = "\n".join(
        f'<path fill="{escape(fill)}" fill-opacity="{alpha}" d="{"".join(parts)}"/>'
        for (fill, alpha), parts in bars.items()
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" shape-rendering="crispEdges">\n'
        f'<rect width="100%" height="100%" fill="{escape(background)}"/>\n'
        f"{paths}\n</svg>"
    )


def render_heatmap_html(
    view: HeatmapView, *, title: str = "Heat map", page: bool = False, **options: Any
) -> str:
    """
    Render as HTML: the SVG with a heading.

    - title: heading, and title of the page
    - page: return a full HTML document instead of a fragment
    - options: see `render_heatmap_svg`
    """
    fragment = (
        '<div style="display: inline-block; border: 1px solid #ccc; padding: 6px; '
        'background: #f9f9f9; color: #000">\n'
        '<div style="font: bold 14px/1.4 system-ui, sans-serif; margin-bottom: 4px">'
        f"{escape(title)}</div>\n"
        f"{render_heatmap_svg(view, **options)}\n</div>"
    )
    return wrap_html_page(fragment, title) if page else fragment


def render_heatmap_png(view: HeatmapView, *, scale: float = 1, **options: Any) -> bytes:
    """
    Render as PNG.

    - scale: pixels per SVG unit
    - options: see `render_heatmap_svg`
    """
    return svg_to_png(render_heatmap_svg(view, **options), scale=scale)


def _complement(color: str) -> str:
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
        raise VisualizerException(
            f"Cannot compute the complement of '{color}': use #RRGGBB or pass `unannotated`."
        )
    return f"#{0xFFFFFF - int(color[1:], 16):06X}"
