from __future__ import annotations

from html import escape

from cas_visualizer._base import VisualizerException


def svg_to_png(
    svg: str, *, background: str = "#ffffff", scale: float = 1, font: str | None = None
) -> bytes:
    """
    Convert an SVG to PNG using resvg.

    - background: needed because resvg ignores CSS backgrounds
    - scale: pixels per SVG unit; use 2 or more for print
    - font: font family used by the SVG; raises if no text can be drawn with it
    """
    try:
        from resvg_py import svg_to_bytes
    except ImportError as e:
        raise VisualizerException(
            "PNG export needs resvg-py: pip install 'cas-visualizer[png]'"
        ) from e

    if scale <= 0:
        raise VisualizerException("scale must be > 0")
    if font is not None and not _can_draw_text(font):
        # resvg would silently leave out the text
        raise VisualizerException(
            f"Cannot draw text: neither the font '{font}' nor a substitute is installed. "
            "Install it (on Linux, Liberation Sans replaces Arial) or choose another font."
        )
    try:
        return bytes(svg_to_bytes(svg_string=svg, background=background, zoom=scale))
    except ValueError as e:
        raise VisualizerException(f"Cannot convert to PNG: {e}") from e


def _can_draw_text(font: str) -> bool:
    from resvg_py import svg_to_bytes

    def draw(text: str) -> bytes:
        return bytes(
            svg_to_bytes(
                svg_string='<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40">'
                f'<text x="5" y="30" style="font-family: {escape(font)}">{text}</text></svg>'
            )
        )

    return draw("x") != draw("")
