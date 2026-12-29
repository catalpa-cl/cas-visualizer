"""Putting several drawings into one SVG."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape


@dataclass(frozen=True)
class Style:
    color: str
    line_color: str
    background: str
    font: str


@dataclass(frozen=True)
class Drawing:
    content: str
    width: float
    height: float


def stack(drawings: list[Drawing], style: Style) -> str:
    """One SVG with the drawings below each other."""
    parts = []
    y: float = 0
    for drawing in drawings:
        parts.append(f'<g transform="translate(0 {y})">\n{drawing.content}\n</g>')
        y += drawing.height
    width = max((drawing.width for drawing in drawings), default=0)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{y}" '
        f'viewBox="0 0 {width} {y}" font-family="{escape(style.font)}" '
        f'fill="{escape(style.color)}" text-anchor="middle">\n'
        f'<rect width="100%" height="100%" fill="{escape(style.background)}"/>\n'
        + "\n".join(parts)
        + "\n</svg>"
    )


def scrollable(drawings: list[Drawing], style: Style) -> str:
    """An HTML fragment with one SVG per drawing; wide ones can be scrolled."""
    return "\n".join(
        f'<div style="overflow-x: auto; margin-bottom: 1em">{stack([drawing], style)}</div>'
        for drawing in drawings
    )
