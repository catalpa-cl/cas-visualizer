from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any, Callable, ClassVar

from cas_visualizer._base import VisualizerException

Renderer = Callable[..., "str | bytes"]


class View:
    """
    What is shown, independent of how it is drawn.

    Subclasses are plain data: no CAS, no backend objects, no styling. Each subclass has its own
    registry of renderers, i.e. functions `(view, **options) -> str | bytes`, one per format.
    Renderers for 'html' must accept a `page` option (wrap the fragment into a full document).
    """

    _renderers: ClassVar[dict[str, Renderer]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # Copy, so that registering on a subclass does not affect its parent
        cls._renderers = dict(cls._renderers)

    @classmethod
    def register(cls, output_format: str, renderer: Renderer) -> None:
        """Add (or replace) the renderer for a format."""
        cls._renderers[output_format.lower()] = renderer

    @classmethod
    def formats(cls) -> list[str]:
        """Formats this view can be rendered to."""
        return sorted(cls._renderers)

    def render(self, output_format: str, **options: Any) -> str | bytes:
        """Render to the given format: text formats return str, binary formats return bytes."""
        renderer = self._renderers.get(output_format.lower())
        if renderer is None:
            raise VisualizerException(
                f"{type(self).__name__} cannot be rendered as '{output_format}'. "
                f"Supported formats: {', '.join(self.formats())}"
            )
        return renderer(self, **options)

    def save(self, path: str | Path, output_format: str | None = None, **options: Any) -> Path:
        """
        Render to a file and return its path.

        The format is taken from the file extension unless given. HTML is saved as a full page
        by default, so that browsers pick up the encoding.
        """
        path = Path(path)
        fmt = (output_format or path.suffix.lstrip(".")).lower()
        if not fmt:
            raise VisualizerException(f"Cannot infer a format from '{path}'; pass output_format.")
        if fmt == "html":
            options.setdefault("page", True)
        data = self.render(fmt, **options)
        path.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
        return path

    def _repr_html_(self) -> str | None:
        """Display hook for Jupyter."""
        if "html" not in self._renderers:
            return None
        html = self.render("html")
        return html if isinstance(html, str) else None


def wrap_html_page(fragment: str, title: str) -> str:
    """Wrap an HTML fragment into a full UTF-8 document."""
    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        '<head>\n<meta charset="utf-8">\n'
        f"<title>{escape(title)}</title>\n</head>\n<body>\n"
        f"{fragment}\n"
        "</body>\n</html>"
    )
