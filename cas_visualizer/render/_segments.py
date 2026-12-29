from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from cas_visualizer._base import VisualizerException

if TYPE_CHECKING:
    from cas_visualizer.relation import RelationView
    from cas_visualizer.span import Span, SpanView


@dataclass(frozen=True)
class Segment:
    """A stretch of text over which the set of active spans does not change."""

    begin: int
    end: int
    active: tuple[Span, ...]  # outermost first, so the last one is drawn on top


def boundaries(view: SpanView | RelationView) -> list[int]:
    """All offsets at which a span begins or ends, plus both ends of the text."""
    offsets = {0, len(view.text)}
    for span in view.spans:
        offsets.update((span.begin, span.end))
    return sorted(offsets)


def split_segments(view: SpanView | RelationView) -> list[Segment]:
    """
    Split the text at span boundaries. The segments cover the text exactly once, also when
    spans overlap.
    """
    pending = sorted(view.spans, key=lambda s: (s.begin, -s.end), reverse=True)
    points = boundaries(view)
    active: list[Span] = []
    segments = []
    for begin, end in zip(points, points[1:]):
        active = [s for s in active if s.end > begin]
        while pending and pending[-1].begin <= begin:
            span = pending.pop()
            if span.end > begin:
                active.append(span)
        segments.append(Segment(begin, end, tuple(active)))
    return segments


def require_no_overlap(segments: list[Segment]) -> None:
    if any(len(segment.active) > 1 for segment in segments):
        raise VisualizerException(
            "Highlighted annotations overlap. Choose a different set of annotations, "
            "use style='underline', or set allow_overlap=True."
        )


def check_style(style: str) -> None:
    if style not in ("highlight", "underline"):
        raise VisualizerException(f"Unknown style '{style}'. Use 'highlight' or 'underline'.")
