"""
Convenience re-export module for backwards compatibility.

Provides access to all visualizer classes without needing to know the internal module structure.
Users can import from this module or directly from cas_visualizer package.

Examples:
    From this module:
    >>> from cas_visualizer.visualizer import SpanVisualizer

    Or directly from package:
    >>> from cas_visualizer import SpanVisualizer
"""

from cas_visualizer._base import TypeConfig, VisualizerException
from cas_visualizer.constituency import ConstituencyNode, ConstituencyView, ConstituencyVisualizer
from cas_visualizer.dependency import (
    DependencySentence,
    DependencyToken,
    DependencyView,
    DependencyVisualizer,
)
from cas_visualizer.heatmap import HeatmapView, HeatmapVisualizer
from cas_visualizer.relation import Relation, RelationView, RelationVisualizer
from cas_visualizer.span import Span, SpanView, SpanVisualizer
from cas_visualizer.table import TableView, TableVisualizer
from cas_visualizer.view import View

__all__ = [
    "VisualizerException",
    "TypeConfig",
    "Relation",
    "RelationView",
    "RelationVisualizer",
    "Span",
    "SpanView",
    "SpanVisualizer",
    "View",
    "TableView",
    "TableVisualizer",
    "ConstituencyNode",
    "ConstituencyView",
    "ConstituencyVisualizer",
    "DependencySentence",
    "DependencyToken",
    "DependencyView",
    "DependencyVisualizer",
    "HeatmapView",
    "HeatmapVisualizer",
]
