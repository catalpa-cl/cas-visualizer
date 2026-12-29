"""
cas_visualizer: Visualize CAS (Common Annotation System) annotations.

A Python library for visualizing annotations from the Common Annotation System (CAS)
in various formats including labeled spans, dependency trees, tables, heatmaps, and DOCX.

Quick start:
    >>> from cas_visualizer import SpanVisualizer
    >>> view = SpanVisualizer(types=['my.NamedEntity']).build(cas)
    >>> view.save('spans.html')

Main visualizers:
    - SpanVisualizer: labeled spans in the text, as HTML, SVG, PNG or DOCX
    - TableVisualizer: table of annotations, as HTML, CSV, JSON or LaTeX
    - DependencyVisualizer: dependency trees, as HTML, SVG, PNG, text or CoNLL-U
    - HeatmapVisualizer: heatmap of annotation density, as HTML, SVG or PNG
"""

from cas_visualizer._base import TypeConfig, VisualizerException
from cas_visualizer.dependency import (
    DependencySentence,
    DependencyToken,
    DependencyView,
    DependencyVisualizer,
)
from cas_visualizer.heatmap import HeatmapView, HeatmapVisualizer
from cas_visualizer.span import Span, SpanView, SpanVisualizer
from cas_visualizer.table import TableRow, TableView, TableVisualizer
from cas_visualizer.view import View

__version__ = "0.2.0"

__all__ = [
    "VisualizerException",
    "TypeConfig",
    "Span",
    "SpanView",
    "SpanVisualizer",
    "View",
    "TableRow",
    "TableView",
    "TableVisualizer",
    "DependencySentence",
    "DependencyToken",
    "DependencyView",
    "DependencyVisualizer",
    "HeatmapView",
    "HeatmapVisualizer",
]
