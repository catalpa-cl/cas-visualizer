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
    - RelationVisualizer: relations between spans, e.g. coreference, as HTML, SVG or PNG
    - TableVisualizer: table of annotations or tokens, as HTML, SVG, PNG, CSV, JSON or LaTeX
    - DependencyVisualizer: dependency trees, as HTML, SVG, PNG, text or CoNLL-U
    - ConstituencyVisualizer: constituency trees, as HTML, SVG, PNG or bracket notation
    - HeatmapVisualizer: heatmap of annotation density, as HTML, SVG or PNG
"""

from importlib.metadata import PackageNotFoundError, version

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

try:
    __version__ = version("cas-visualizer")  # set in pyproject.toml
except PackageNotFoundError:  # source code without installation
    __version__ = "unknown"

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
