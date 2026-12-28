"""
cas_visualizer: Visualize CAS (Common Annotation System) annotations.

A Python library for visualizing annotations from the Common Annotation System (CAS)
in various formats including Spacy-style HTML spans, dependency trees, tables, heatmaps, and DOCX.

Quick start:
    >>> from cas_visualizer import SpanVisualizer
    >>> view = SpanVisualizer(types=['my.NamedEntity']).build(cas)
    >>> view.save('spans.html')

Main visualizers:
    - SpanVisualizer: labeled spans in the text, as HTML or DOCX
    - TableVisualizer: CSV/HTML table of annotations
    - UdapiDependencyVisualizer: UDPipe/UDAPI dependency tree format
    - SpacyDependencyVisualizer: spaCy dependency tree HTML visualization
    - HeatmapVisualizer: HTML heatmap of annotation density
"""

from cas_visualizer._base import Visualizer, VisualizerException, TypeConfig
from cas_visualizer.span import Span, SpanView, SpanVisualizer
from cas_visualizer.table import TableVisualizer
from cas_visualizer.dependency import (
    UdapiDependencyVisualizer,
    SpacyDependencyVisualizer,
    DependencyVisualizerConfig,
    UdapiTreeConfig,
)
from cas_visualizer.heatmap import HeatmapVisualizer
from cas_visualizer.view import View

__version__ = "0.2.0"

__all__ = [
    "Visualizer",
    "VisualizerException",
    "TypeConfig",
    "Span",
    "SpanView",
    "SpanVisualizer",
    "View",
    "TableVisualizer",
    "UdapiDependencyVisualizer",
    "SpacyDependencyVisualizer",
    "DependencyVisualizerConfig",
    "UdapiTreeConfig",
    "HeatmapVisualizer",
]
