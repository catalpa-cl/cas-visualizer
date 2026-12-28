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

from cas_visualizer._base import Visualizer, VisualizerException, TypeConfig
from cas_visualizer.span import Span, SpanView, SpanVisualizer
from cas_visualizer.table import TableVisualizer
from cas_visualizer.dependency import (
    UdapiDependencyVisualizer,
    SpacyDependencyVisualizer,
    DependencyVisualizerConfig,
    DependencyFeatureConfig,
    UdapiTreeConfig,
)
from cas_visualizer.heatmap import HeatmapVisualizer
from cas_visualizer.view import View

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
    "DependencyFeatureConfig",
    "UdapiTreeConfig",
    "HeatmapVisualizer",
]
