from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from itertools import cycle
from typing import Any, ItemsView, Iterator

from cassis import Cas
from cassis.typesystem import FeatureStructure


class VisualizerException(Exception):
    """
    Domain-specific error for visualizer configuration and rendering.

    Raised when:
    - configuration is invalid (unknown type/feature, illegal span type),
    - no content can be rendered in strict mode,
    - requested output format is unsupported,
    - spec cannot be produced (e.g., misaligned annotation boundaries).
    """

    pass


# ---------- Helpers for build() ----------

DKPRO = "de.tudarmstadt.ukp.dkpro.core.api"


def resolve_range(cas: Cas, start: int, end: int) -> tuple[int, int]:
    """Check a character range; end = -1 means end of document."""
    length = len(cas.sofa_string or "")
    if end == -1:
        end = length
    if not 0 <= start <= end <= length:
        raise VisualizerException(f"Invalid range [{start}, {end}] for document length {length}.")
    return start, end


def require_type(cas: Cas, type_name: str, *features: str) -> None:
    """Raise if the type system lacks the type or one of its features."""
    if not cas.typesystem.contains_type(type_name):
        raise VisualizerException(f"Type {type_name} does not exist in the type system.")
    available = sorted(f.name for f in cas.typesystem.get_type(type_name).all_features)
    for feature in features:
        if feature not in available:
            raise VisualizerException(
                f"Type {type_name} has no feature '{feature}'. Available: {', '.join(available)}"
            )


def overlapping_tokens(begins: list[int], ends: list[int], begin: int, end: int) -> range:
    """Indices of the tokens (given by sorted offsets) that overlap the span [begin, end)."""
    if begin >= end:
        return range(0)
    return range(bisect_right(ends, begin), bisect_left(begins, end))


# ---------- Type configuration ----------


@dataclass
class TypeConfig:
    """
    Per-type configuration used by visualizers.

    Fields:
    - name: fully qualified CAS type name (e.g., "my.types.NamedEntity")
    - feature: feature name to use for labels (e.g., "value"); if None, no label
    - default_color: fallback color for this type
    - default_label: fallback label if feature value is missing
    - value_labels: raw feature value -> display label mapping
    - label_colors: display label -> color mapping
    """

    name: str
    feature: str | None = None
    default_color: str | None = None
    default_label: str | None = None
    value_labels: dict[Any, str] = field(default_factory=dict)
    label_colors: dict[str, str] = field(default_factory=dict)

    def label_for_value(self, value: Any) -> str | None:
        """
        Resolve a display label:
        - use value_labels mapping if present,
        - else str(value) if value is not None,
        - else fallback to default_label.
        """
        mapped = self.value_labels.get(value)
        if mapped is not None:
            return mapped
        if value is not None:
            return str(value)
        return self.default_label

    def color_for_label(self, label: str | None) -> str | None:
        """
        Resolve a color:
        - use label_colors[label] if present,
        - else fallback to default_color.
        """
        if label is None:
            return self.default_color
        return self.label_colors.get(label, self.default_color)


# ---------- Annotation selection ----------


class AnnotationSelection:
    """
    Which annotation types to show, and with which labels and colors.
    """

    def __init__(self) -> None:
        # Registered type configs keyed by full type path
        self._type_configs: dict[str, TypeConfig] = {}

        # Default color iterator (cycled, never exhausted)
        color_list = [
            "lightgreen",
            "orangered",
            "orange",
            "plum",
            "palegreen",
            "mediumseagreen",
            "steelblue",
            "skyblue",
            "navajowhite",
            "mediumpurple",
            "rosybrown",
            "silver",
            "gray",
            "paleturquoise",
        ]
        self._default_colors: Iterator[str] = cycle(color_list)

    # ----- Configuration API -----

    def add_type(
        self,
        name: str,
        feature: str | None = None,
        color: str | None = None,
        label: str | None = None,
    ) -> None:
        """
        Register or update a type configuration.

        Parameters:
        - name: fully qualified CAS type name
        - feature: feature to use for labels (optional)
        - color: default color (optional; if omitted, a new default is assigned)
        - label: default label (optional; if omitted, last path segment is used)
        """
        if not name:
            raise VisualizerException("type path cannot be empty")

        cfg = self._type_configs.get(name)
        if cfg is None:
            cfg = TypeConfig(name=name)
            self._type_configs[name] = cfg

        if feature is not None:
            # Optional: validate against TypeSystem (expensive if repeated)
            # ts_type = self._ts.get_type(name)
            # if feature not in {f.name for f in ts_type.features}:
            #     raise VisualizerException(f'Unknown feature "{feature}" for type "{name}"')
            cfg.feature = feature

        if color is not None:
            cfg.default_color = color
        elif cfg.default_color is None:
            cfg.default_color = next(self._default_colors)

        cfg.default_label = (
            label if label is not None else (cfg.default_label or name.split(".")[-1])
        )

    def add_feature(
        self,
        name: str,
        feature: str,
        value: Any,
        color: str | None = None,
        label: str | None = None,
    ) -> None:
        """
        Map a specific feature value to a display label and color.

        Parameters:
        - name: CAS type name to configure
        - feature: feature on the type (stored on the type config)
        - value: raw feature value to map
        - color: optional color for the display label (default: the next free color)
        - label: optional display label (defaults to str(value))
        """
        if not name:
            raise VisualizerException("type name cannot be empty")

        cfg = self._type_configs.get(name)
        if cfg is None:
            cfg = TypeConfig(name=name)
            self._type_configs[name] = cfg

        if not feature:
            raise VisualizerException(f"a feature for type {name} must be specified")
        cfg.feature = feature

        if value is None:
            raise VisualizerException(f"a value for feature {feature} must be specified")

        eff_label = label if label is not None else str(value)
        cfg.value_labels[value] = eff_label

        if color is not None:
            cfg.label_colors[eff_label] = color
        elif eff_label not in cfg.label_colors:
            cfg.label_colors[eff_label] = next(self._default_colors)

        if cfg.default_color is None:
            cfg.default_color = next(self._default_colors)

    def remove_type(self, type_path: str) -> None:
        """Remove a type configuration and all associated mappings."""
        if not type_path:
            raise VisualizerException("type path cannot be empty")
        self._type_configs.pop(type_path, None)

    def clear_types(self) -> None:
        """Remove all type configurations."""
        self._type_configs.clear()

    # ----- Resolvers / Helpers -----

    def list_types(self) -> list[str]:
        """List configured type names (in insertion order)."""
        return list(self._type_configs.keys())

    def iter_type_configs(self) -> ItemsView[str, TypeConfig]:
        """Iterate over (type_name, TypeConfig) pairs."""
        return self._type_configs.items()

    def get_type_feature(self, type_name: str) -> str | None:
        """Return the configured feature name for a type (or None)."""
        cfg = self._type_configs.get(type_name)
        return cfg.feature if cfg else None

    def resolve_label(self, fs: FeatureStructure, type_name: str) -> str | None:
        """Compute a display label for a feature structure of the given type."""
        cfg = self._type_configs.get(type_name)
        if cfg is None:
            return None
        value = self._get_feature_value(fs, cfg.feature)
        return cfg.label_for_value(value)

    def resolve_color(self, type_name: str, label: str | None) -> str | None:
        """Compute a display color for the given type and label."""
        cfg = self._type_configs.get(type_name)
        if cfg is None:
            return None
        return cfg.color_for_label(label)

    def _get_feature_value(self, fs: FeatureStructure, feature_name: str | None) -> Any:
        """Get a feature value; paths like 'a.b' follow references. Raises on missing features."""
        if feature_name is None:
            return None
        # fs.get() would return None for misspelled features
        value = fs
        for name in feature_name.split("."):
            if value is None:
                return None
            if not hasattr(value, name):
                raise VisualizerException(f"Feature '{name}' not found on type '{value.type.name}'")
            value = getattr(value, name)
        return value
