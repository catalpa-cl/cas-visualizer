from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, cast

from cassis import Cas
from cassis.typesystem import FeatureStructure

from cas_visualizer._base import (
    DKPRO,
    AnnotationSelection,
    VisualizerException,
    require_type,
    resolve_range,
)
from cas_visualizer.render.relation_svg import (
    render_relation_html,
    render_relation_png,
    render_relation_svg,
)
from cas_visualizer.span import Span
from cas_visualizer.view import View

CHAIN_COLORS = (
    "lightgreen",
    "orange",
    "skyblue",
    "plum",
    "gold",
    "lightsalmon",
    "paleturquoise",
    "silver",
)
# The same for arcs, where light colors are hard to see
CHAIN_LINE_COLORS = (
    "forestgreen",
    "darkorange",
    "steelblue",
    "mediumorchid",
    "darkgoldenrod",
    "tomato",
    "lightseagreen",
    "dimgray",
)


@dataclass(frozen=True)
class Relation:
    """A connection between two spans, given by their positions in the list of spans."""

    source: int
    target: int
    label: str | None = None
    directed: bool = True
    color: str | None = None  # None: line_color of the drawing


@dataclass(frozen=True)
class RelationView(View):
    """A text with labeled spans and relations between them."""

    text: str
    spans: tuple[Span, ...]
    relations: tuple[Relation, ...]

    def to_html(self, *, page: bool = False, **options: Any) -> str:
        """Render as HTML, see `render_relation_html`."""
        return cast(str, self.render("html", page=page, **options))

    def to_svg(self, **options: Any) -> str:
        """Render as SVG, see `render_relation_svg`."""
        return cast(str, self.render("svg", **options))

    def to_png(self, *, scale: float = 2, **options: Any) -> bytes:
        """Render as PNG, see `render_relation_png`."""
        return cast(bytes, self.render("png", scale=scale, **options))


RelationView.register("html", render_relation_html)
RelationView.register("svg", render_relation_svg)
RelationView.register("png", render_relation_png)


@dataclass(frozen=True)
class _RelationConfig:
    source: str
    target: str
    feature: str | None


@dataclass(frozen=True)
class _ChainConfig:
    first: str
    next: str
    feature: str | None


class RelationVisualizer(AnnotationSelection):
    """
    Shows relations between annotations as arcs above the text.

    Use add_relation for annotations that point to a source and a target, add_chain for linked lists
    such as coreference chains, and add_type for the labels and colors of the connected annotations.
    Connected annotations are always shown, annotations of the configured types also if they are not
    part of a relation.

    Parameters:
    - types: names of annotation types to show
    - strict: raise if there are no relations, instead of returning a view without them
    """

    def __init__(self, types: Iterable[str] = (), *, strict: bool = False):
        super().__init__()
        self._strict = strict
        self._relations: dict[str, _RelationConfig] = {}
        self._chains: dict[str, _ChainConfig] = {}
        for name in types:
            self.add_type(name)

    def add_relation(
        self,
        name: str,
        feature: str | None = None,
        *,
        source: str = "source",
        target: str = "target",
    ) -> None:
        """
        Show the relations of a type.

        - name: name of the relation type
        - feature: feature to use as label
        - source, target: features that contain the connected annotations
        """
        self._relations[name] = _RelationConfig(source, target, feature)

    def add_chain(
        self,
        name: str = f"{DKPRO}.coref.type.CoreferenceChain",
        feature: str | None = None,
        *,
        first: str = "first",
        next: str = "next",
    ) -> None:
        """
        Show chains of annotations. The members of a chain share a color and a number, arrows point
        to the next member.

        - name: name of the type of the chains
        - feature: feature of the members to use as label of the arc to the next member
        - first: feature of the chain that contains its first member
        - next: feature of a member that contains the next one
        """
        self._chains[name] = _ChainConfig(first, next, feature)

    def build(self, cas: Cas, *, start: int = 0, end: int = -1) -> RelationView:
        """
        Collect the relations between annotations that lie fully inside [start, end).

        The view contains only the text of that range. If members of a chain are outside of the
        range, the remaining ones are connected to each other.
        """
        start, end = resolve_range(cas, start, end)
        if not self._relations and not self._chains:
            raise VisualizerException("No relations configured, use add_relation() or add_chain().")

        spans: list[Span] = []
        positions: dict[int, int] = {}  # id of an annotation -> position in spans

        def inside(fs: FeatureStructure) -> bool:
            if not hasattr(fs, "begin"):
                raise VisualizerException(f"Cannot connect {fs!r:.80}, it has no position.")
            return bool(fs.begin >= start and fs.end <= end)

        def add_span(fs: FeatureStructure, label: str | None, color: str | None) -> int:
            if id(fs) not in positions:
                positions[id(fs)] = len(spans)
                spans.append(Span(fs.begin - start, fs.end - start, label, color))
            return positions[id(fs)]

        for name in self.list_types():
            for fs in cas.select(name):
                if inside(fs):
                    label = self.resolve_label(fs, name)
                    add_span(fs, label, self.resolve_color(name, label))

        relations = []
        for name, relation in self._relations.items():
            require_type(cas, name, relation.source, relation.target)
            for fs in cas.select(name):
                ends = (fs[relation.source], fs[relation.target])
                if any(e is None or not inside(e) for e in ends):
                    continue
                source, target = (add_span(e, None, None) for e in ends)
                value = self._get_feature_value(fs, relation.feature)
                relations.append(Relation(source, target, _label(value)))

        chains = []
        for name, chain in self._chains.items():
            require_type(cas, name, chain.first)
            for fs in cas.select(name):
                members = [m for m in _members(fs[chain.first], chain.next) if inside(m)]
                if members:
                    chains.append((members, chain.feature))
        # Chains have no position, so their order in the CAS is arbitrary
        chains.sort(key=lambda item: (item[0][0].begin, item[0][0].end))
        for number, (members, feature) in enumerate(chains):
            color = CHAIN_COLORS[number % len(CHAIN_COLORS)]
            line_color = CHAIN_LINE_COLORS[number % len(CHAIN_COLORS)]
            indices = [add_span(m, str(number + 1), color) for m in members]
            for member, source, target in zip(members, indices, indices[1:]):
                value = self._get_feature_value(member, feature)
                relations.append(Relation(source, target, _label(value), color=line_color))

        if self._strict and not relations:
            names = [*self._relations, *self._chains]
            raise VisualizerException(f"No relations of types {names} in range [{start}, {end}].")
        text = cas.sofa_string or ""
        return RelationView(text[start:end], tuple(spans), tuple(relations))


def _label(value: Any) -> str | None:
    return None if value is None else str(value)


def _members(first: FeatureStructure | None, next_feature: str) -> list[FeatureStructure]:
    members: list[FeatureStructure] = []
    seen: set[int] = set()
    member = first
    while member is not None and id(member) not in seen:
        seen.add(id(member))
        members.append(member)
        if not hasattr(member, next_feature):
            raise VisualizerException(f"Type {member.type.name} has no feature '{next_feature}'.")
        member = member[next_feature]
    return members
