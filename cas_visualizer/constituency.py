from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, cast

from cassis import Cas
from cassis.typesystem import FeatureStructure

from cas_visualizer._base import DKPRO, VisualizerException, require_type, resolve_range
from cas_visualizer.render.constituency_svg import (
    render_constituency_html,
    render_constituency_png,
    render_constituency_svg,
)
from cas_visualizer.render.constituency_text import BRACKETS, render_constituency_text
from cas_visualizer.view import View


@dataclass(frozen=True)
class ConstituencyNode:
    """
    Either a constituent with children, or a word. The label of a word is its part-of-speech tag,
    which may be empty.
    """

    label: str
    children: tuple[ConstituencyNode, ...] = ()
    word: str | None = None


@dataclass(frozen=True)
class ConstituencyView(View):
    """Constituency (phrase structure) trees, usually one per sentence."""

    trees: tuple[ConstituencyNode, ...]

    @classmethod
    def from_brackets(cls, text: str) -> ConstituencyView:
        """Read one or more trees in bracket notation, e.g. '(S (NP (PRP I)) (VP (VBD slept)))'."""
        return cls(tuple(_parse_brackets(text)))

    def to_html(self, *, page: bool = False, **options: Any) -> str:
        """Render as HTML, see `render_constituency_html`."""
        return cast(str, self.render("html", page=page, **options))

    def to_svg(self, **options: Any) -> str:
        """Render as a single SVG, see `render_constituency_svg`."""
        return cast(str, self.render("svg", **options))

    def to_png(self, *, scale: float = 2, **options: Any) -> bytes:
        """Render as a single PNG, see `render_constituency_png`."""
        return cast(bytes, self.render("png", scale=scale, **options))

    def to_text(self, *, indent: int | None = 2) -> str:
        """Render in bracket notation, see `render_constituency_text`."""
        return cast(str, self.render("txt", indent=indent))


ConstituencyView.register("html", render_constituency_html)
ConstituencyView.register("svg", render_constituency_svg)
ConstituencyView.register("png", render_constituency_png)
ConstituencyView.register("txt", render_constituency_text)


class ConstituencyVisualizer:
    """
    Shows constituency trees. The defaults fit DKPro Core.

    Parameters:
    - constituent_type: constituents with the DKPro features `children`, `constituentType` and
      `syntacticFunction`; children without `children` are words
    - pos_type, pos_feature: optional part-of-speech tags of the words, matched by offsets
    - bracket_type, bracket_feature: read the trees from annotations that contain them in bracket
      notation instead, e.g. PennTree of DKPro Core
    - strict: raise if there is nothing to show
    """

    def __init__(
        self,
        constituent_type: str = f"{DKPRO}.syntax.type.constituent.Constituent",
        *,
        pos_type: str | None = f"{DKPRO}.lexmorph.type.pos.POS",
        pos_feature: str = "PosValue",
        bracket_type: str | None = None,
        bracket_feature: str = "PennTree",
        strict: bool = True,
    ):
        self._constituent_type = constituent_type
        self._pos_type = pos_type
        self._pos_feature = pos_feature
        self._bracket_type = bracket_type
        self._bracket_feature = bracket_feature
        self._strict = strict

    def build(self, cas: Cas, *, start: int = 0, end: int = -1) -> ConstituencyView:
        """Collect the trees that lie fully inside [start, end)."""
        start, end = resolve_range(cas, start, end)
        if self._bracket_type is not None:
            source = self._bracket_type
            trees = self._from_brackets(cas, source, start, end)
        else:
            source = self._constituent_type
            trees = self._from_constituents(cas, start, end)
        if self._strict and not trees:
            raise VisualizerException(f"No trees of type {source} in range [{start}, {end}].")
        return ConstituencyView(tuple(trees))

    def _from_brackets(
        self, cas: Cas, type_name: str, start: int, end: int
    ) -> list[ConstituencyNode]:
        require_type(cas, type_name, self._bracket_feature)
        trees = []
        for fs in cas.select(type_name):
            if fs.begin >= start and fs.end <= end:
                trees += _parse_brackets(fs[self._bracket_feature] or "")
        return trees

    def _from_constituents(self, cas: Cas, start: int, end: int) -> list[ConstituencyNode]:
        require_type(cas, self._constituent_type, "children", "constituentType")
        tags: dict[tuple[int, int], str] = {}
        if self._pos_type is not None and cas.typesystem.contains_type(self._pos_type):
            require_type(cas, self._pos_type, self._pos_feature)
            for pos in cas.select(self._pos_type):
                tags.setdefault((pos.begin, pos.end), pos[self._pos_feature] or "")

        constituents = cas.select(self._constituent_type)
        embedded = {id(child) for fs in constituents for child in _children(fs)}
        visited: set[int] = set()

        def convert(fs: FeatureStructure) -> ConstituencyNode:
            if id(fs) in visited:
                raise VisualizerException(
                    f"Constituent at [{fs.begin}, {fs.end}] is not in a tree."
                )
            visited.add(id(fs))
            children = tuple(convert(child) for child in _children(fs))
            if not children:
                return ConstituencyNode(
                    tags.get((fs.begin, fs.end), ""), word=fs.get_covered_text()
                )
            label = fs.constituentType or fs.type.name.split(".")[-1]
            function = fs["syntacticFunction"]
            return ConstituencyNode(f"{label}-{function}" if function else label, children)

        roots = [
            fs
            for fs in constituents
            if id(fs) not in embedded and _children(fs) and fs.begin >= start and fs.end <= end
        ]
        return [convert(root) for root in roots]


def _children(fs: FeatureStructure) -> list[FeatureStructure]:
    children = fs["children"]
    if children is None:
        return []
    return [child for child in children.elements or [] if child is not None]


# ---------- bracket notation ----------

# A tag and a word; the word may be an unescaped bracket, as in "(TRUNC ()"
_WORD = re.compile(r"\(\s*([^\s()]+)\s+([^\s()]+|[()])\s*\)")
_OPEN = re.compile(r"\(\s*([^\s()]*)")
_BARE_WORD = re.compile(r"[^\s()]+")


def _parse_brackets(text: str) -> list[ConstituencyNode]:
    root: list[ConstituencyNode] = []
    open_nodes: list[tuple[str, list[ConstituencyNode]]] = [("", root)]
    position = 0
    while position < len(text):
        siblings = open_nodes[-1][1]
        if text[position].isspace():
            position += 1
        elif match := _WORD.match(text, position):
            tag = "" if match[1] == "_" else _unescape(match[1])
            siblings.append(ConstituencyNode(tag, word=_unescape(match[2])))
            position = match.end()
        elif match := _OPEN.match(text, position):
            open_nodes.append((_unescape(match[1]), []))
            position = match.end()
        elif text[position] == ")":
            label, children = open_nodes.pop()
            if not open_nodes or not children:
                raise _bracket_error(text, position)
            open_nodes[-1][1].append(ConstituencyNode(label, tuple(children)))
            position += 1
        else:  # a word without a tag
            match = _BARE_WORD.match(text, position)
            if match is None or len(open_nodes) == 1:
                raise _bracket_error(text, position)
            siblings.append(ConstituencyNode("", word=_unescape(match[0])))
            position = match.end()
    if len(open_nodes) > 1:
        raise VisualizerException(f"Missing closing bracket in tree: {text.strip()[:60]!r}")
    return root


def _bracket_error(text: str, position: int) -> VisualizerException:
    context = text[max(position - 20, 0) : position + 20]
    return VisualizerException(f"Invalid tree at position {position}, near {context!r}")


def _unescape(text: str) -> str:
    for bracket, escaped in BRACKETS.items():
        text = text.replace(escaped, bracket)
    return text
