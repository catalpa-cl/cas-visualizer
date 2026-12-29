from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

from cassis import Cas
from cassis.typesystem import FeatureStructure

from cas_visualizer._base import VisualizerException
from cas_visualizer.render.dependency_conllu import render_dependency_conllu
from cas_visualizer.render.dependency_displacy import (
    render_dependency_html,
    render_dependency_svg,
)
from cas_visualizer.render.dependency_text import render_dependency_text
from cas_visualizer.view import View

DKPRO = "de.tudarmstadt.ukp.dkpro.core.api"

Offsets = tuple[int, int]


@dataclass(frozen=True)
class DependencyToken:
    """
    A token and its relation to its head.

    `head` follows CoNLL-U: the 1-based position of the head within the sentence, 0 for the root,
    None if the token has no dependency annotation. `begin` and `end` are document offsets.
    """

    text: str
    begin: int
    end: int
    head: int | None = None
    label: str | None = None
    lemma: str | None = None
    upos: str | None = None
    pos: str | None = None
    morph: str | None = None


@dataclass(frozen=True)
class DependencySentence:
    text: str
    tokens: tuple[DependencyToken, ...]


@dataclass(frozen=True)
class DependencyView(View):
    """Dependency trees, one per sentence."""

    sentences: tuple[DependencySentence, ...]

    def to_html(self, *, options: dict[str, Any] | None = None, page: bool = False) -> str:
        """Render as HTML, see `render_dependency_html`."""
        return cast(str, self.render("html", options=options, page=page))

    def to_svg(self, *, options: dict[str, Any] | None = None) -> str:
        """Render as a single SVG, see `render_dependency_svg`."""
        return cast(str, self.render("svg", options=options))

    def to_text(
        self,
        *,
        attributes: str | None = None,
        layout: str = "align",
        indent: int = 2,
        color: bool = False,
    ) -> str:
        """Render as plain text trees, see `render_dependency_text`."""
        return cast(
            str,
            self.render("txt", attributes=attributes, layout=layout, indent=indent, color=color),
        )

    def to_conllu(self) -> str:
        """Render in CoNLL-U format, see `render_dependency_conllu`."""
        return cast(str, self.render("conllu"))


DependencyView.register("html", render_dependency_html)
DependencyView.register("svg", render_dependency_svg)
DependencyView.register("txt", render_dependency_text)
DependencyView.register("conllu", render_dependency_conllu)


class DependencyVisualizer:
    """
    Shows the dependency tree of each sentence. The defaults fit DKPro Core.

    Parameters:
    - dep_type: dependency annotations; their governor and dependent are matched to tokens
    - sentence_type, token_type: units of the trees, required
    - lemma_type, pos_type, morph_type: optional information, matched to tokens by offsets. Pass
      None to leave it out. Defaults that are missing in the type system are ignored.
    - upos_type: annotations with universal POS tags. If None, the `coarseValue` of the POS
      annotation is used.
    - governor_feature, dependent_feature, label_feature: features of dep_type
    - pos_feature: feature of pos_type and upos_type
    - strict: raise if there is nothing to show or if a sentence is not a tree
    """

    def __init__(
        self,
        dep_type: str = f"{DKPRO}.syntax.type.dependency.Dependency",
        *,
        sentence_type: str = f"{DKPRO}.segmentation.type.Sentence",
        token_type: str = f"{DKPRO}.segmentation.type.Token",
        lemma_type: str | None = f"{DKPRO}.segmentation.type.Lemma",
        pos_type: str | None = f"{DKPRO}.lexmorph.type.pos.POS",
        upos_type: str | None = None,
        morph_type: str | None = f"{DKPRO}.lexmorph.type.morph.MorphologicalFeatures",
        governor_feature: str = "Governor",
        dependent_feature: str = "Dependent",
        label_feature: str = "DependencyType",
        pos_feature: str = "PosValue",
        strict: bool = True,
    ):
        self._dep_type = dep_type
        self._sentence_type = sentence_type
        self._token_type = token_type
        self._lemma_type = lemma_type
        self._pos_type = pos_type
        self._upos_type = upos_type
        self._morph_type = morph_type
        self._governor_feature = governor_feature
        self._dependent_feature = dependent_feature
        self._label_feature = label_feature
        self._pos_feature = pos_feature
        self._strict = strict

    def build(self, cas: Cas, *, start: int = 0, end: int = -1) -> DependencyView:
        """Collect the trees of all sentences that lie fully inside [start, end)."""
        text = cas.sofa_string or ""
        if end == -1:
            end = len(text)
        if not 0 <= start <= end <= len(text):
            raise VisualizerException(
                f"Invalid range [{start}, {end}] for document length {len(text)}."
            )

        relations = self._relations(cas)
        lemmas = self._values(cas, self._lemma_type, "value")
        pos = self._values(cas, self._pos_type, self._pos_feature)
        if self._upos_type is not None:
            upos = self._values(cas, self._upos_type, self._pos_feature)
        else:
            upos = self._values(cas, self._pos_type, "coarseValue", required=False)
        morph = self._values(cas, self._morph_type, "value")

        self._require_type(cas, self._sentence_type)
        self._require_type(cas, self._token_type)
        sentences = []
        for sentence in cas.select(self._sentence_type):
            if sentence.begin < start or sentence.end > end:
                continue
            spans = [
                (token.begin, token.end)
                for token in cas.select_covered(self._token_type, sentence)
                if text[token.begin : token.end].strip()
            ]
            positions = {span: i for i, span in enumerate(spans, start=1)}
            tokens = []
            for span in spans:
                head, label = self._head(span, relations, positions)
                tokens.append(
                    DependencyToken(
                        text=text[span[0] : span[1]],
                        begin=span[0],
                        end=span[1],
                        head=head,
                        label=label,
                        lemma=lemmas.get(span),
                        upos=upos.get(span),
                        pos=pos.get(span),
                        morph=morph.get(span),
                    )
                )
            sentences.append(DependencySentence(text[sentence.begin : sentence.end], tuple(tokens)))

        if self._strict:
            self._require_content(sentences, start, end)
        return DependencyView(tuple(sentences))

    # ---------- helpers ----------

    def _require_content(self, sentences: list[DependencySentence], start: int, end: int) -> None:
        where = f"in range [{start}, {end}]"
        if not sentences:
            raise VisualizerException(f"No sentences of type {self._sentence_type} {where}.")
        tokens = [token for sentence in sentences for token in sentence.tokens]
        if not tokens:
            raise VisualizerException(f"No tokens of type {self._token_type} {where}.")
        if all(token.head is None for token in tokens):
            raise VisualizerException(f"No dependencies of type {self._dep_type} {where}.")

    def _head(
        self,
        span: Offsets,
        relations: dict[Offsets, list[tuple[Offsets, str | None]]],
        positions: dict[Offsets, int],
    ) -> tuple[int | None, str | None]:
        """Head position and label of the token with the given offsets."""
        candidates = relations.get(span, [])
        if len(candidates) > 1 and self._strict:
            raise VisualizerException(
                f"Token at {span} has {len(candidates)} heads, but only trees are supported. "
                "Use strict=False to keep the first one."
            )
        for governor, label in candidates:
            if governor == span:
                return 0, label
            if governor in positions:
                return positions[governor], label
        return None, None

    def _relations(self, cas: Cas) -> dict[Offsets, list[tuple[Offsets, str | None]]]:
        """Offsets of each dependent -> offsets of its governors (itself for the root), labels."""
        self._require_type(
            cas,
            self._dep_type,
            self._governor_feature,
            self._dependent_feature,
            self._label_feature,
        )
        relations: dict[Offsets, list[tuple[Offsets, str | None]]] = {}
        for relation in cas.select(self._dep_type):
            governor = relation[self._governor_feature]
            dependent = relation[self._dependent_feature]
            # DKPro marks the extra edges of enhanced dependencies, which do not form a tree
            if dependent is None or getattr(relation, "flavor", None) == "enhanced":
                continue
            span = (dependent.begin, dependent.end)
            head = span if governor is None else (governor.begin, governor.end)
            relations.setdefault(span, []).append((head, relation[self._label_feature]))
        return relations

    def _values(
        self, cas: Cas, type_name: str | None, feature: str, *, required: bool = True
    ) -> dict[Offsets, str]:
        """Offsets -> feature value for all annotations of an optional type."""
        if type_name is None:
            return {}
        if not cas.typesystem.contains_type(type_name) and type_name.startswith(DKPRO):
            return {}
        if required:
            self._require_type(cas, type_name, feature)
        values: dict[Offsets, str] = {}
        annotations: list[FeatureStructure] = cas.select(type_name)
        for fs in annotations:
            value = getattr(fs, feature, None)
            if value is not None:
                values.setdefault((fs.begin, fs.end), str(value))
        return values

    @staticmethod
    def _require_type(cas: Cas, type_name: str, *features: str) -> None:
        if not cas.typesystem.contains_type(type_name):
            raise VisualizerException(f"Type {type_name} does not exist in the type system.")
        available = sorted(f.name for f in cas.typesystem.get_type(type_name).all_features)
        for feature in features:
            if feature not in available:
                raise VisualizerException(
                    f"Type {type_name} has no feature '{feature}'. "
                    f"Available: {', '.join(available)}"
                )
