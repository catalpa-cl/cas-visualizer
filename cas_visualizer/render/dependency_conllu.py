from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cas_visualizer.dependency import DependencySentence, DependencyView


def render_dependency_conllu(view: DependencyView) -> str:
    """
    Render in CoNLL-U format, with document offsets as `t_start` and `t_end` in MISC.

    HEAD and DEPREL are '_' for tokens without a dependency annotation.
    """
    return "".join(_sentence(s, i) for i, s in enumerate(view.sentences, start=1))


def _sentence(sentence: DependencySentence, number: int) -> str:
    lines = [f"# sent_id = {number}", f"# text = {_field(sentence.text)}"]
    for i, token in enumerate(sentence.tokens, start=1):
        misc = [f"t_start={token.begin}", f"t_end={token.end}"]
        if i < len(sentence.tokens) and sentence.tokens[i].begin == token.end:
            misc.append("SpaceAfter=No")
        # FEATS must be Name=Value pairs; tagset-specific morphology goes to MISC instead
        feats = token.morph
        if feats and not all("=" in feature for feature in feats.split("|")):
            misc.append(f"Morph={_field(feats).replace('|', '/')}")
            feats = None
        fields = [
            str(i),
            _field(token.text),
            _field(token.lemma),
            _field(token.upos),
            _field(token.pos),
            _field(feats),
            "_" if token.head is None else str(token.head),
            _field(token.label or ("root" if token.head == 0 else None)),
            "_",
            "|".join(misc),
        ]
        lines.append("\t".join(fields))
    return "\n".join(lines) + "\n\n"


def _field(value: str | None) -> str:
    """Tabs and line breaks would break the format."""
    return " ".join((value or "").split()) or "_"
