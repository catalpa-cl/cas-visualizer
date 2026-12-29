from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
from typing import TYPE_CHECKING, Any

from cas_visualizer._base import VisualizerException

if TYPE_CHECKING:
    from cas_visualizer.dependency import DependencySentence, DependencyView

# udapi node attribute -> field of DependencyToken
OPTIONAL_ATTRIBUTES = {
    "lemma": "lemma",
    "upos": "upos",
    "xpos": "pos",
    "feats": "morph",
    "deprel": "label",
}


def render_dependency_text(
    view: DependencyView,
    *,
    attributes: str | None = None,
    layout: str = "align",
    indent: int = 2,
    color: bool = False,
) -> str:
    """
    Render as plain text trees using udapi.

    - attributes: comma-separated udapi node attributes to show ('ord', 'form', 'lemma', 'upos',
      'xpos', 'feats', 'deprel'); by default those that occur in the view
    - layout: 'classic', 'compact', 'align-words' or 'align'
    - indent: width of one level
    - color: color the attributes with ANSI codes, for terminals
    """
    from termcolor import colored
    from udapi.block.write.textmodetrees import COLOR_OF, TextModeTrees

    class Writer(TextModeTrees):
        @staticmethod
        def colorize_attr(attr: str, value: str, marked: bool) -> str:
            # udapi leaves it to termcolor to detect a terminal, but we write to a string
            return colored(value, COLOR_OF.get(attr), force_color=True)

    if layout not in ("classic", "compact", "align-words", "align"):
        raise VisualizerException(f"Unknown layout '{layout}'.")

    trees = [_tree(sentence, i) for i, sentence in enumerate(view.sentences, start=1)]
    if attributes is None:
        tokens = [token for sentence in view.sentences for token in sentence.tokens]
        used = [
            attribute
            for attribute, field in OPTIONAL_ATTRIBUTES.items()
            if any(getattr(token, field) for token in tokens)
        ]
        attributes = ",".join(["ord", "form", *used])

    writer = Writer(attributes=attributes, layout=layout, indent=indent, color=color, mark="")
    buffer = StringIO()
    with redirect_stdout(buffer):
        for tree in trees:
            writer.process_tree(tree)
    return "\n".join(line.rstrip() for line in buffer.getvalue().splitlines()).rstrip() + "\n"


def _tree(sentence: DependencySentence, number: int) -> Any:
    from udapi.core.node import CycleError
    from udapi.core.root import Root

    root = Root()
    root.sent_id = str(number)
    root.text = " ".join(sentence.text.split())
    nodes = [
        root.create_child(
            form=" ".join(token.text.split()),
            lemma=token.lemma,
            upos=token.upos,
            xpos=token.pos,
            feats=token.morph,
            deprel=token.label or ("root" if token.head == 0 else None),
        )
        for token in sentence.tokens
    ]
    for node, token in zip(nodes, sentence.tokens):
        if token.head:  # the others stay attached to the technical root
            try:
                node.parent = nodes[token.head - 1]
            except CycleError as e:
                raise VisualizerException(
                    f"The dependencies of sentence {number} contain a cycle."
                ) from e
    return root
