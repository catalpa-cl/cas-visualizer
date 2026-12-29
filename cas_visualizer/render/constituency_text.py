from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cas_visualizer.constituency import ConstituencyNode, ConstituencyView

BRACKETS = {"(": "-LRB-", ")": "-RRB-", "[": "-LSB-", "]": "-RSB-", "{": "-LCB-", "}": "-RCB-"}


def render_constituency_text(view: ConstituencyView, *, indent: int | None = 2) -> str:
    """
    Render in bracket notation, as in the Penn Treebank.

    - indent: spaces per level; None puts each tree on a single line
    """
    return "\n".join(_brackets(tree, indent, 0) for tree in view.trees)


def _brackets(node: ConstituencyNode, indent: int | None, level: int) -> str:
    if not node.children:
        # A tag is required, otherwise the word would look like a label
        return f"({_escape(node.label) or '_'} {_escape(node.word or '')})"
    children = [_brackets(child, indent, level + 1) for child in node.children]
    if indent is None or not any(child.children for child in node.children):
        separator = " "
    else:
        separator = "\n" + " " * indent * (level + 1)
    return f"({_escape(node.label)}{separator}{separator.join(children)})"


def _escape(text: str) -> str:
    text = "_".join(text.split())
    return "".join(BRACKETS.get(char, char) for char in text)
