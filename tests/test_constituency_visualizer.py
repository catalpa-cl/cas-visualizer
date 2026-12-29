import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from cassis import Cas, load_cas_from_xmi, load_typesystem

from cas_visualizer import (
    ConstituencyNode,
    ConstituencyView,
    ConstituencyVisualizer,
    VisualizerException,
)

DATA = Path(__file__).parent.parent / "data"
DKPRO = "de.tudarmstadt.ukp.dkpro.core.api"
CONSTITUENT = f"{DKPRO}.syntax.type.constituent"
PENN_TREE = f"{DKPRO}.syntax.type.PennTree"
SVG = "{http://www.w3.org/2000/svg}"

BRACKETS = "(S (NP (PRP I)) (VP (VBD saw) (NP (DT a) (NN dog))))"
VIEW = ConstituencyView.from_brackets(BRACKETS)


def word(tag, text):
    return ConstituencyNode(tag, word=text)


def add_tree(cas, function=None):
    """[S [NP I] [VP saw]]; only 'I' has a part-of-speech tag."""
    ts = cas.typesystem
    array = ts.get_type("uima.cas.FSArray")

    def add(name, begin, end, children=None, **features):
        fs = ts.get_type(name)(begin=begin, end=end, **features)
        if children:
            fs.children = array(elements=children)
        cas.add(fs)
        return fs

    token = f"{DKPRO}.segmentation.type.Token"
    add(f"{DKPRO}.lexmorph.type.pos.POS", 0, 1, PosValue="PRP")
    noun_phrase = add(
        f"{CONSTITUENT}.NP",
        0,
        1,
        [add(token, 0, 1)],
        constituentType="NP",
        syntacticFunction=function,
    )
    verb_phrase = add(f"{CONSTITUENT}.VP", 2, 5, [add(token, 2, 5)])
    return add(f"{CONSTITUENT}.S", 0, 5, [noun_phrase, verb_phrase], constituentType="S")


@pytest.fixture()
def cas(typesystem):
    cas = Cas(typesystem=typesystem)
    cas.sofa_string = "I saw"
    return cas


# ---------- build ----------


def test_build(cas):
    add_tree(cas, function="SB")
    (tree,) = ConstituencyVisualizer().build(cas).trees
    assert tree == ConstituencyNode(
        "S",
        (
            ConstituencyNode("NP-SB", (word("PRP", "I"),)),
            # Without constituentType, the name of the type is used
            ConstituencyNode("VP", (word("", "saw"),)),
        ),
    )


def test_build_range(cas):
    add_tree(cas)
    assert ConstituencyVisualizer(strict=False).build(cas, start=1).trees == ()
    with pytest.raises(VisualizerException, match="No trees"):
        ConstituencyVisualizer().build(cas, start=1)


def test_build_rejects_shared_nodes(cas):
    root = add_tree(cas)
    root.children.elements.append(root.children.elements[0])
    with pytest.raises(VisualizerException, match="not in a tree"):
        ConstituencyVisualizer().build(cas)


def test_build_errors(cas):
    with pytest.raises(VisualizerException, match="missing"):
        ConstituencyVisualizer("missing").build(cas)
    with pytest.raises(VisualizerException, match="Available: .*PennTree"):
        ConstituencyVisualizer(bracket_type=PENN_TREE, bracket_feature="x").build(cas)


def test_constituents_and_brackets_give_the_same_trees():
    cas = load_cas_from_xmi(
        DATA / "hagen.txt.xmi", typesystem=load_typesystem(DATA / "TypeSystem.xml")
    )
    view = ConstituencyVisualizer().build(cas)
    assert len(view.trees) == 10
    assert ConstituencyVisualizer(bracket_type=PENN_TREE).build(cas) == view


# ---------- bracket notation ----------


def test_from_brackets():
    assert VIEW.trees == (
        ConstituencyNode(
            "S",
            (
                ConstituencyNode("NP", (word("PRP", "I"),)),
                ConstituencyNode(
                    "VP",
                    (
                        word("VBD", "saw"),
                        ConstituencyNode("NP", (word("DT", "a"), word("NN", "dog"))),
                    ),
                ),
            ),
        ),
    )


@pytest.mark.parametrize(
    "text, expected",
    [
        ("", ()),
        ("(A a) (B b)", (word("A", "a"), word("B", "b"))),
        ("( (S (A a)))", (ConstituencyNode("", (ConstituencyNode("S", (word("A", "a"),)),)),)),
        ("(NP the (N dog))", (ConstituencyNode("NP", (word("", "the"), word("N", "dog"))),)),
        (
            "(X (A -LRB-) (B ()  (C )))",
            (ConstituencyNode("X", (word("A", "("), word("B", "("), word("C", ")"))),),
        ),
    ],
)
def test_from_brackets_variants(text, expected):
    assert ConstituencyView.from_brackets(text).trees == expected


@pytest.mark.parametrize("text", ["(S (NP (N a))", "(S (N a)))", "word", "(S (NP))"])
def test_from_brackets_errors(text):
    with pytest.raises(VisualizerException):
        ConstituencyView.from_brackets(text)


def test_text():
    assert VIEW.to_text(indent=None) == BRACKETS
    assert VIEW.to_text().splitlines() == [
        "(S",
        "  (NP (PRP I))",
        "  (VP",
        "    (VBD saw)",
        "    (NP (DT a) (NN dog))))",
    ]


def test_text_roundtrip():
    tree = ConstituencyNode("X", (word("", "a"), word("(", ")"), word("N", "[b]")))
    view = ConstituencyView((tree, *VIEW.trees))
    assert ConstituencyView.from_brackets(view.to_text()) == view


# ---------- drawings ----------


def positions(svg):
    return {
        t.text: (float(t.get("x")), float(t.get("y")))
        for t in ET.fromstring(svg).iter(SVG + "text")
    }


def test_svg():
    pos = positions(VIEW.to_svg())
    words = [pos[w] for w in ("I", "saw", "a", "dog")]
    assert [x for x, _ in words] == sorted(x for x, _ in words)
    assert len({y for _, y in words}) == 1
    assert pos["S"][1] < pos["VP"][1] < pos["DT"][1] < pos["a"][1]
    assert pos["VP"][0] < pos["dog"][0]


def test_svg_words_do_not_overlap():
    tree = ConstituencyNode(
        "S", (ConstituencyNode("LONG" * 10, (word("A", "a"),)), word("B", "b" * 40), word("C", "c"))
    )
    pos = positions(ConstituencyView((tree,)).to_svg())
    assert pos["b" * 40][0] - pos["LONG" * 10][0] > 200
    assert pos["c"][0] - pos["b" * 40][0] > 100


def test_svg_escapes():
    svg = ConstituencyView((ConstituencyNode("<b>", (word("&", "<i>"),)),)).to_svg(color='"><')
    assert {"<b>", "&", "<i>"} == set(positions(svg))


def test_html():
    view = ConstituencyView(VIEW.trees * 2)
    assert view.to_html().count("<svg") == 2
    assert view.to_html(page=True).startswith("<!doctype html>")


def test_empty_view():
    for fmt in ("html", "svg", "txt"):
        ConstituencyView(()).render(fmt)


def test_png(tmp_path):
    pytest.importorskip("resvg_py")
    assert VIEW.save(tmp_path / "trees.png").read_bytes().startswith(b"\x89PNG")
