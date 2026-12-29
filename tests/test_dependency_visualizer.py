import re
import sys
from xml.dom import minidom

import pytest
from cassis import Cas
from udapi.core.document import Document

from cas_visualizer import (
    DependencySentence,
    DependencyToken,
    DependencyView,
    DependencyVisualizer,
    VisualizerException,
)
from tests.fixtures import *

DKPRO = "de.tudarmstadt.ukp.dkpro.core.api"
T_DEP = "org.dakoda.syntax.UDependency"
T_TOKEN = f"{DKPRO}.segmentation.type.Token"


def sentence(*tokens):
    """Sentence from (text, head, label) triples, separated by blanks."""
    result, begin = [], 0
    for text, head, label in tokens:
        result.append(DependencyToken(text, begin, begin + len(text), head, label))
        begin += len(text) + 1
    return DependencySentence(" ".join(t.text for t in result), tuple(result))


def add_dependency(cas, governor, dependent, **features):
    tokens = {t.get_covered_text(): t for t in cas.select(T_TOKEN)}
    dep_type = cas.typesystem.get_type(T_DEP)
    cas.add(dep_type(Governor=tokens[governor], Dependent=tokens[dependent], **features))


# ---------- build ----------


def test_build(cas_single_sentence):
    (sent,) = DependencyVisualizer(T_DEP).build(cas_single_sentence).sentences
    assert sent.text == "I saw a dog."
    assert [(t.text, t.head, t.label, t.pos) for t in sent.tokens] == [
        ("I", 2, "nsubj", "PRON"),
        ("saw", 0, "root", "VERB"),
        ("a", 4, "det", "DET"),
        ("dog", 2, "obj", "NOUN"),
    ]


def test_build_heads_are_relative_to_the_sentence(cas_two_sentences):
    second = DependencyVisualizer(T_DEP).build(cas_two_sentences).sentences[1]
    assert [(t.text, t.head) for t in second.tokens] == [("It", 2), ("barked", 0)]


def test_build_range(cas_two_sentences):
    view = DependencyVisualizer(T_DEP).build(cas_two_sentences, start=13)
    assert [s.text for s in view.sentences] == ["It barked."]
    with pytest.raises(VisualizerException, match="range"):
        DependencyVisualizer(T_DEP).build(cas_two_sentences, start=5, end=2)


def test_build_optional_types(cas_single_sentence):
    vis = DependencyVisualizer(T_DEP, pos_type=None, lemma_type=None, morph_type=None)
    assert {t.pos for t in vis.build(cas_single_sentence).sentences[0].tokens} == {None}


def test_build_upos_type(typesystem, cas_single_sentence):
    upos = typesystem.get_type("custom.UniversalDependencies.POS")
    cas_single_sentence.add(upos(begin=2, end=5, PosValue="AUX"))
    vis = DependencyVisualizer(T_DEP, upos_type="custom.UniversalDependencies.POS")
    saw = vis.build(cas_single_sentence).sentences[0].tokens[1]
    assert (saw.upos, saw.pos) == ("AUX", "VERB")


def test_build_ignores_enhanced_dependencies(cas_single_sentence):
    add_dependency(cas_single_sentence, "dog", "I", DependencyType="x", flavor="enhanced")
    (sent,) = DependencyVisualizer(T_DEP).build(cas_single_sentence).sentences
    assert sent.tokens[0].label == "nsubj"


def test_build_multiple_heads(cas_single_sentence):
    add_dependency(cas_single_sentence, "dog", "I", DependencyType="x")
    with pytest.raises(VisualizerException, match="heads"):
        DependencyVisualizer(T_DEP).build(cas_single_sentence)
    view = DependencyVisualizer(T_DEP, strict=False).build(cas_single_sentence)
    assert view.sentences[0].tokens[0].head is not None


@pytest.mark.parametrize(
    "options,message",
    [
        ({"dep_type": "no.such.Type"}, "no.such.Type"),
        ({"dep_type": T_DEP, "pos_type": "no.such.Type"}, "no.such.Type"),
        ({"dep_type": T_DEP, "governor_feature": "Head"}, "Available: .*Governor"),
        ({"dep_type": f"{DKPRO}.syntax.type.dependency.Dependency"}, "No dependencies"),
    ],
)
def test_build_configuration_errors(cas_single_sentence, options, message):
    with pytest.raises(VisualizerException, match=message):
        DependencyVisualizer(**options).build(cas_single_sentence)


def test_strict_without_tokens(typesystem):
    cas = Cas(typesystem=typesystem)
    cas.sofa_string = "Hello."
    with pytest.raises(VisualizerException, match="No sentences"):
        DependencyVisualizer(T_DEP).build(cas)
    cas.add(typesystem.get_type(f"{DKPRO}.segmentation.type.Sentence")(begin=0, end=6))
    with pytest.raises(VisualizerException, match="No tokens"):
        DependencyVisualizer(T_DEP).build(cas)
    view = DependencyVisualizer(T_DEP, strict=False).build(cas)
    for fmt in view.formats():
        view.render(fmt)


# ---------- renderers ----------

TWO = DependencyView(
    (
        sentence(("I", 2, "nsubj"), ("saw", 0, "root"), ("it", 2, "obj")),
        sentence(("It", 2, "nsubj"), ("barked", 0, "root")),
    )
)


def test_formats():
    assert DependencyView.formats() == ["conllu", "html", "png", "svg", "txt"]


def test_html():
    html = TWO.to_html()
    assert html.count("<svg") == 2
    assert "barked" in html and "nsubj" in html
    assert TWO.to_html(page=True).startswith("<!doctype html>")


def test_svg_contains_all_sentences_without_overlap():
    outer = minidom.parseString(TWO.to_svg()).documentElement
    inner = [n for n in outer.childNodes if n.nodeName == "svg"]
    assert len(inner) == 2
    first, second = inner
    assert float(second.getAttribute("y")) == float(first.getAttribute("height"))
    assert float(outer.getAttribute("height")) == sum(float(s.getAttribute("height")) for s in inner)


def test_svg_ids_are_unique():
    ids = re.findall(r' id="([^"]+)"', TWO.to_svg() + TWO.to_svg())
    assert len(ids) == len(set(ids))


def test_svg_arc_direction():
    # Arrowheads point at the dependent: left of the head for "I", right of it for "it"
    svg = DependencyView(TWO.sentences[:1]).to_svg(options={"distance": 100, "offset_x": 50})
    heads = [float(x) for x in re.findall(r'class="displacy-arrowhead" d="M([\d.]+)', svg)]
    assert heads[0] < 150 < heads[1]


def test_svg_escapes_labels():
    view = DependencyView((sentence(("a", 2, "<b>&"), ("b", 0, "root")),))
    minidom.parseString(view.to_svg())
    assert "&lt;b&gt;&amp;" in view.to_svg()


def test_text():
    text = TWO.to_text()
    assert "# text = I saw it" in text and "# text = It barked" in text
    # Only attributes that occur in the view are shown
    assert re.search(r"1\s+I\s+nsubj\n", text)
    assert "\x1b[" not in text


def test_text_options():
    assert "\x1b[" in TWO.to_text(color=True)
    assert re.search(r"╼\s+I\n", TWO.to_text(attributes="form"))
    with pytest.raises(VisualizerException, match="layout"):
        TWO.to_text(layout="fancy")


def test_text_cycle():
    view = DependencyView((sentence(("a", 2, "x"), ("b", 1, "x")),))
    with pytest.raises(VisualizerException, match="cycle"):
        view.to_text()


def test_missing_head():
    view = DependencyView((sentence(("a", None, None), ("b", 0, "root")),))
    assert view.to_conllu().splitlines()[2].split("\t")[6:8] == ["_", "_"]
    assert "a" in view.to_text()
    assert "displacy-arc" not in view.to_svg()


def test_conllu_roundtrip(cas_two_sentences):
    conllu = DependencyVisualizer(T_DEP).build(cas_two_sentences).to_conllu()
    document = Document()
    document.from_conllu_string(conllu)
    assert [
        [(n.form, n.parent.ord, n.deprel, n.xpos) for n in b.get_tree().descendants]
        for b in document.bundles
    ] == [
        [
            ("I", 2, "nsubj", "PRON"),
            ("saw", 0, "root", "VERB"),
            ("a", 4, "det", "DET"),
            ("dog", 2, "obj", "NOUN"),
        ],
        [("It", 2, "nsubj", "PRON"), ("barked", 0, "root", "VERB")],
    ]


def test_conllu_special_values():
    tokens = (
        DependencyToken("a\tb", 0, 3, 0, None, morph="Masc|Nom"),
        DependencyToken(".", 3, 4, 1, "punct", morph="Case=Nom"),
    )
    lines = DependencyView((DependencySentence("a\tb.", tokens),)).to_conllu().splitlines()
    first, second = (line.split("\t") for line in lines[2:4])
    assert (first[1], first[5], first[7]) == ("a b", "_", "root")
    assert first[9] == "t_start=0|t_end=3|SpaceAfter=No|Morph=Masc/Nom"
    assert second[5] == "Case=Nom"


@pytest.mark.parametrize("suffix", ["conllu", "html", "svg", "txt"])
def test_save(tmp_path, suffix):
    assert "barked" in TWO.save(tmp_path / f"trees.{suffix}").read_text(encoding="utf-8")


def test_png():
    pytest.importorskip("resvg_py")
    png = TWO.to_png(options={"bg": "#000000", "color": "#ffffff"})
    assert png.startswith(b"\x89PNG")
    assert len(TWO.to_png(scale=2)) > len(TWO.to_png())


def test_png_without_font(monkeypatch):
    """resvg silently leaves out text if it finds no font."""
    pytest.importorskip("resvg_py")
    monkeypatch.setattr("cas_visualizer.render.png._can_draw_text", lambda font: False)
    with pytest.raises(VisualizerException, match="Cannot draw text"):
        TWO.to_png()


def test_png_without_resvg(monkeypatch):
    monkeypatch.setitem(sys.modules, "resvg_py", None)
    with pytest.raises(VisualizerException, match="cas-visualizer\\[png\\]"):
        TWO.to_png()
