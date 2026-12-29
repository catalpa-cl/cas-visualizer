import re
import sys
from itertools import combinations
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
from cas_visualizer.render._text_width import text_width
from cas_visualizer.render.dependency_svg import _arcs, _line_offsets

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
    for fmt in ("conllu", "html", "svg", "txt"):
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


def svg_texts(svg):
    """Text -> (x, y) within its sentence."""
    return {
        n.firstChild.data: (float(n.getAttribute("x")), float(n.getAttribute("y")))
        for n in minidom.parseString(svg).getElementsByTagName("text")
        if n.firstChild
    }


def test_svg_contains_all_sentences_without_overlap():
    svg = TWO.to_svg()
    assert {"I", "saw", "it", "It", "barked", "nsubj", "obj", "root"} <= set(svg_texts(svg))
    heights = [
        float(
            minidom.parseString(DependencyView((s,)).to_svg()).documentElement.getAttribute(
                "height"
            )
        )
        for s in TWO.sentences
    ]
    assert f"translate(0 {heights[0]:g})" in svg
    assert f'height="{sum(heights):g}"' in svg


def test_svg_arrow_points_at_dependent():
    svg = DependencyView((sentence(("a", 2, "x"), ("bbb", None, None)),)).to_svg()
    (arrow,) = re.findall(r'd="M([\d.]+) [\d.]+l-', svg)
    assert float(arrow) == svg_texts(svg)["a"][0]


def test_svg_escapes():
    view = DependencyView((sentence(("a&b", 2, "<b>&"), ("b", 0, "root")),))
    svg = view.to_svg(font='"><script>')
    assert {"a&b", "<b>&"} <= set(svg_texts(svg))
    assert "<script>" not in svg


def test_svg_missing_heads():
    svg = DependencyView((sentence(("a", None, None), ("b", None, None)),)).to_svg()
    assert {"a", "b"} <= set(svg_texts(svg)) and "root" not in svg_texts(svg)


def test_svg_long_words_and_labels_fit():
    words = [
        ("Donaudampfschiff", 2, "a-very-long-label:pass"),
        ("x", 0, "root"),
        ("Fahrt" * 9, 2, "y"),
    ]
    pos = svg_texts(DependencyView((sentence(*words),)).to_svg())
    first, second, third = (pos[w[0]][0] for w in words)
    assert second - first > text_width("a-very-long-label:pass", 11)
    assert third - second > text_width("Fahrt" * 9, 13, bold=True) / 2


def test_arcs_on_the_same_level_never_overlap():
    # 1-3 and 2-4 cross, without a shorter arc below them
    crossing = sentence(("a", 3, "x"), ("b", 4, "y"), ("c", 0, "root"), ("d", 1, "z"))
    arcs = _arcs(crossing)
    assert len(arcs) == 3
    for one, other in combinations(arcs, 2):
        if one.level == other.level:
            assert one.right <= other.left or other.right <= one.left


def test_lines_at_a_word_are_apart():
    s = sentence(("a", 2, "x"), ("b", 0, "root"), ("c", 2, "x"), ("d", 2, "x"))
    offsets = _line_offsets(s.tokens, _arcs(s))
    assert [len(o) for o in offsets] == [1, 4, 1, 1]
    assert len(set(offsets[1].values())) == 4
    assert offsets[0].popitem()[1] == 0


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
    assert "<rect" in view.to_svg()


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
    png = TWO.to_png(background="#000000", color="#ffffff")
    assert png.startswith(b"\x89PNG")
    assert len(TWO.to_png(scale=3)) > len(TWO.to_png())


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
