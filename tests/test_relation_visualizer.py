import re

import pytest
from cassis import Cas, load_cas_from_xmi, load_dkpro_core_typesystem
from cassis.typesystem import TYPE_NAME_ANNOTATION, TYPE_NAME_STRING

from cas_visualizer import Relation, RelationView, RelationVisualizer, Span, VisualizerException

ENTITY = "custom.Entity"
RELATION = "custom.Relation"
LINK = "de.tudarmstadt.ukp.dkpro.core.api.coref.type.CoreferenceLink"
CHAIN = "de.tudarmstadt.ukp.dkpro.core.api.coref.type.CoreferenceChain"
TEXT = "Alice works at Acme Corp. She likes it."


def annotate(cas, type_name, text, **features):
    begin = cas.sofa_string.index(text)
    fs = cas.typesystem.get_type(type_name)(begin=begin, end=begin + len(text), **features)
    cas.add(fs)
    return fs


@pytest.fixture
def cas():
    ts = load_dkpro_core_typesystem()
    entity = ts.create_type(ENTITY)
    ts.create_feature(entity, "label", TYPE_NAME_STRING)
    relation = ts.create_type(RELATION, supertypeName=TYPE_NAME_ANNOTATION)
    ts.create_feature(relation, "source", entity)
    ts.create_feature(relation, "target", entity)
    ts.create_feature(relation, "relationType", TYPE_NAME_STRING)

    cas = Cas(ts)
    cas.sofa_string = TEXT
    alice = annotate(cas, ENTITY, "Alice", label="PER")
    acme = annotate(cas, ENTITY, "Acme Corp", label="ORG")
    cas.add(relation(begin=15, end=24, source=alice, target=acme, relationType="EMPLOYED_BY"))

    links = [annotate(cas, LINK, text) for text in ("Alice", "She")]
    links[0].next = links[1]
    links[0].referenceRelation = "anaphoric"
    cas.add(ts.get_type(CHAIN)(first=links[0]))
    links = [annotate(cas, LINK, text) for text in ("Acme Corp", "it")]
    links[0].next = links[1]
    cas.add(ts.get_type(CHAIN)(first=links[0]))
    return cas


def relation_visualizer(**options):
    vis = RelationVisualizer(**options)
    vis.add_type(ENTITY, feature="label", color="gold")
    vis.add_relation(RELATION, feature="relationType")
    return vis


def arc_paths(svg):
    return re.findall(r'<path d="([^"]+)" fill="none"', svg)


# ---------- build ----------


def test_relation(cas):
    view = relation_visualizer().build(cas)
    assert view.text == TEXT
    assert view.spans == (Span(0, 5, "PER", "gold"), Span(15, 24, "ORG", "gold"))
    assert view.relations == (Relation(0, 1, "EMPLOYED_BY"),)


def test_after_xmi_round_trip(cas):
    loaded = load_cas_from_xmi(cas.to_xmi(), typesystem=cas.typesystem)
    assert relation_visualizer().build(loaded) == relation_visualizer().build(cas)
    for c in (cas, loaded):
        vis = RelationVisualizer()
        vis.add_chain()
        assert len(vis.build(c).relations) == 2


def test_connected_spans_are_shown_without_configured_type(cas):
    vis = RelationVisualizer()
    vis.add_relation(RELATION)
    view = vis.build(cas)
    assert [view.text[s.begin : s.end] for s in view.spans] == ["Alice", "Acme Corp"]
    assert view.relations == (Relation(0, 1),)


def test_other_feature_names(cas):
    vis = RelationVisualizer()
    vis.add_relation(RELATION, source="target", target="source")
    view = vis.build(cas)
    assert view.spans[view.relations[0].source].begin == 15


def test_chain(cas):
    vis = RelationVisualizer()
    vis.add_chain(CHAIN, feature="referenceRelation")
    view = vis.build(cas)
    words = [(view.text[s.begin : s.end], s.label) for s in view.spans]
    assert words == [("Alice", "1"), ("She", "1"), ("Acme Corp", "2"), ("it", "2")]
    assert view.spans[0].color == view.spans[1].color != view.spans[2].color
    assert view.relations == (
        Relation(0, 1, "anaphoric", color="forestgreen"),
        Relation(2, 3, None, color="darkorange"),
    )


def test_cyclic_chain_ends(cas):
    first = cas.select(CHAIN)[0].first
    first.next.next = first
    vis = RelationVisualizer()
    vis.add_chain()
    assert len(vis.build(cas).relations) == 2


def test_range(cas):
    view = relation_visualizer(strict=False).build(cas, start=6)
    assert view.spans == (Span(9, 18, "ORG", "gold"),)
    assert view.relations == ()
    with pytest.raises(VisualizerException, match="No relations"):
        relation_visualizer().build(cas, start=6)


def test_incomplete_relation_is_skipped(cas):
    cas.select(RELATION)[0].target = None
    assert relation_visualizer(strict=False).build(cas).relations == ()


def test_errors(cas):
    with pytest.raises(VisualizerException, match="No relations configured"):
        RelationVisualizer([ENTITY]).build(cas)
    for options in ({"name": "x.Y"}, {"name": RELATION, "source": "Governor"}):
        vis = RelationVisualizer()
        vis.add_relation(**options)
        with pytest.raises(VisualizerException):
            vis.build(cas)
    vis = RelationVisualizer()
    vis.add_relation(RELATION, feature="typo")
    with pytest.raises(VisualizerException, match="typo"):
        vis.build(cas)
    vis = RelationVisualizer()
    vis.add_relation(RELATION, source="relationType")
    with pytest.raises(VisualizerException, match="no position"):
        vis.build(cas)


# ---------- rendering ----------


def test_svg(cas):
    svg = relation_visualizer().build(cas).to_svg(line_color="red")
    assert ">EMPLOYED_BY</text>" in svg
    assert len(arc_paths(svg)) == 1
    assert svg.count('fill="red"') == 1  # arrowhead


def test_chains_have_colored_arrows(cas):
    vis = RelationVisualizer()
    vis.add_chain()
    svg = vis.build(cas).to_svg()
    assert len(arc_paths(svg)) == 2
    assert svg.count('fill="forestgreen"') == svg.count('fill="darkorange"') == 1


def test_undirected_relation_has_no_arrowhead():
    spans = (Span(0, 1), Span(2, 3))
    svg = RelationView("a b", spans, (Relation(0, 1, directed=False),)).to_svg(line_color="red")
    assert len(arc_paths(svg)) == 1
    assert 'fill="red"' not in svg


def test_relation_across_lines():
    view = RelationView(
        "one two three four", (Span(0, 3), Span(14, 18)), (Relation(0, 1, "label"),)
    )
    assert len(arc_paths(view.to_svg())) == 1
    svg = view.to_svg(width=70, line_color="red")
    assert len(arc_paths(svg)) == 2  # nothing on the lines between
    assert ">label ↓ four</text>" in svg
    assert ">label ↑ one</text>" in svg
    assert svg.count('fill="red"') == 1


def test_arc_to_other_line_turns_to_the_side_with_room():
    text = "one two three four five six"
    view = RelationView(text, (Span(14, 18), Span(19, 23)), (Relation(0, 1),))
    svg = view.to_svg(width=160)
    label = float(re.search(r'<text x="([\d.]+)"[^>]*>↓ five<', svg)[1])
    word = float(re.search(r'<text x="([\d.]+)"[^>]*>four<', svg)[1])
    assert label < word


def test_longer_arcs_are_above_shorter_ones():
    spans = (Span(0, 3), Span(4, 7), Span(8, 13))
    view = RelationView("one two three", spans, (Relation(0, 2), Relation(0, 1)))
    long, short = arc_paths(view.to_svg())
    # Height at which the vertical part ends, and different ends at the shared span
    assert float(re.search(r"V([\d.]+)", long)[1]) < float(re.search(r"V([\d.]+)", short)[1])
    assert float(long[1:].split()[0]) < float(short[1:].split()[0])


def test_special_cases_can_be_drawn():
    spans = (Span(0, 1), Span(0, 1), Span(2, 3), Span(1, 1))
    relations = [(0, 0), (0, 1), (0, 2), (2, 0), (2, 0), (0, 3)]
    view = RelationView("A B", spans, tuple(Relation(a, b, "long label") for a, b in relations))
    svg = view.to_svg()
    assert len(arc_paths(svg)) == 5  # nothing to draw at the empty span
    assert "nan" not in svg
    assert "<svg" in RelationView("", (), ()).to_svg()


def test_labels_are_inside_the_drawing():
    view = RelationView("A B", (Span(0, 1), Span(2, 3)), (Relation(0, 1, "quite a long label"),))
    svg = view.to_svg()
    total = float(re.search(r'width="([\d.]+)"', svg)[1])
    x, width = re.search(r'<rect x="([\d.]+)" y="[\d.-]+" width="([\d.]+)"', svg).groups()
    assert float(x) > 0 and float(x) + float(width) <= total


def test_escaping():
    view = RelationView("a b", (Span(0, 1), Span(2, 3)), (Relation(0, 1, "<b>&"),))
    assert "&lt;b&gt;&amp;" in view.to_svg()


def test_invalid_options(cas):
    view = relation_visualizer().build(cas)
    for options in ({"width": 10}, {"font_size": 0}):
        with pytest.raises(VisualizerException):
            view.to_svg(**options)


def test_html_and_png(cas, tmp_path):
    view = relation_visualizer().build(cas)
    assert view.to_html().startswith("<div")
    assert view.save(tmp_path / "r.html").read_text(encoding="utf-8").startswith("<!")
    pytest.importorskip("resvg_py")
    assert view.to_png().startswith(b"\x89PNG")
