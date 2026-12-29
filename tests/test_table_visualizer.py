import csv
import json
import xml.etree.ElementTree as ET
from io import StringIO

import pytest
from cassis import Cas

from cas_visualizer import TableView, TableVisualizer, VisualizerException

T_ENT = "de.tudarmstadt.ukp.dkpro.core.api.ner.type.NamedEntity"
T_SENT = "de.tudarmstadt.ukp.dkpro.core.api.segmentation.type.Sentence"
COLUMNS = ["text", "type", "feature", "value", "begin", "end"]

VIEW = TableView(
    tuple(COLUMNS),
    (
        ("saw", T_ENT, "value", "VERB", 2, 5),
        ("Tür", T_ENT, "value", "<b>A & B</b>", 8, 11),
    ),
)
TOKENS = TableView(
    ("sentence", "text", "POS", "N", "begin", "end"),
    ((1, "a", "DET", None, 0, 1), (1, "b", "X", 1, 2, 3), (2, "<c>", None, 2, 4, 7)),
)
SVG = "{http://www.w3.org/2000/svg}"


# ---------- build ----------


def entities(**options):
    vis = TableVisualizer(**options)
    vis.add_type(T_ENT, feature="value")
    return vis


def test_build(cas_single_sentence):
    assert entities().build(cas_single_sentence).rows == (
        ("saw", T_ENT, "value", "VERB", 2, 5),
        ("dog", T_ENT, "value", "ANIMAL", 8, 11),
    )


def test_build_without_feature(cas_single_sentence):
    rows = TableVisualizer([T_ENT]).build(cas_single_sentence).rows
    assert [(r[0], r[2], r[3]) for r in rows] == [
        ("saw", None, None),
        ("dog", None, None),
    ]


def test_build_range(cas_single_sentence):
    # Partially covered annotations are left out
    rows = entities().build(cas_single_sentence, start=3).rows
    assert [r[0] for r in rows] == ["dog"]
    with pytest.raises(VisualizerException, match="Invalid range"):
        entities().build(cas_single_sentence, end=99)


@pytest.mark.parametrize("sort, expected", [(True, [0, 2, 8]), (False, [2, 8, 0])])
def test_build_order(cas_single_sentence, sort, expected):
    rows = TableVisualizer([T_ENT, T_SENT], sort=sort).build(cas_single_sentence).rows
    assert [r[4] for r in rows] == expected
    assert {r[4]: r[1] for r in rows} == {0: T_SENT, 2: T_ENT, 8: T_ENT}


def test_build_empty(typesystem):
    cas = Cas(typesystem=typesystem)
    cas.sofa_string = "nothing"
    with pytest.raises(VisualizerException, match="No annotations"):
        entities(strict=True).build(cas)
    view = entities().build(cas)
    assert view.rows == ()
    for fmt in ("csv", "html", "json", "latex", "svg"):
        view.render(fmt)


def test_build_unknown_feature(cas_single_sentence):
    vis = TableVisualizer()
    vis.add_type(T_ENT, feature="nope")
    with pytest.raises(VisualizerException, match="nope"):
        vis.build(cas_single_sentence)


def test_build_feature_path(typesystem):
    dkpro = "de.tudarmstadt.ukp.dkpro.core.api"
    token_type = f"{dkpro}.segmentation.type.Token"
    cas = Cas(typesystem=typesystem)
    cas.sofa_string = "a b"
    pos = typesystem.get_type(f"{dkpro}.lexmorph.type.pos.POS")(begin=0, end=1, PosValue="X")
    cas.add(typesystem.get_type(token_type)(begin=0, end=1, pos=pos))
    cas.add(typesystem.get_type(token_type)(begin=2, end=3))
    vis = TableVisualizer()
    vis.add_type(token_type, feature="pos.PosValue")
    assert [r[3] for r in vis.build(cas).rows] == ["X", None]


# ---------- build, token level ----------

POS = "de.tudarmstadt.ukp.dkpro.core.api.lexmorph.type.pos.POS"


def token_table(**options):
    vis = TableVisualizer(level="token", **options)
    vis.add_type(POS, feature="PosValue")
    vis.add_type(T_ENT, feature="value", label="entity")
    return vis


def test_tokens(cas_two_sentences):
    view = token_table().build(cas_two_sentences)
    assert view.columns == ("sentence", "text", "POS", "entity", "begin", "end")
    assert view.rows == (
        (1, "I", "PRON", None, 0, 1),
        (1, "saw", "VERB", "VERB", 2, 5),
        (1, "a", "DET", None, 6, 7),
        (1, "dog", "NOUN", "ANIMAL", 8, 11),
        (2, "It", "PRON", None, 13, 15),
        (2, "barked", "VERB", "EVENT", 16, 22),
    )


def test_tokens_range(cas_two_sentences):
    # Sentence numbers refer to the document
    rows = token_table().build(cas_two_sentences, start=9).rows
    assert [row[:2] for row in rows] == [(2, "It"), (2, "barked")]


def test_tokens_overlapping_annotations(typesystem, cas_single_sentence):
    entity = typesystem.get_type(T_ENT)
    cas_single_sentence.add(entity(begin=2, end=9, value="LONG"))
    cas_single_sentence.add(entity(begin=8, end=11, value="ANIMAL"))
    rows = token_table().build(cas_single_sentence).rows
    assert [row[3] for row in rows][0] is None
    assert [set(row[3].split(", ")) for row in rows[1:]] == [
        {"VERB", "LONG"},
        {"LONG"},
        {"LONG", "ANIMAL"},
    ]


def test_tokens_without_feature(cas_single_sentence):
    view = TableVisualizer([T_ENT], level="token").build(cas_single_sentence)
    assert [row[2] for row in view.rows] == [None, "NamedEntity", None, "NamedEntity"]


def test_tokens_ambiguous_columns(cas_single_sentence):
    vis = TableVisualizer(level="token", strict=False)
    vis.add_type(POS, feature="PosValue")
    vis.add_type("custom.UniversalDependencies.POS", feature="PosValue")
    vis.add_type(T_ENT, label="text")
    columns = vis.build(cas_single_sentence).columns
    assert columns[2:5] == (POS, "custom.UniversalDependencies.POS", T_ENT)


def test_tokens_without_sentences(cas_single_sentence):
    view = token_table(sentence_type="missing").build(cas_single_sentence)
    assert {row[0] for row in view.rows} == {None}
    assert view.to_html(horizontal=True).count("<table") == 1


def test_tokens_errors(typesystem, cas_single_sentence):
    with pytest.raises(VisualizerException, match="level"):
        TableVisualizer(level="word")
    with pytest.raises(VisualizerException, match="missing"):
        token_table(token_type="missing").build(cas_single_sentence)
    with pytest.raises(VisualizerException, match="No annotations"):
        TableVisualizer(level="token", strict=True).build(cas_single_sentence)
    cas = Cas(typesystem=typesystem)
    cas.sofa_string = "x"
    with pytest.raises(VisualizerException, match="No tokens"):
        token_table(strict=True).build(cas)
    view = token_table().build(cas)
    for horizontal in (True, False):
        view.to_html(horizontal=horizontal)
        ET.fromstring(view.to_svg(horizontal=horizontal))


# ---------- renderers ----------


def test_dataframe():
    df = VIEW.to_dataframe()
    assert list(df.columns) == COLUMNS
    assert list(df["begin"]) == [2, 8]


def test_html():
    html = VIEW.to_html()
    assert html.startswith("<table")
    assert "&lt;b&gt;A &amp; B&lt;/b&gt;" in html
    page = VIEW.to_html(page=True, title="My table")
    assert page.startswith("<!doctype html>") and "<title>My table</title>" in page


def test_dataframe_keeps_integers():
    df = TOKENS.to_dataframe()
    assert list(df["N"]) == [None, 1, 2]
    assert TOKENS.to_csv().splitlines()[1:3] == ["1,a,DET,,0,1", "1,b,X,1,2,3"]


def test_html_missing_values_are_empty():
    html = TOKENS.to_html()
    assert "None" not in html and "NaN" not in html and "nan" not in html


def test_columns():
    assert "VERB" not in VIEW.to_html(columns=["text"])
    assert "begin" in TOKENS.to_html(horizontal=True, columns=["text", "begin"])
    for fmt in ("html", "svg"):
        with pytest.raises(VisualizerException, match="Available: sentence, text"):
            TOKENS.render(fmt, columns=["nope"])


def test_html_horizontal():
    html = TOKENS.to_html(horizontal=True)
    assert html.count("<table") == 2  # one per sentence
    assert html.count("<tr>") == 2 * 3
    assert "&lt;c&gt;" in html and "begin" not in html
    with pytest.raises(VisualizerException, match="border"):
        TOKENS.to_html(horizontal=True, border=0)


def positions(svg):
    return {
        t.text: (float(t.get("x")), float(t.get("y")))
        for t in ET.fromstring(svg).iter(SVG + "text")
    }


def test_svg_horizontal():
    pos = positions(TOKENS.to_svg(horizontal=True))
    assert pos["a"][1] == pos["b"][1] < pos["<c>"][1]  # sentences below each other
    assert pos["a"][0] == pos["DET"][0] == pos["<c>"][0]  # aligned
    assert "begin" not in pos


def test_svg_horizontal_wraps():
    words = [f"word{i}" for i in range(30)]
    view = TableView(("text", "POS"), tuple((word, "X") for word in words))
    svg = view.to_svg(horizontal=True, width=300)
    assert float(ET.fromstring(svg).get("width")) <= 300
    pos = positions(svg)
    assert set(words) <= set(pos)
    assert len({pos[word][1] for word in words}) > 3


def test_svg_vertical():
    svg = TableView(("text", "N"), (("long " * 40, 1), ("b", 2))).to_svg()
    pos = positions(svg)
    assert pos["text"][1] < pos["1"][1] < pos["2"][1]
    assert pos["2"][1] - pos["1"][1] > 40  # the long text is wrapped
    assert float(ET.fromstring(svg).get("width")) < 400


def test_png(tmp_path):
    pytest.importorskip("resvg_py")
    for horizontal in (True, False):
        path = TOKENS.save(tmp_path / "table.png", horizontal=horizontal)
        assert path.read_bytes().startswith(b"\x89PNG")


def test_csv():
    rows = list(csv.reader(StringIO(VIEW.to_csv())))
    assert rows == [
        COLUMNS,
        ["saw", T_ENT, "value", "VERB", "2", "5"],
        ["Tür", T_ENT, "value", "<b>A & B</b>", "8", "11"],
    ]
    assert VIEW.to_csv(sep="\t").startswith("text\ttype\tfeature")


def test_json():
    data = json.loads(VIEW.to_json())
    assert data[0] == dict(zip(COLUMNS, ["saw", T_ENT, "value", "VERB", 2, 5]))
    assert set(json.loads(VIEW.to_json(orient="split"))) == {"index", "columns", "data"}


def test_latex():
    latex = VIEW.to_latex()
    assert "\\begin{tabular" in latex
    assert "A \\& B" in latex


@pytest.mark.parametrize("suffix", ["csv", "html", "json", "tex"])
def test_save(tmp_path, suffix):
    assert "saw" in VIEW.save(tmp_path / f"table.{suffix}").read_text(encoding="utf-8")


def test_unsupported_format():
    with pytest.raises(VisualizerException, match="Supported formats"):
        VIEW.render("xlsx")
