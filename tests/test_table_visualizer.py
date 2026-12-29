import csv
import json
from io import StringIO

import pytest
from cassis import Cas

from cas_visualizer import TableRow, TableView, TableVisualizer, VisualizerException

T_ENT = "de.tudarmstadt.ukp.dkpro.core.api.ner.type.NamedEntity"
T_SENT = "de.tudarmstadt.ukp.dkpro.core.api.segmentation.type.Sentence"
COLUMNS = ["text", "type", "feature", "value", "begin", "end"]

VIEW = TableView(
    (
        TableRow("saw", T_ENT, "value", "VERB", 2, 5),
        TableRow("Tür", T_ENT, "value", "<b>A & B</b>", 8, 11),
    )
)


# ---------- build ----------


def entities(**options):
    vis = TableVisualizer(**options)
    vis.add_type(T_ENT, feature="value")
    return vis


def test_build(cas_single_sentence):
    assert entities().build(cas_single_sentence).rows == (
        TableRow("saw", T_ENT, "value", "VERB", 2, 5),
        TableRow("dog", T_ENT, "value", "ANIMAL", 8, 11),
    )


def test_build_without_feature(cas_single_sentence):
    rows = TableVisualizer([T_ENT]).build(cas_single_sentence).rows
    assert [(r.text, r.feature, r.value) for r in rows] == [
        ("saw", None, None),
        ("dog", None, None),
    ]


def test_build_range(cas_single_sentence):
    # Partially covered annotations are left out
    rows = entities().build(cas_single_sentence, start=3).rows
    assert [r.text for r in rows] == ["dog"]
    with pytest.raises(VisualizerException, match="Invalid range"):
        entities().build(cas_single_sentence, end=99)


@pytest.mark.parametrize("sort, expected", [(True, [0, 2, 8]), (False, [2, 8, 0])])
def test_build_order(cas_single_sentence, sort, expected):
    rows = TableVisualizer([T_ENT, T_SENT], sort=sort).build(cas_single_sentence).rows
    assert [r.begin for r in rows] == expected
    assert {r.begin: r.type for r in rows} == {0: T_SENT, 2: T_ENT, 8: T_ENT}


def test_build_empty(typesystem):
    cas = Cas(typesystem=typesystem)
    cas.sofa_string = "nothing"
    with pytest.raises(VisualizerException, match="No annotations"):
        entities().build(cas)
    view = entities(strict=False).build(cas)
    assert view.rows == ()
    for fmt in view.formats():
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
    assert [r.value for r in vis.build(cas).rows] == ["X", None]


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
