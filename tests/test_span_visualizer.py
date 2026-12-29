import re
from html import unescape
from io import BytesIO

import docx
import pytest
from cassis import Cas
from docx.enum.text import WD_COLOR_INDEX

from cas_visualizer import Span, SpanView, SpanVisualizer, View, VisualizerException
from cas_visualizer.render.span_html import _assign_rows

T_ENT = "de.tudarmstadt.ukp.dkpro.core.api.ner.type.NamedEntity"

OVERLAPPING = SpanView("I saw a dog.", (Span(2, 7, "P1", "orange"), Span(6, 11, "P2", "plum")))


def text_of(html):
    return unescape(re.sub(r"<[^>]+>", "", html.replace("<br>", "\n")))


def runs_of(data):
    return [r for p in docx.Document(BytesIO(data)).paragraphs for r in p.runs]


@pytest.fixture()
def visualizer():
    vis = SpanVisualizer()
    vis.add_type(T_ENT, feature="value")
    return vis


# ---------- build ----------


def test_build(visualizer, cas_single_sentence):
    view = visualizer.build(cas_single_sentence)
    assert view.text == "I saw a dog."
    assert [(s.begin, s.end, s.label) for s in view.spans] == [(2, 5, "VERB"), (8, 11, "ANIMAL")]


def test_build_range_crops_text_and_shifts_spans(visualizer, cas_single_sentence):
    view = visualizer.build(cas_single_sentence, start=6, end=12)
    assert view.text == "a dog."
    (span,) = view.spans
    assert view.text[span.begin : span.end] == "dog"


@pytest.mark.parametrize("start,end", [(-1, 5), (5, 2), (0, 100)])
def test_build_invalid_range(visualizer, cas_single_sentence, start, end):
    with pytest.raises(VisualizerException):
        visualizer.build(cas_single_sentence, start=start, end=end)


def test_build_colors(cas_single_sentence):
    vis = SpanVisualizer()
    vis.add_type(T_ENT, feature="value", color="steelblue")
    vis.add_feature(T_ENT, feature="value", value="VERB", label="Verb", color="orangered")
    spans = vis.build(cas_single_sentence).spans
    assert [(s.label, s.color) for s in spans] == [("Verb", "orangered"), ("ANIMAL", "steelblue")]


def test_strict(typesystem):
    cas = Cas(typesystem=typesystem)
    cas.sofa_string = "nothing here"
    with pytest.raises(VisualizerException):
        SpanVisualizer([T_ENT]).build(cas)
    view = SpanVisualizer([T_ENT], strict=False).build(cas)
    for style in ("underline", "highlight"):
        assert "nothing" in view.to_html(style=style)
    assert runs_of(view.to_docx())[0].text == "nothing here"


# ---------- html ----------


@pytest.mark.parametrize("style", ["underline", "highlight"])
def test_html_contains_text_and_labels(visualizer, cas_single_sentence, style):
    html = visualizer.build(cas_single_sentence).to_html(style=style)
    for expected in ("saw", "dog", "VERB", "ANIMAL"):
        assert expected in html


@pytest.mark.parametrize("style", ["underline", "highlight"])
def test_html_escapes_text_and_labels(style):
    html = SpanView("a <i> b", (Span(2, 5, "<b>", "plum"),)).to_html(style=style)
    assert "<i>" not in html and "<b>" not in html
    assert "&lt;i&gt;" in html and "&lt;b&gt;" in html


def test_html_highlight_overlap():
    with pytest.raises(VisualizerException, match="overlap"):
        OVERLAPPING.to_html(style="highlight")
    html = OVERLAPPING.to_html(style="highlight", allow_overlap=True)
    # Every character appears exactly once; labels follow the end of their span
    assert text_of(html) == "I saw aP1 dogP2."


def test_html_highlight_nested_spans_color():
    view = SpanView("abc", (Span(0, 3, None, "orange"), Span(0, 1, None, "plum")))
    html = view.to_html(style="highlight", allow_overlap=True)
    assert re.findall(r'class="entity" style="background: (\w+)', html) == ["plum", "orange"]


def test_html_adjacent_spans_do_not_overlap():
    view = SpanView("abcd", (Span(0, 2, None, "plum"), Span(2, 4, None, "orange")))
    assert text_of(view.to_html(style="highlight")) == "abcd"


@pytest.mark.parametrize("style", ["underline", "highlight"])
def test_html_empty_span_at_end(style):
    assert "abc" in SpanView("abc", (Span(3, 3, "X", "plum"),)).to_html(style=style)


def test_html_underline_text_and_labels():
    html = OVERLAPPING.to_html()
    # Labels are at the beginning of their span, each once; no text is duplicated
    assert text_of(html) == "I P1saw P2a dog."


def test_html_underline_rows():
    a, b, c = Span(0, 5, "A"), Span(3, 8, "B"), Span(9, 12, "C")
    assert _assign_rows(SpanView("aaaaaaaa ccc", (a, b, c))) == {a: 0, b: 1, c: 0}
    # The label of the first span is longer than its text
    a, b = Span(0, 1, "LONG-LABEL"), Span(2, 3, "B")
    assert _assign_rows(SpanView("a b", (a, b))) == {a: 0, b: 1}


def test_html_underline_colors_belong_to_spans():
    view = SpanView("ab", (Span(0, 1, "X", "plum"), Span(1, 2, "X", "orange")))
    html = view.to_html()
    assert "plum" in html and "orange" in html


def test_html_page():
    assert OVERLAPPING.to_html(page=True).startswith("<!doctype html>")
    assert not OVERLAPPING.to_html().startswith("<!doctype html>")


# ---------- docx ----------


def test_docx_highlight(visualizer, cas_single_sentence):
    runs = runs_of(visualizer.build(cas_single_sentence).to_docx())
    assert "".join(r.text for r in runs) == "I saw a dog."
    assert [r.text for r in runs if r.font.highlight_color is not None] == ["saw", "dog"]


def test_docx_underline():
    runs = runs_of(OVERLAPPING.to_docx(style="underline"))
    assert "".join(r.text for r in runs if r.font.underline) == "saw a dog"
    assert str(runs[1].font.color.rgb) == "FFA500"


def test_docx_highlight_overlap():
    with pytest.raises(VisualizerException, match="overlap"):
        OVERLAPPING.to_docx()
    runs = runs_of(OVERLAPPING.to_docx(allow_overlap=True))
    assert "".join(r.text for r in runs) == "I saw a dog."
    assert [r.font.highlight_color for r in runs if r.text == "a"] == [WD_COLOR_INDEX.PINK]


# ---------- view ----------


@pytest.mark.parametrize("fmt", ["html", "docx"])
def test_unknown_style(fmt):
    with pytest.raises(VisualizerException, match="style"):
        OVERLAPPING.render(fmt, style="bold")


def test_unsupported_format():
    with pytest.raises(VisualizerException, match="docx, html"):
        OVERLAPPING.render("svg")


def test_save(tmp_path):
    view = SpanView("Universität Hagen\n", (Span(0, 11, "ä", "plum"),))
    html = view.save(tmp_path / "a.html").read_text(encoding="utf-8")
    assert html.startswith("<!doctype html>") and "Universität" in html
    assert runs_of(view.save(str(tmp_path / "a.docx")).read_bytes())
    with pytest.raises(VisualizerException):
        view.save(tmp_path / "no_extension")


def test_jupyter_repr():
    assert OVERLAPPING._repr_html_() == OVERLAPPING.to_html()


def test_register_is_per_view_class():
    class TextView(View):
        pass

    TextView.register("txt", lambda view: "hello")
    assert TextView().render("txt") == "hello"
    assert TextView()._repr_html_() is None
    assert "txt" not in SpanView.formats()
