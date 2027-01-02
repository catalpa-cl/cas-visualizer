import re
import struct
import xml.etree.ElementTree as ET
from html import unescape
from io import BytesIO

import docx
import pytest
from cassis import Cas
from docx.enum.text import WD_COLOR_INDEX

from cas_visualizer import Span, SpanView, SpanVisualizer, View, VisualizerException
from cas_visualizer.render import span_html
from cas_visualizer.render._text_width import text_width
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
        SpanVisualizer([T_ENT], strict=True).build(cas)
    view = SpanVisualizer([T_ENT]).build(cas)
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
    assert _assign_rows(SpanView("aaaaaaaa ccc", (a, b, c)))[0] == {a: 0, b: 1, c: 0}
    # The label of the first span is much longer than its text
    a, b = Span(0, 1, "LONG-LABEL"), Span(2, 3, "B")
    assert _assign_rows(SpanView("a b", (a, b))) == ({a: 0, b: 1}, {})


def test_html_underline_gap_for_label():
    # The label O430 is a little longer than "old" and the space after it
    view = SpanView(
        "The old lighthouse", (Span(0, 3, "T000"), Span(4, 7, "O430"), Span(8, 18, "L232"))
    )
    rows, gaps = _assign_rows(view)
    assert set(rows.values()) == {0}
    assert list(gaps) == [8] and 0 < gaps[8] < 10
    html = view.to_html()
    assert html.count("padding-right") == 1
    assert text_of(html) == "T000The O430old L232lighthouse"


def test_html_underline_gap_within_another_span():
    # The outer line gets longer as well, so the last span does not fit next to it
    outer, old, man, last = Span(0, 7), Span(0, 2, "LABEL"), Span(3, 7), Span(6, 9, "X")
    rows, gaps = _assign_rows(SpanView("an oldman", (outer, old, man, last)))
    assert rows == {outer: 0, old: 1, man: 1, last: 2}
    assert list(gaps) == [3]


def test_html_underline_gap_moves_labels_of_spans_with_same_begin():
    # The gap before "b" is needed for LABEL, but also moves NOUNS, which is then in the way of Y
    spans = (Span(0, 1), Span(0, 1, "LABEL"), Span(2, 3, "NOUNS"), Span(2, 3, "X"), Span(4, 5, "Y"))
    rows, gaps = _assign_rows(SpanView("a b c", spans))
    assert [rows[span] for span in spans] == [0, 1, 0, 1, 0]
    alone = _assign_rows(SpanView("b c", (Span(0, 1, "NOUNS"), Span(2, 3, "Y"))))[1]
    assert gaps[4] == pytest.approx(alone[2])


@pytest.mark.parametrize("text", ["ab", "a\nb"])
def test_html_underline_no_gap_without_space(text):
    a, b = Span(0, 1, "LABEL"), Span(len(text) - 1, len(text), "X")
    assert _assign_rows(SpanView(text, (a, b))) == ({a: 0, b: 1}, {})


def test_html_underline_touching_spans_share_a_row():
    text = "Wir konnten lange schwimmen, weil das Wasser warm war. Dann wollten wir dort wohnen."
    spans = tuple(Span(m.start(), m.end()) for m in re.finditer(r"\w+|[.,]", text))
    rows, gaps = _assign_rows(SpanView(text, spans))
    assert set(rows.values()) == {0} and not gaps


def test_html_underline_rows_measure_text_once(monkeypatch):
    measured = []

    def count_characters(text, size, **kwargs):
        measured.append(len(text))
        return text_width(text, size, **kwargs)

    monkeypatch.setattr(span_html, "text_width", count_characters)
    text = "word " * 200
    spans = tuple(Span(i, i + 4, None, "red") for i in range(0, len(text), 5))
    assert set(_assign_rows(SpanView(text, spans))[0].values()) == {0}
    assert sum(measured) <= 2 * len(text)  # before the spans, and the spans themselves


def test_html_underline_colors_belong_to_spans():
    view = SpanView("ab", (Span(0, 1, "X", "plum"), Span(1, 2, "X", "orange")))
    html = view.to_html()
    assert "plum" in html and "orange" in html


def test_html_page():
    assert OVERLAPPING.to_html(page=True).startswith("<!doctype html>")
    assert not OVERLAPPING.to_html().startswith("<!doctype html>")


# ---------- svg and png ----------


def elements(svg, tag):
    return list(ET.fromstring(svg).iter("{http://www.w3.org/2000/svg}" + tag))


def lines_of(svg):
    """Texts by line, without labels."""
    lines = {}
    for text in elements(svg, "text"):
        if text.get("font-weight") is None:
            lines.setdefault(float(text.get("y")), []).append(text.text)
    return [lines[y] for y in sorted(lines)]


def labels_of(svg):
    return [t.text for t in elements(svg, "text") if t.get("font-weight") == "bold"]


@pytest.mark.parametrize("style", ["underline", "highlight"])
def test_svg_text_and_labels(style):
    svg = OVERLAPPING.to_svg(style=style, allow_overlap=True)
    assert "".join(lines_of(svg)[0]) == "Isawadog."
    assert labels_of(svg) == ["P1", "P2"]


def test_svg_highlight_overlap():
    with pytest.raises(VisualizerException, match="overlap"):
        OVERLAPPING.to_svg(style="highlight")


@pytest.mark.parametrize("style", ["underline", "highlight"])
def test_svg_wraps_at_words(style):
    text = "one two three four five six seven eight nine ten"
    view = SpanView(text, (Span(4, 33, "LABEL", "plum"),))
    svg = view.to_svg(style=style, width=130)
    lines = lines_of(svg)
    assert len(lines) > 2
    assert [word for line in lines for word in line] == text.split()
    assert labels_of(svg) == ["LABEL"]  # only once, although the span has several lines
    assert float(ET.fromstring(svg).get("width")) <= 130


@pytest.mark.parametrize("style", ["underline", "highlight"])
def test_svg_breaks_long_words(style):
    svg = SpanView("x" * 100, (Span(0, 100, None, "plum"),)).to_svg(style=style, width=100)
    lines = lines_of(svg)
    assert len(lines) > 5
    assert sum(len(line) for line in lines) == 100
    assert float(ET.fromstring(svg).get("width")) <= 100


def test_svg_whitespace():
    svg = SpanView("a  b\n\n c \n", (Span(1, 7, "X"),)).to_svg()
    assert lines_of(svg) == [["a", "b"], ["c"]]
    x = {text.text: text.get("x") for text in elements(svg, "text")}
    assert x["a"] == x["c"]


def test_svg_label_of_span_starting_at_line_break():
    svg = SpanView("a\nb", (Span(1, 3, "X", "plum"),)).to_svg()
    assert labels_of(svg) == ["X"]


def test_svg_equal_spans_get_two_rows():
    svg = SpanView("abc", (Span(0, 3, "X", "plum"), Span(0, 3, "X", "plum"))).to_svg()
    assert len({t.get("y") for t in elements(svg, "text") if t.text == "X"}) == 2


def test_svg_escapes():
    svg = SpanView("a <i> b", (Span(2, 5, "<b>", '"<'),)).to_svg(color='"><script>')
    assert "<script>" not in svg
    assert labels_of(svg) == ["<b>"]


def test_svg_empty_text():
    ET.fromstring(SpanView("", ()).to_svg())


@pytest.mark.parametrize("options", [{"width": 10}, {"font_size": 0}])
def test_svg_invalid_options(options):
    with pytest.raises(VisualizerException):
        OVERLAPPING.to_svg(**options)


def test_png(tmp_path):
    pytest.importorskip("resvg_py")
    data = OVERLAPPING.save(tmp_path / "spans.png", scale=3).read_bytes()
    svg = ET.fromstring(OVERLAPPING.to_svg())
    size = [float(svg.get(name)) * 3 for name in ("width", "height")]
    assert struct.unpack(">II", data[16:24]) == pytest.approx(size, abs=1)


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


@pytest.mark.parametrize("fmt", ["html", "docx", "svg", "png"])
def test_unknown_style(fmt):
    with pytest.raises(VisualizerException, match="style"):
        OVERLAPPING.render(fmt, style="bold")


def test_unsupported_format():
    with pytest.raises(VisualizerException, match="docx, html, png, svg"):
        OVERLAPPING.render("xlsx")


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
