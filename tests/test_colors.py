import re

import pytest
from docx.shared import RGBColor

from cas_visualizer import Relation, RelationView, Span, SpanView
from cas_visualizer.render._colors import CSS_COLORS, _contrast, _luminance, text_color

DARK, LIGHT = "#0f44b2", "lightgreen"
VIEW = SpanView("dark light", (Span(0, 4, "D", DARK), Span(5, 10, "L", LIGHT)))


@pytest.mark.parametrize(
    "background, expected",
    [
        ("#000", "#fff"),
        ("white", "#000"),
        ("Navy", "#fff"),
        ("#0F44B2", "#fff"),
        ("rgb(15, 68, 178)", "#fff"),
        ("rgb(255 255 0)", "#000"),
        ("var(--unknown)", "#000"),
    ],
)
def test_text_color(background, expected):
    assert text_color(background) == expected


def test_all_colors_are_readable():
    assert len(CSS_COLORS) == 148
    grays = [f"#{i:02x}{i:02x}{i:02x}" for i in range(256)]
    for background in [*CSS_COLORS, *grays]:
        contrast = _contrast(_luminance(background), _luminance(text_color(background)))
        assert contrast >= 4.5, background


def test_preferred_color():
    assert text_color("white", "#1f2328") == "#1f2328"
    assert text_color("navy", "#1f2328") == "#fff"
    assert text_color("white", "#eee") == "#000"
    assert text_color("white", "var(--text)") == "var(--text)"


@pytest.mark.parametrize("style", ["underline", "highlight"])
def test_html(style):
    html = VIEW.to_html(style=style)
    colors = set(re.findall(r"background: ([#\w]+); color: ([#\w]+)", html))
    assert colors == {(DARK, "#fff"), (LIGHT, "#000")}


def test_svg_underline():
    svg = VIEW.to_svg()
    assert re.search(r'fill="#fff">D<', svg) and re.search(r'fill="#000">L<', svg)
    assert re.search(r'textLength="[\d.]+">dark<', svg)  # the text itself has no background


def test_svg_highlight():
    svg = VIEW.to_svg(style="highlight", color="#1f2328")
    assert re.search(r'fill="#fff">D<', svg) and re.search(r'fill="#fff">dark<', svg)
    assert re.search(r'fill="#1f2328">L<', svg) and re.search(r'textLength="[\d.]+">light<', svg)


def test_relations():
    svg = RelationView(VIEW.text, VIEW.spans, (Relation(0, 1),)).to_svg()
    assert re.search(r'fill="#fff">D<', svg) and re.search(r'fill="#000">L<', svg)


def test_docx():
    from io import BytesIO

    from docx import Document

    view = SpanView("dark light", (Span(0, 4, None, "blue"), Span(5, 10, None, LIGHT)))
    runs = Document(BytesIO(view.to_docx())).paragraphs[0].runs
    assert [run.font.color.rgb for run in runs] == [RGBColor(255, 255, 255), None, None]
