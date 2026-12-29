import struct
import xml.etree.ElementTree as ET

import pytest
from cassis import Cas

from cas_visualizer import HeatmapView, HeatmapVisualizer, VisualizerException
from tests.fixtures import typesystem  # noqa: F401

T_ENT = "de.tudarmstadt.ukp.dkpro.core.api.ner.type.NamedEntity"
T_SENT = "de.tudarmstadt.ukp.dkpro.core.api.segmentation.type.Sentence"
T_TOKEN = "de.tudarmstadt.ukp.dkpro.core.api.segmentation.type.Token"
SVG = "{http://www.w3.org/2000/svg}"

VIEW = HeatmapView(((0, 1, 1, 0), (2,)))


@pytest.fixture()
def cas(typesystem):  # noqa: F811
    """Sentences of two and three tokens; one entity covers the 2nd to 3rd, one the 3rd token."""
    cas = Cas(typesystem=typesystem)
    cas.sofa_string = "aa bb cc dd ee"
    for begin in (0, 3, 6, 9, 12):
        cas.add(typesystem.get_type(T_TOKEN)(begin=begin, end=begin + 2))
    for begin, end in ((0, 5), (6, 14)):
        cas.add(typesystem.get_type(T_SENT)(begin=begin, end=end))
    cas.add(typesystem.get_type(T_ENT)(begin=3, end=8, value="X"))
    cas.add(typesystem.get_type(T_ENT)(begin=6, end=7, value="X"))
    return cas


# ---------- build ----------


def test_build_sentence_rows(cas):
    # The entity crossing the sentence boundary counts in both sentences
    assert HeatmapVisualizer([T_ENT]).build(cas).rows == ((0, 1), (2, 0, 0))


def test_build_flat_rows(cas):
    vis = HeatmapVisualizer([T_ENT], row_mode="flat", max_cols=4)
    assert vis.build(cas).rows == ((0, 1, 2, 0), (0,))


def test_build_range(cas):
    assert HeatmapVisualizer([T_ENT]).build(cas, start=6).rows == ((2, 0, 0),)
    flat = HeatmapVisualizer([T_ENT], row_mode="flat")
    assert flat.build(cas, start=3, end=11).rows == ((1, 2, 0),)
    with pytest.raises(VisualizerException, match="Invalid range"):
        flat.build(cas, end=99)


def test_build_flat_needs_no_sentences(cas):
    vis = HeatmapVisualizer([T_ENT], row_mode="flat", sentence_type="missing")
    assert vis.build(cas).rows
    with pytest.raises(VisualizerException, match="missing"):
        HeatmapVisualizer([T_ENT], sentence_type="missing").build(cas)


@pytest.mark.parametrize("row_mode", ["flat", "sentence"])
def test_build_empty(typesystem, row_mode):  # noqa: F811
    empty = Cas(typesystem=typesystem)
    empty.sofa_string = ""
    with pytest.raises(VisualizerException):
        HeatmapVisualizer([T_ENT], row_mode=row_mode).build(empty)
    view = HeatmapVisualizer([T_ENT], row_mode=row_mode, strict=False).build(empty)
    assert view.rows == ()
    ET.fromstring(view.to_svg())


def test_build_no_annotations(cas):
    with pytest.raises(VisualizerException, match="No annotations"):
        HeatmapVisualizer([T_ENT], row_mode="flat").build(cas, start=9)


def test_build_no_types(cas):
    with pytest.raises(VisualizerException, match="No annotation types"):
        HeatmapVisualizer(strict=False).build(cas)


@pytest.mark.parametrize("options", [{"row_mode": "x"}, {"max_cols": 0}])
def test_invalid_configuration(options):
    with pytest.raises(VisualizerException):
        HeatmapVisualizer([T_ENT], **options)


# ---------- SVG ----------


def paths(svg):
    return {
        (p.get("fill"), float(p.get("fill-opacity"))): p.get("d")
        for p in ET.fromstring(svg).iter(f"{SVG}path")
    }


def test_svg_binary():
    svg = VIEW.to_svg(cell_px=10)
    root = ET.fromstring(svg)
    assert (root.get("width"), root.get("height")) == ("40", "20")
    assert paths(svg) == {
        ("#00BAFF", 0.25): "M0 0h10v10h-10zM30 0h10v10h-10z",
        ("#FF4500", 0.9): "M10 0h20v10h-20zM0 10h10v10h-10z",
    }


def test_svg_density():
    assert set(paths(VIEW.to_svg(mode="density"))) == {
        ("#00BAFF", 0.25),
        ("#FF4500", 0.5),
        ("#FF4500", 0.9),
    }


@pytest.mark.parametrize("width_px, expected", [(20, "20"), (400, "40"), (2, "4")])
def test_svg_width_limit(width_px, expected):
    assert ET.fromstring(VIEW.to_svg(cell_px=10, width_px=width_px)).get("width") == expected


def test_svg_colors():
    assert ("red", 0.9) in paths(VIEW.to_svg(color="red", unannotated="silver"))
    with pytest.raises(VisualizerException, match="unannotated"):
        VIEW.to_svg(color="red")
    ET.fromstring(VIEW.to_svg(background='"><script>'))


@pytest.mark.parametrize(
    "options",
    [{"mode": "x"}, {"cell_px": 0}, {"width_px": 0}, {"unann_alpha": 0}, {"ann_alpha_max": 2}],
)
def test_svg_invalid_options(options):
    with pytest.raises(VisualizerException):
        VIEW.to_svg(**options)


# ---------- HTML and PNG ----------


def test_html():
    html = VIEW.to_html(title="A & B", cell_px=5)
    assert "A &amp; B" in html
    assert VIEW.to_svg(cell_px=5) in html
    assert "<script" not in html
    assert VIEW.to_html(page=True).startswith("<!doctype html>")


def test_png(tmp_path):
    pytest.importorskip("resvg_py")
    path = VIEW.save(tmp_path / "heatmap.png", cell_px=10, scale=2)
    data = path.read_bytes()
    assert data.startswith(b"\x89PNG")
    assert struct.unpack(">II", data[16:24]) == (80, 40)


def test_png_of_empty_view():
    pytest.importorskip("resvg_py")
    with pytest.raises(VisualizerException, match="Cannot convert"):
        HeatmapView(()).to_png()
