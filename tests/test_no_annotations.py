"""Documents without matching annotations are a normal case and can be rendered to all formats."""

import pytest
from cassis import Cas, load_dkpro_core_typesystem

from cas_visualizer import (
    HeatmapVisualizer,
    RelationVisualizer,
    SpanVisualizer,
    TableVisualizer,
    VisualizerException,
)

DKPRO = "de.tudarmstadt.ukp.dkpro.core.api"
ENTITY = f"{DKPRO}.ner.type.NamedEntity"


def relation_visualizer(types, **options):
    vis = RelationVisualizer(types, **options)
    vis.add_chain()
    return vis


VISUALIZERS = {
    "spans": SpanVisualizer,
    "relations": relation_visualizer,
    "table": TableVisualizer,
    "token table": lambda types, **options: TableVisualizer(types, level="token", **options),
    "heatmap": HeatmapVisualizer,
    "flat heatmap": lambda types, **options: HeatmapVisualizer(types, row_mode="flat", **options),
}


def create_cas(text):
    ts = load_dkpro_core_typesystem()
    cas = Cas(ts)
    cas.sofa_string = text
    if text:
        cas.add(ts.get_type(f"{DKPRO}.segmentation.type.Sentence")(begin=0, end=len(text)))
        for begin, end in ((0, 5), (6, 12)):
            cas.add(ts.get_type(f"{DKPRO}.segmentation.type.Token")(begin=begin, end=end))
    return cas


@pytest.mark.parametrize("text", ["Alice sleeps", ""])
@pytest.mark.parametrize("name", VISUALIZERS)
def test_default_renders_all_formats(name, text):
    view = VISUALIZERS[name]([ENTITY]).build(create_cas(text))
    for output_format in view.formats():
        if output_format == "png":
            pytest.importorskip("resvg_py")
        assert view.render(output_format) is not None


@pytest.mark.parametrize("name", VISUALIZERS)
def test_strict_raises(name):
    with pytest.raises(VisualizerException, match="No "):
        VISUALIZERS[name]([ENTITY], strict=True).build(create_cas("Alice sleeps"))


@pytest.mark.parametrize("name", ["spans", "relations"])
def test_text_is_shown(name):
    view = VISUALIZERS[name]([ENTITY]).build(create_cas("Alice sleeps"))
    assert view.text == "Alice sleeps"
    assert "Alice" in view.to_html()
