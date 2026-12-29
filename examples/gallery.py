"""
Creates GALLERY.md and its images in img/gallery. Run it after changing how something looks:

    python examples/gallery.py

Each function is one entry: its first docstring line is the title, the rest the description, and
its code is shown next to the result. Needs the png extra.
"""

from __future__ import annotations

import ast
import inspect
import sys
import textwrap
from pathlib import Path
from typing import Callable

from cassis import Cas

from cas_visualizer import (
    ConstituencyVisualizer,
    DependencyVisualizer,
    HeatmapVisualizer,
    RelationVisualizer,
    SpanVisualizer,
    TableVisualizer,
)
from cas_visualizer.util import ensure_cas, ensure_typesystem

ROOT = Path(__file__).parent.parent
SCALE = 2  # of the images, shown at half their size

DKPRO = "de.tudarmstadt.ukp.dkpro.core.api"
ENTITY = f"{DKPRO}.ner.type.NamedEntity"
ANOMALY = f"{DKPRO}.anomaly.type.GrammarAnomaly"
LEMMA = f"{DKPRO}.segmentation.type.Lemma"
POS = f"{DKPRO}.lexmorph.type.pos.POS"
LINK = f"{DKPRO}.coref.type.CoreferenceLink"
CHAIN = f"{DKPRO}.coref.type.CoreferenceChain"


def spans_underline(cas: Cas) -> bytes:
    """Spans, underlined

    The default style. Overlapping annotations are stacked.
    """
    vis = SpanVisualizer()
    vis.add_type(ENTITY, feature="value", color="lightgreen")
    vis.add_type(ANOMALY, label="Typo?", color="orange")
    view = vis.build(cas, start=857, end=1026)
    return view.to_png(width=600)


def spans_highlight(cas: Cas) -> bytes:
    """Spans, highlighted

    With a color for each value of a feature.
    """
    vis = SpanVisualizer()
    vis.add_type(ENTITY, feature="value", color="lightgray")
    vis.add_feature(ENTITY, "value", "LOCATION", label="Location", color="lightblue")
    vis.add_feature(ENTITY, "value", "ORGANIZATION", label="Organization", color="plum")
    view = vis.build(cas, end=403)
    return view.to_png(style="highlight", width=600)


def relations(cas: Cas) -> bytes:
    """Relations

    From annotations with a source and a target. The sample text has none, so they are created here.
    """
    Relation = cas.typesystem.create_type("custom.Relation")
    cas.typesystem.create_feature(Relation, "source", ENTITY)
    cas.typesystem.create_feature(Relation, "target", ENTITY)
    cas.typesystem.create_feature(Relation, "label", "uima.cas.String")
    places = {e.get_covered_text(): e for e in cas.select(ENTITY) if e.begin < 190}
    hagen, nrw, germany = (places[p] for p in ("Hagen", "Nordrhein-Westfalen", "Deutschland"))
    cas.add(Relation(begin=161, end=189, source=hagen, target=nrw, label="located in"))
    cas.add(Relation(begin=122, end=189, source=nrw, target=germany, label="part of"))

    vis = RelationVisualizer()
    vis.add_type(ENTITY, feature="value", color="lightblue")
    vis.add_relation("custom.Relation", feature="label")
    view = vis.build(cas, end=190)
    return view.to_png(width=760)


def relations_coreference(cas: Cas) -> bytes:
    """Coreference chains

    From linked lists. The members of a chain share a number and a color.
    """
    Link, Chain = cas.typesystem.get_type(LINK), cas.typesystem.get_type(CHAIN)
    for mentions in ([(0, 28), (135, 138), (238, 241)], [(23, 28), (161, 166)]):
        links = [Link(begin=begin, end=end) for begin, end in mentions]
        for link, following in zip(links, links[1:]):
            link.next = following
        cas.add_all([*links, Chain(first=links[0])])

    vis = RelationVisualizer()
    vis.add_chain(CHAIN)
    view = vis.build(cas, end=403)
    return view.to_png(width=600)


def dependencies(cas: Cas) -> bytes:
    """Dependency trees"""
    view = DependencyVisualizer().build(cas, start=135, end=190)
    return view.to_png()


def dependencies_text(cas: Cas) -> str:
    """Dependency trees as text

    For the terminal, where `color=True` adds colors.
    """
    view = DependencyVisualizer().build(cas, start=135, end=190)
    return view.to_text()


def constituents(cas: Cas) -> bytes:
    """Constituency trees"""
    view = ConstituencyVisualizer().build(cas, start=135, end=190)
    return view.to_png()


def constituents_text(cas: Cas) -> str:
    """Constituency trees in bracket notation"""
    view = ConstituencyVisualizer().build(cas, start=135, end=190)
    return view.to_text()


def heatmap_sentences(cas: Cas) -> bytes:
    """Heatmap, one row per sentence

    One cell per token, colored if there is an annotation.
    """
    view = HeatmapVisualizer([ENTITY]).build(cas)
    return view.to_png(cell_px=12, scale=2)


def heatmap_flat(cas: Cas) -> bytes:
    """Heatmap, continuous

    Ignores sentences. With `mode="density"`, tokens with more annotations are darker.
    """
    view = HeatmapVisualizer([ENTITY, ANOMALY], row_mode="flat", max_cols=40).build(cas)
    return view.to_png(mode="density", cell_px=12, scale=2)


def table_annotations(cas: Cas) -> bytes:
    """Table of annotations"""
    vis = TableVisualizer()
    vis.add_type(ENTITY, feature="value")
    vis.add_type(ANOMALY, feature="description")
    view = vis.build(cas, end=403)
    return view.to_png(columns=["text", "value", "begin", "end"])


def table_tokens(cas: Cas) -> bytes:
    """Table of tokens, horizontal

    One column per token, one row per annotation type. Long sentences are wrapped.
    """
    vis = TableVisualizer(level="token")
    vis.add_type(LEMMA, feature="value")
    vis.add_type(POS, feature="PosValue")
    vis.add_type(ENTITY, feature="value", label="Entity")
    view = vis.build(cas, start=135, end=403)
    return view.to_png(horizontal=True, width=700)


ENTRIES: list[Callable[[Cas], bytes | str]] = [
    spans_underline,
    spans_highlight,
    relations,
    relations_coreference,
    dependencies,
    dependencies_text,
    constituents,
    constituents_text,
    heatmap_sentences,
    heatmap_flat,
    table_annotations,
    table_tokens,
]

INTRO = """\
# Gallery

<!-- Created by examples/gallery.py, do not edit -->

The main styles, drawn from the sample text in [data/](data/). All images are PNG files; use
`to_html()` or `to_svg()` in the same way, or `save()` to write a file. Spans can also be saved as a
Word document (`save("spans.docx")`).

All snippets start with this code, run from the repository root:

```python
from cas_visualizer import *
from cas_visualizer.util import ensure_cas, ensure_typesystem
from pathlib import Path

cas = ensure_cas(Path("data/hagen.txt.xmi"), ensure_typesystem("data/TypeSystem.xml"))

"""


def load_sample() -> Cas:
    ts = ensure_typesystem(ROOT / "data" / "TypeSystem.xml")
    return ensure_cas(ROOT / "data" / "hagen.txt.xmi", ts)


def code_of(entry: Callable[[Cas], bytes | str]) -> str:
    """The code of a function, without signature, docstring and `return`."""
    source = inspect.getsource(entry)
    function = ast.parse(source).body[0]
    assert isinstance(function, ast.FunctionDef)
    first = function.body[1]  # after the docstring
    body = "\n".join(source.splitlines()[first.lineno - 1 :])
    return textwrap.dedent(body).replace("\nreturn ", "\n")


def create(root: Path) -> None:
    """Write GALLERY.md and the images below the given folder."""
    cas = load_sample()
    images = root / "img" / "gallery"
    images.mkdir(parents=True, exist_ok=True)

    names = ("DKPRO", "ENTITY", "ANOMALY", "LEMMA", "POS", "LINK", "CHAIN")
    constants = [
        line
        for line in Path(__file__).read_text(encoding="utf-8").splitlines()
        if line.split(" = ")[0] in names
    ]
    parts = [INTRO + "\n".join(constants) + "\n```"]
    for entry in ENTRIES:
        title, _, description = inspect.getdoc(entry).partition("\n\n")  # type: ignore[union-attr]
        result = entry(cas)
        if isinstance(result, bytes):
            (images / f"{entry.__name__}.png").write_bytes(result)
            width = int.from_bytes(result[16:20], "big") // SCALE
            shown = f'<img src="img/gallery/{entry.__name__}.png" width="{width}" alt="{title}">'
        else:
            shown = f"```text\n{result.rstrip()}\n```"
        parts.append(f"## {title}")
        if description:
            parts.append(description)
        parts += [f"```python\n{code_of(entry)}\n```", shown]
    (root / "GALLERY.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")


if __name__ == "__main__":
    create(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
