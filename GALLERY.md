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

DKPRO = "de.tudarmstadt.ukp.dkpro.core.api"
ENTITY = f"{DKPRO}.ner.type.NamedEntity"
ANOMALY = f"{DKPRO}.anomaly.type.GrammarAnomaly"
LEMMA = f"{DKPRO}.segmentation.type.Lemma"
POS = f"{DKPRO}.lexmorph.type.pos.POS"
LINK = f"{DKPRO}.coref.type.CoreferenceLink"
CHAIN = f"{DKPRO}.coref.type.CoreferenceChain"
```

## Spans, underlined

The default style. Overlapping annotations are stacked.

```python
vis = SpanVisualizer()
vis.add_type(ENTITY, feature="value", color="lightgreen")
vis.add_type(ANOMALY, label="Typo?", color="orange")
view = vis.build(cas, start=857, end=1026)
view.to_png(width=600)
```

<img src="img/gallery/spans_underline.png" width="580" alt="Spans, underlined">

## Spans, highlighted

With a color for each value of a feature.

```python
vis = SpanVisualizer()
vis.add_type(ENTITY, feature="value", color="lightgray")
vis.add_feature(ENTITY, "value", "LOCATION", label="Location", color="lightblue")
vis.add_feature(ENTITY, "value", "ORGANIZATION", label="Organization", color="plum")
view = vis.build(cas, end=403)
view.to_png(style="highlight", width=600)
```

<img src="img/gallery/spans_highlight.png" width="594" alt="Spans, highlighted">

## Relations

From annotations with a source and a target. The sample text has none, so they are created here.

```python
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
view.to_png(width=760)
```

<img src="img/gallery/relations.png" width="737" alt="Relations">

## Coreference chains

From linked lists. The members of a chain share a number and a color.

```python
Link, Chain = cas.typesystem.get_type(LINK), cas.typesystem.get_type(CHAIN)
for mentions in ([(0, 28), (135, 138), (238, 241)], [(23, 28), (161, 166)]):
    links = [Link(begin=begin, end=end) for begin, end in mentions]
    for link, following in zip(links, links[1:]):
        link.next = following
    cas.add_all([*links, Chain(first=links[0])])

vis = RelationVisualizer()
vis.add_chain(CHAIN)
view = vis.build(cas, end=403)
view.to_png(width=600)
```

<img src="img/gallery/relations_coreference.png" width="595" alt="Coreference chains">

## Dependency trees

```python
view = DependencyVisualizer().build(cas, start=135, end=190)
view.to_png()
```

<img src="img/gallery/dependencies.png" width="598" alt="Dependency trees">

## Dependency trees as text

For the terminal, where `color=True` adds colors.

```python
view = DependencyVisualizer().build(cas, start=135, end=190)
view.to_text()
```

```text
# sent_id = 1
# text = Ihr Sitz befindet sich in Hagen in Nordrhein-Westfalen.
──┮
  │     ╭──╼ 1 Ihr                 ihr                 PRON  PPOSAT det
  │  ╭──┶    2 Sitz                sitz                NOUN  NN     nsubj
  ╰──┾       3 befindet            befinden            VERB  VVFIN  root
     ┡──╼    4 sich                sich                PRON  PRF    dobj
     │  ╭──╼ 5 in                  in                  ADP   APPR   case
     ┡──┶    6 Hagen               hagen               PROPN NE     nmod:in
     │  ╭──╼ 7 in                  in                  ADP   APPR   case
     ┡──┶    8 Nordrhein-Westfalen nordrhein-westfalen PROPN NE     nmod:in
     ╰──╼    9 .                   --                  PUNCT $.     punct
```

## Constituency trees

```python
view = ConstituencyVisualizer().build(cas, start=135, end=190)
view.to_png()
```

<img src="img/gallery/constituents.png" width="531" alt="Constituency trees">

## Constituency trees in bracket notation

```python
view = ConstituencyVisualizer().build(cas, start=135, end=190)
view.to_text()
```

```text
(ROOT
  (S
    (NP (PPOSAT Ihr) (NN Sitz))
    (VVFIN befindet)
    (PRF sich)
    (PP (APPR in) (NE Hagen))
    (PP (APPR in) (NE Nordrhein-Westfalen))
    ($. .)))
```

## Heatmap, one row per sentence

One cell per token, colored if there is an annotation.

```python
view = HeatmapVisualizer([ENTITY]).build(cas)
view.to_png(cell_px=12, scale=2)
```

<img src="img/gallery/heatmap_sentences.png" width="372" alt="Heatmap, one row per sentence">

## Heatmap, continuous

Ignores sentences. With `mode="density"`, tokens with more annotations are darker.

```python
view = HeatmapVisualizer([ENTITY, ANOMALY], row_mode="flat", max_cols=40).build(cas)
view.to_png(mode="density", cell_px=12, scale=2)
```

<img src="img/gallery/heatmap_flat.png" width="480" alt="Heatmap, continuous">

## Table of annotations

```python
vis = TableVisualizer()
vis.add_type(ENTITY, feature="value")
vis.add_type(ANOMALY, feature="description")
view = vis.build(cas, end=403)
view.to_png(columns=["text", "value", "begin", "end"])
```

<img src="img/gallery/table_annotations.png" width="460" alt="Table of annotations">

## Table of tokens, horizontal

One column per token, one row per annotation type. Long sentences are wrapped.

```python
vis = TableVisualizer(level="token")
vis.add_type(LEMMA, feature="value")
vis.add_type(POS, feature="PosValue")
vis.add_type(ENTITY, feature="value", label="Entity")
view = vis.build(cas, start=135, end=403)
view.to_png(horizontal=True, width=700)
```

<img src="img/gallery/table_tokens.png" width="696" alt="Table of tokens, horizontal">
