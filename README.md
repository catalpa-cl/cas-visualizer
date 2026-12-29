## Overview

The `cas_visualizer` library provides multiple ways to visualize Common Analysis System (CAS) annotations from [dkpro-cassis](https://github.com/dkpro-cassis/dkpro-cassis) and [Udapi](https://udapi.github.io/). It supports rendering in various formats:

- **Spans** - Labeled annotations in the text, underlined or highlighted, as HTML, SVG, PNG or Word document (DOCX)
- **Relations** - arcs between annotations, such as semantic relations or coreference chains, as HTML, SVG or PNG
- **Dependency trees** - HTML/SVG/PNG drawings, text trees and CoNLL-U
- **Constituency trees** - HTML/SVG/PNG drawings and bracket notation
- **Tables** - annotations or tokens with all their annotations, as HTML, SVG, PNG, CSV, JSON or LaTeX
- **Heatmaps** - where in a document annotations occur, as HTML, SVG or PNG

<img src="https://raw.githubusercontent.com/catalpa-cl/cas-visualizer/master/img/gallery/spans_highlight.png" width="594" alt="Highlighted spans">

<img src="https://raw.githubusercontent.com/catalpa-cl/cas-visualizer/master/img/gallery/dependencies.png" width="598" alt="Dependency tree">

See the [gallery](https://github.com/catalpa-cl/cas-visualizer/blob/master/GALLERY.md) for all styles
and the code that produces them.

Coming from version 0.2.0? The interface has changed, see the
[migration notes](https://github.com/catalpa-cl/cas-visualizer/blob/master/CHANGELOG.md#migrating-from-020).

## Quick start

```bash
pip install cas-visualizer          # or 'cas-visualizer[png]' for PNG export
```

*(see [examples](https://github.com/catalpa-cl/cas-visualizer/tree/master/examples) for complete implementations; run the snippets from the repository root)*

All visualizers work the same way: `build()` returns a *view*, which renders itself.

### 1. Spans

```python
from pathlib import Path
from cassis import load_cas_from_xmi, load_typesystem
from cas_visualizer import SpanVisualizer

ts = load_typesystem(Path('data/TypeSystem.xml'))
cas = load_cas_from_xmi(Path('data/hagen.txt.xmi'), typesystem=ts)

NE = 'de.tudarmstadt.ukp.dkpro.core.api.ner.type.NamedEntity'

# What to show
vis = SpanVisualizer()
vis.add_type(NE, feature='value')
view = vis.build(cas, start=0, end=500)

# How to show it
html = view.to_html()                    # str
html = view.to_html(style='highlight')   # colored text instead of underlines
svg = view.to_svg(width=600)             # wraps lines at this width
docx = view.to_docx()                    # bytes
view.save('spans.html')                  # format is taken from the extension
view.save('spans.docx')
view.save('spans.png', scale=3)          # needs the png extra, see below
```

In a Jupyter notebook, a view displays itself.

If a document has no matching annotations, you get the plain text. With
`SpanVisualizer([NE], strict=True)`, `build()` raises a `VisualizerException` instead. This also applies
to relations, tables (empty) and heatmaps (no colored cells). Dependency and constituency trees are
strict by default, pass `strict=False` to change that.

Overlapping annotations are stacked with `style='underline'`. With `style='highlight'`, which is
the default for DOCX, they raise an error unless you pass `allow_overlap=True`.

**Map feature values to labels and colors:**

```python
vis.add_feature(NE, feature='value', value='PERSON', label='Person', color='lightblue')
vis.add_feature(NE, feature='value', value='LOCATION', label='Location', color='lightgreen')
```

**Add your own format:**

```python
from cas_visualizer import SpanView

SpanView.register('txt', lambda view: '\n'.join(view.text[s.begin:s.end] for s in view.spans))
view.save('spans.txt')
```

### 2. Relations

Relations are drawn as arcs above the text. They come from annotations that point to a source and a
target:

```python
from cas_visualizer import RelationVisualizer

vis = RelationVisualizer()
vis.add_type('custom.Entity', feature='label')              # labels of the connected annotations
vis.add_relation('custom.Relation', feature='relationType')

view = vis.build(cas)
view.save('relations.html')
view.save('relations.png', width=600)
```

If the features have other names, pass them, as in
`vis.add_relation('webanno.custom.Relation', source='Governor', target='Dependent')`.

Relations can also come from linked lists, such as the coreference chains of DKPro Core. The members
of a chain share a number and a color:

```python
vis = RelationVisualizer()
vis.add_chain('de.tudarmstadt.ukp.dkpro.core.api.coref.type.CoreferenceChain')
view = vis.build(cas)
```

If two connected annotations are on different lines, a short arc at each of them names the other one:
`↓ Berlin` continues on a line below, `↑ Bob` on a line above.

The sample files contain no such annotations;
[relation_example.py](https://github.com/catalpa-cl/cas-visualizer/blob/master/examples/relation_example.py) creates some.

### 3. Dependency trees

```python
from cas_visualizer import DependencyVisualizer

dep_ts = load_typesystem(Path('data/dakoda_typesystem.xml'))
dep_cas = load_cas_from_xmi(Path('data/SWI03_fD_Mo107_c.xmi'), typesystem=dep_ts).get_view('ctok')

view = DependencyVisualizer(
    dep_type='org.dakoda.syntax.UDependency',
    upos_type='custom.UniversalDependencies.POS',
).build(dep_cas)

print(view.to_text())                          # text trees, color=True for terminals
svg = view.to_svg(line_color='steelblue')      # also color, background and font
view.save('trees.html')
view.save('trees.png', scale=3)                # needs the png extra, see below
view.save('trees.conllu')
```

The defaults fit DKPro Core, where `DependencyVisualizer()` is enough. Sentence, token and
dependency annotations are required; lemmas, POS tags and morphology are used if present.

### 4. Constituency trees

```python
from cas_visualizer import ConstituencyView, ConstituencyVisualizer

view = ConstituencyVisualizer().build(cas)
view.save('constituents.html')
print(view.to_text())              # bracket notation, as in the Penn Treebank

# From annotations that contain bracket notation
PENN_TREE = 'de.tudarmstadt.ukp.dkpro.core.api.syntax.type.PennTree'
view = ConstituencyVisualizer(bracket_type=PENN_TREE).build(cas)

# From the output of a parser such as Stanza, without a CAS
view = ConstituencyView.from_brackets('(S (NP (PRP I)) (VP (VBD slept)))')
svg = view.to_svg()
```

### 5. Heatmaps

One cell per token, colored if an annotation overlaps it. By default, each row is a sentence.

```python
from cas_visualizer import HeatmapVisualizer

view = HeatmapVisualizer([NE]).build(cas)
html = view.to_html(title='Named entities', cell_px=10)
svg = view.to_svg(color='#FF4500', mode='density')   # opacity by number of annotations
view.save('heatmap.png', cell_px=10)

# Ignore sentences and start a new row after 50 tokens
view = HeatmapVisualizer([NE], row_mode='flat', max_cols=50).build(cas)
```

### 6. Tables

```python
from cas_visualizer import TableVisualizer

vis = TableVisualizer()
vis.add_type(NE, feature='value')
view = vis.build(cas)

html = view.to_html()
view.save('entities.csv')          # also json and tex
df = view.to_dataframe()           # pandas
```

With `level='token'`, each row is a token and each annotation type a column. `horizontal=True` swaps
rows and columns in HTML, SVG and PNG, so that you can read the sentences:

```python
vis = TableVisualizer(level='token')
vis.add_type('de.tudarmstadt.ukp.dkpro.core.api.segmentation.type.Lemma', feature='value')
vis.add_type('custom.UniversalDependencies.POS', feature='PosValue', label='UD')
vis.add_type('custom.syntaxdot.topofield', feature='FieldValue', label='field')
view = vis.build(dep_cas)

view.save('tokens.csv')
view.save('tokens.png', horizontal=True)
```

### PNG export

PNG files are converted from SVG by [resvg](https://github.com/linebender/resvg), an optional
dependency:

```bash
pip install 'cas-visualizer[png]'
```

Text is drawn in Arial or a similar font. On servers without any of them, install Liberation Sans
(`fonts-liberation` on Debian and Ubuntu) or choose another font with `font='...'`.

---

## Architecture

- **Visualizer**: decides *what* to show. `build(cas, start, end)` collects the configured
  annotations into a view.
- **View**: plain data, independent of the CAS and of any rendering library. Offers
  `to_<format>()`, `render(format, **options)` and `save(path, **options)`.
- **Renderer**: a function `(view, **options) -> str | bytes`, registered per view class and format.

| Module | Content |
|---|---|
| `view.py` | `View` base class with the renderer registry |
| `span.py` | `SpanVisualizer`, `SpanView`, `Span` |
| `relation.py` | `RelationVisualizer`, `RelationView`, `Relation` |
| `dependency.py` | `DependencyVisualizer`, `DependencyView` and its sentences and tokens |
| `constituency.py` | `ConstituencyVisualizer`, `ConstituencyView`, `ConstituencyNode` |
| `heatmap.py` | `HeatmapVisualizer`, `HeatmapView` |
| `render/` | Renderers, and the SVG to PNG conversion |
| `table.py` | `TableVisualizer`, `TableView` |
| `_base.py` | Type, label and color configuration, helpers for `build()` |

---

## Development

### Setup

```bash
git clone https://github.com/catalpa-cl/cas-visualizer.git
cd cas-visualizer
poetry install --extras png
```

This needs Poetry 2.2 or newer. You can also use uv or pip (25.1 or newer), and then run the commands
below with `uv run` or directly instead of `poetry run`:

```bash
uv sync --extra png
pip install -e '.[png]' --group dev    # in a virtual environment
```

### Running Tests

```bash
# Run all tests
poetry run pytest

# With coverage
poetry run pytest --cov=cas_visualizer

# Specific test file
poetry run pytest tests/test_span_visualizer.py -v
```

### Code Quality

```bash
# Format code
poetry run black cas_visualizer/ tests/
poetry run isort cas_visualizer/ tests/

# Lint
poetry run flake8 cas_visualizer/ tests/

# Type check
poetry run mypy cas_visualizer/
```

### Gallery

[GALLERY.md](https://github.com/catalpa-cl/cas-visualizer/blob/master/GALLERY.md) and its images are created by a script. Run it after changing how something
looks, and commit the result:

```bash
poetry run python examples/gallery.py
```

### CI/CD

The project uses GitHub Actions for:
- **Testing** on Python 3.11, 3.12, 3.13, 3.14 (Linux, macOS, Windows)
- **Linting** with Black, isort, flake8
- **Type checking** with mypy
- **Coverage** reporting

Workflows run on every push and pull request to `master`.

---

## How to Publish

Only for maintainers:

1. Update the version in `pyproject.toml` and add the changes to `CHANGELOG.md`
2. Merge to `master` and wait for the CI
3. On the updated `master`, build and upload to PyPI:

   ```bash
   poetry publish --build
   ```
4. Tag the version:

   ```bash
   git tag v0.3.0 && git push origin v0.3.0
   ```
