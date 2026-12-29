## Overview

The `cas_visualizer` library provides multiple ways to visualize Common Analysis System (CAS) annotations from [dkpro-cassis](https://github.com/dkpro-cassis/dkpro-cassis) and [Udapi](https://udapi.github.io/). It supports rendering in various formats:

- **Spans** - Labeled annotations in the text, as HTML (underlined with [spaCy's displaCy](https://spacy.io/api/displacy) or highlighted) or as Word document (DOCX)
- **Dependency trees** - [displaCy](https://spacy.io/api/displacy) HTML/SVG/PNG, text trees and CoNLL-U
- **Tables** - HTML/CSV/JSON/LaTeX tabular representation of annotations
- **Heatmaps** - where in a document annotations occur, as HTML, SVG or PNG

## Quick start

*(see [examples](examples/) for complete implementations; run the snippets from the repository root)*

> The library is moving to a new interface in which `build()` returns a *view* that renders itself.
> Only tables still use `visualize()`.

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
docx = view.to_docx()                    # bytes
view.save('spans.html')                  # format is taken from the extension
view.save('spans.docx')
```

In a Jupyter notebook, a view displays itself.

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

### 2. Dependency trees

```python
from cas_visualizer import DependencyVisualizer

dep_ts = load_typesystem(Path('data/dakoda_typesystem.xml'))
dep_cas = load_cas_from_xmi(Path('data/SWI03_fD_Mo107_c.xmi'), typesystem=dep_ts).get_view('ctok')

view = DependencyVisualizer(
    dep_type='org.dakoda.syntax.UDependency',
    upos_type='custom.UniversalDependencies.POS',
).build(dep_cas)

print(view.to_text())                          # text trees, color=True for terminals
svg = view.to_svg(options={'compact': True})   # displaCy options
view.save('trees.html')
view.save('trees.png', scale=2)                # needs the png extra, see below
view.save('trees.conllu')
```

The defaults fit DKPro Core, where `DependencyVisualizer()` is enough. Sentence, token and
dependency annotations are required; lemmas, POS tags and morphology are used if present.

### 3. Heatmaps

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

### 4. Tables

```python
from cas_visualizer import TableVisualizer

table_vis = TableVisualizer(ts)
table_vis.add_type(name=NE)

csv_output = table_vis.visualize(cas, output_format='csv')
html_output = table_vis.visualize(cas, output_format='html')
```

### PNG export

PNG files are converted from SVG by [resvg](https://github.com/linebender/resvg), an optional
dependency:

```bash
pip install 'cas-visualizer[png]'
```

Dependency trees use Arial. On Linux, install a substitute such as Liberation Sans
(`fonts-liberation`) or choose another font with `options={'font': '...'}`.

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
| `dependency.py` | `DependencyVisualizer`, `DependencyView` and its sentences and tokens |
| `heatmap.py` | `HeatmapVisualizer`, `HeatmapView` |
| `render/` | Renderers, and the SVG to PNG conversion |
| `table.py` | Not converted yet (`visualize()` returns a string) |
| `_base.py` | Type, label and color configuration; base class of the table visualizer |

---

## Development

### Setup

```bash
git clone https://github.com/zesch/cas-visualizer.git
cd cas-visualizer
poetry install --extras png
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

# Or use pre-commit hooks
pre-commit install
pre-commit run --all-files
```

### CI/CD

The project uses GitHub Actions for:
- **Testing** on Python 3.11, 3.12, 3.13 (Linux, macOS, Windows)
- **Linting** with Black, isort, flake8
- **Type checking** with mypy
- **Coverage** reporting

Workflows run on every push and pull request to `master`.

---

## How to Publish

Only for maintainers:

1. Update version in `pyproject.toml`
2. Run `poetry build`
3. Push to GitHub - CI/CD will handle the rest (when release automation is configured)

Or manually:
```bash
poetry publish
```