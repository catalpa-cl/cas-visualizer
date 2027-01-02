# Changelog

## 0.3.3 (2027-01-02)

### Changed

- Underlined spans as HTML: if a label is a little longer than its word, there is more space after the
  word, instead of the next span moving down. Labels that are much longer still use another row

### Fixed

- Underlined spans as HTML are much faster for long texts. The time no longer grows with the square of
  the text length
- Underlined spans as HTML: spans that begin where another one ends, such as punctuation, no longer
  move down because of rounding errors

## 0.3.2 (2026-12-30)

### Added

- Support for Python 3.14. There is no upper limit for the Python version anymore

## 0.3.1 (2026-12-29)

### Changed

- Documents without matching annotations no longer raise an error by default. Spans and relations show
  the plain text, tables are empty and heatmaps have no colored cells, so that a single document does
  not stop the processing of many. Pass `strict=True` to get the `VisualizerException` of 0.2.0 and
  0.3.0. Dependency and constituency trees still raise it by default
- `pyproject.toml` uses the standard format, so that uv and pip can be used for development

### Fixed

- Text on dark span colors is white instead of black, in labels and highlighted text
- Heatmaps of documents without tokens can be saved as PNG

## 0.3.0 (2026-12-29)

A redesign of the interface. **Code written for 0.2.0 has to be adapted**, see
[Migrating from 0.2.0](#migrating-from-020).

All visualizers now work the same way: `build()` returns a *view*, and the view renders itself, as in
`vis.build(cas).save('spans.html')`. The [gallery](https://github.com/catalpa-cl/cas-visualizer/blob/master/GALLERY.md)
shows all styles with their code.

### Added

- `RelationVisualizer`: relations between annotations and coreference chains, as HTML, SVG or PNG (#7)
- `ConstituencyVisualizer`: constituency trees from annotations or bracket notation, as HTML, SVG, PNG
  or text
- Tables with one row per token and one column per annotation type (`level='token'`), and a horizontal
  layout for reading sentences (#4, #5)
- SVG and PNG for spans, tables and heatmaps, PNG for dependency trees. PNG needs the new extra:
  `pip install 'cas-visualizer[png]'`
- CoNLL-U export of dependency trees
- `view.save(path)`, which takes the format from the file extension
- Views display themselves in Jupyter notebooks
- `View.register()` for your own output formats
- Feature paths such as `feature='a.b'`, which follow references

### Changed

- Visualizers no longer take a type system, and options for drawing moved from the visualizer to the
  rendering methods
- Dependency trees of several sentences can be saved as one SVG
- The table of annotations has a new column `type`
- Misspelled feature names raise a `VisualizerException` instead of being ignored
- With `start` and `end`, spans show only that part of the text

### Removed

- The dependency on spaCy. Spans and dependency trees are drawn by the library itself and look
  slightly different
- `visualize()`, `render(spec, ...)` and the base class `Visualizer`

### Migrating from 0.2.0

**All visualizers**

| 0.2.0 | 0.3.0 |
|---|---|
| `SomeVisualizer(ts, ...)` | `SomeVisualizer(...)`, without the type system |
| `vis.visualize(cas, start=0, end=100)` | `vis.build(cas, start=0, end=100).to_html()` |
| `vis.visualize(cas, output_format='csv')` | `vis.build(cas).to_csv()`, or `.render('csv')` |
| `page=True` in the constructor | `view.to_html(page=True)`; `view.save('x.html')` always writes a full page |

`add_type()` and `add_feature()` have not changed.

**Spans**

| 0.2.0 | 0.3.0 |
|---|---|
| `SpacySpanVisualizer(ts, types=[...])` | `SpanVisualizer([...])` |
| `span_type='HIGHLIGHT'`, `vis.selected_span_type = 'HIGHLIGHT'` | `view.to_html(style='highlight')` |
| `vis.allow_highlight_overlap = True` | `view.to_html(style='highlight', allow_overlap=True)` |
| `DocxSpanVisualizer(ts, mode='UNDERLINE')` | `SpanVisualizer()` and `view.to_docx(style='underline')` |
| `base64.b64decode(vis.visualize(cas, output_format='docx'))` | `view.to_docx()`, which returns `bytes`, or `view.save('spans.docx')` |

**Dependency trees**

`DependencyVisualizer` replaces both visualizers and the configuration classes. For DKPro Core, it
needs no arguments.

| 0.2.0 | 0.3.0 |
|---|---|
| `SpacyDependencyVisualizer(ts, config)` | `DependencyVisualizer()` and `view.to_html()` or `view.to_svg()` |
| `UdapiDependencyVisualizer(ts, config)` | `DependencyVisualizer()` and `view.to_text()` |
| `DependencyVisualizerConfig(dep_type=..., pos_type=..., span_type=...)` | `DependencyVisualizer(dep_type, pos_type=..., sentence_type=...)` |
| `DependencyFeatureConfig(pos_value=..., dep_governor=..., dep_dependent=..., dep_label=...)` | `DependencyVisualizer(pos_feature=..., governor_feature=..., dependent_feature=..., label_feature=...)` |
| `UdapiTreeConfig(attributes=..., layout=..., indent=...)` | `view.to_text(attributes=..., layout=..., indent=...)` |

There is no replacement for `mark` and `colorize` of `UdapiTreeConfig` (`view.to_text(color=True)`
uses the default colors), nor for the displaCy `options` and `minify`.

**Tables**

| 0.2.0 | 0.3.0 |
|---|---|
| `vis.build(cas)`, a DataFrame | `vis.build(cas).to_dataframe()` |
| `default_sort=False` | `TableVisualizer(sort=False)` |
| `render_options={...}`, `default_render_options={...}` | arguments of `to_csv()`, `to_json()` and `to_latex()` |

`to_html()` no longer uses pandas and does not take its options. For those, use
`view.to_dataframe().to_html(...)`.

**Heatmaps**

| 0.2.0 | 0.3.0 |
|---|---|
| `HeatmapVisualizer(ts, token_type=..., types=[...])` | `HeatmapVisualizer([...])`; `token_type` is only needed for other tokens than those of DKPro Core |
| `mode`, `ann_alpha_max`, `unann_alpha`, `cell_px`, `width_px` in the constructor | the same arguments of `to_html()`, `to_svg()` and `to_png()` |
| `color_hex`, `unannotated_hex`, `background_hex` in the constructor | `color`, `unannotated`, `background` of the same methods |

`row_mode`, `max_cols` and `sentence_type` stay in the constructor.
