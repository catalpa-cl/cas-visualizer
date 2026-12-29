import tempfile
import webbrowser
from pathlib import Path

from cas_visualizer import HeatmapVisualizer
from cas_visualizer.util import ensure_cas, ensure_typesystem

NER = "de.tudarmstadt.ukp.dkpro.core.api.ner.type.NamedEntity"

ts = ensure_typesystem(Path("data/TypeSystem.xml"))
cas = ensure_cas(Path("data/hagen.txt.xmi"), ts)
out = Path(tempfile.mkdtemp())

# One row per sentence
view = HeatmapVisualizer([NER]).build(cas)
page = view.save(out / "sentences.html", title="Named entities per sentence", cell_px=10)
webbrowser.open(page.as_uri())

# A new row after 50 tokens
view = HeatmapVisualizer([NER], row_mode="flat", max_cols=50).build(cas)
page = view.save(out / "flat.html", title="Named entities", mode="density", cell_px=5)
webbrowser.open(page.as_uri())

# For papers and slides; needs the png extra
image = view.save(out / "flat.png", mode="density", cell_px=5, scale=3)
print(f"Saved {image}")
