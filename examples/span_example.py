import tempfile
import webbrowser
from pathlib import Path

from cas_visualizer import SpanVisualizer
from cas_visualizer.util import ensure_cas, ensure_typesystem

DATA = Path(__file__).parent.parent / "data"
T_ENT = "de.tudarmstadt.ukp.dkpro.core.api.ner.type.NamedEntity"

cas = ensure_cas(DATA / "hagen.txt.xmi", ensure_typesystem(DATA / "TypeSystem.xml"))

# What to show: use the feature "value" as label, with a fixed color for one of the values
vis = SpanVisualizer()
vis.add_type(T_ENT, feature="value")
vis.add_feature(T_ENT, feature="value", value="MISC", color="rosybrown")
view = vis.build(cas)

# How to show it: the same view can be rendered in different styles and formats
out = Path(tempfile.mkdtemp())
for style in ("underline", "highlight"):
    path = view.save(out / f"{style}.html", style=style)
    webbrowser.open(path.as_uri())

# For papers and slides; needs the png extra
image = view.save(out / "spans.png", width=600, scale=3)
print(f"Saved {image}")
