from pathlib import Path

from cas_visualizer import SpanVisualizer
from cas_visualizer.util import ensure_cas, ensure_typesystem

DATA = Path(__file__).parent.parent / "data"
T_ENT = "de.tudarmstadt.ukp.dkpro.core.api.ner.type.NamedEntity"

cas = ensure_cas(DATA / "hagen.txt.xmi", ensure_typesystem(DATA / "TypeSystem.xml"))

view = SpanVisualizer(types=[T_ENT]).build(cas, start=0, end=500)
view.save("spans.docx")
