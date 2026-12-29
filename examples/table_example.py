import tempfile
import webbrowser
from pathlib import Path

from cas_visualizer import TableVisualizer
from cas_visualizer.util import ensure_cas, ensure_typesystem

DATA = Path(__file__).parent.parent / "data"
DKPRO = "de.tudarmstadt.ukp.dkpro.core.api"

cas = ensure_cas(DATA / "hagen.txt.xmi", ensure_typesystem(DATA / "TypeSystem.xml"))

vis = TableVisualizer()
vis.add_type(f"{DKPRO}.ner.type.NamedEntity", feature="value")
vis.add_type(f"{DKPRO}.anomaly.type.GrammarAnomaly", feature="description")
view = vis.build(cas)

# Further analysis with pandas
print(view.to_dataframe()["value"].value_counts())

# Files; the options are passed on to pandas
out = Path(tempfile.mkdtemp())
view.save(out / "annotations.csv", sep=";")
view.save(out / "annotations.tex")
webbrowser.open(view.save(out / "annotations.html").as_uri())
