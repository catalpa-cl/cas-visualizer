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

# One column per token, one row per annotation type
vis = TableVisualizer(level="token")
vis.add_type(f"{DKPRO}.segmentation.type.Lemma", feature="value")
vis.add_type(f"{DKPRO}.lexmorph.type.pos.POS", feature="PosValue")
vis.add_type(f"{DKPRO}.ner.type.NamedEntity", feature="value", label="Entity")
view = vis.build(cas)
view.save(out / "tokens.csv")
webbrowser.open(view.save(out / "tokens.html", horizontal=True).as_uri())
