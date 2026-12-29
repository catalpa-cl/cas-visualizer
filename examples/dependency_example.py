import tempfile
import webbrowser
from pathlib import Path

from cas_visualizer import DependencyVisualizer
from cas_visualizer.util import ensure_cas, ensure_typesystem

DATA = Path(__file__).parent.parent / "data"

ts = ensure_typesystem(DATA / "dakoda_typesystem.xml")
cas = ensure_cas(DATA / "SWI03_fD_Mo107_c.xmi", ts).get_view("ctok")

# The defaults fit DKPro Core, so we only name what is specific to this corpus
vis = DependencyVisualizer(
    dep_type="org.dakoda.syntax.UDependency",
    upos_type="custom.UniversalDependencies.POS",
)
view = vis.build(cas)

# Text trees for the terminal
print(view.to_text(color=True))
print(view.to_text(attributes="form,deprel", layout="classic"))

# Files; the options are passed on to displaCy
out = Path(tempfile.mkdtemp())
view.save(out / "trees.conllu")
view.save(out / "trees.svg", options={"compact": True, "distance": 120})
view.save(out / "trees.png", scale=2)  # needs the png extra
webbrowser.open(view.save(out / "trees.html").as_uri())
