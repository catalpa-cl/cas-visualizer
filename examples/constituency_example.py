import tempfile
import webbrowser
from pathlib import Path

from cas_visualizer import ConstituencyView, ConstituencyVisualizer
from cas_visualizer.util import ensure_cas, ensure_typesystem

DATA = Path(__file__).parent.parent / "data"

cas = ensure_cas(DATA / "hagen.txt.xmi", ensure_typesystem(DATA / "TypeSystem.xml"))
view = ConstituencyVisualizer().build(cas)

out = Path(tempfile.mkdtemp())
view.save(out / "trees.txt")  # bracket notation
view.save(out / "trees.png", scale=3)  # needs the png extra
webbrowser.open(view.save(out / "trees.html").as_uri())

# Output of a parser in bracket notation, without a CAS
view = ConstituencyView.from_brackets("(ROOT (S (NP (PRP I)) (VP (VBD saw) (NP (DT a) (NN dog)))))")
view.save(out / "sentence.svg")
print(view.to_text())
