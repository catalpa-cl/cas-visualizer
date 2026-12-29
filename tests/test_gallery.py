import re
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


def test_gallery_is_up_to_date(tmp_path):
    """Compares texts and code. The images are not compared, as they depend on the fonts."""
    pytest.importorskip("resvg_py")
    runpy.run_path(str(ROOT / "examples" / "gallery.py"))["create"](tmp_path)

    def text(folder):
        # The exact size of images may vary
        content = (folder / "GALLERY.md").read_text(encoding="utf-8")
        return re.sub(r'width="\d+"', "", content)

    assert text(tmp_path) == text(ROOT), "Run: python examples/gallery.py"
    images = {path.name for path in (ROOT / "img" / "gallery").iterdir()}
    assert images == {path.name for path in (tmp_path / "img" / "gallery").iterdir()}
