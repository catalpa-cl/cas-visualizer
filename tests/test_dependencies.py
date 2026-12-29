import subprocess
import sys


def test_import_is_light():
    """Large or optional libraries are only imported by the renderers that need them."""
    code = (
        "import sys, cas_visualizer; "
        "print([m for m in ('spacy', 'pandas', 'udapi', 'docx', 'resvg_py') if m in sys.modules])"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.stdout.strip() == "[]", result.stderr
