"""Checks on the standalone companion notebook."""

import json
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/Paper_2.ipynb"


def test_notebook_syntax():
    doc = json.loads(NOTEBOOK.read_text())
    for cell in doc["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), str(NOTEBOOK), "exec")


def test_notebook_uses_local_inputs():
    text = NOTEBOOK.read_text()
    assert "analysis.reproduce" in text
    assert "GH_TOKEN" not in text and "github.com" not in text
