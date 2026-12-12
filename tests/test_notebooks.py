"""The Colab notebooks: valid JSON, and the same setup cell in every run notebook."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def code_cells(name):
    d = json.loads((ROOT / "notebooks" / name).read_text())
    return ["".join(c["source"]) for c in d["cells"] if c["cell_type"] == "code"]


def test_run_notebooks_share_one_setup_cell():
    first = [code_cells(n)[0] for n in ("1_run.ipynb", "2_verify.ipynb")]
    assert first[0] == first[1]
    assert "drive.mount" in first[0] and "pip install" in first[0] and "fenicsx-install" in first[0]
    assert "!git" not in first[0], "git steps must stop on failure, so they run through run()"


def test_setup_notebook_installs_the_same_way():
    setup = "\n".join(code_cells("0_setup.ipynb"))
    shared = code_cells("1_run.ipynb")[0]
    for line in ("fenicsx-install-release-real.sh", "gmsh-install.sh", "switch -q --detach FETCH_HEAD", "TOKEN_HELP"):
        assert line in setup and line in shared
