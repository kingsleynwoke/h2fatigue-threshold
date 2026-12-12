"""Phase field simulation of hydrogen-assisted fatigue crack growth in pipeline steels."""
from pathlib import Path as _Path

__version__ = "0.2.0"

DATA = _Path(__file__).resolve().parent / "data"


def resolve(path):
    """Path of a file; 'data:x65/name' points into the data shipped with the package."""
    s = str(path)
    return DATA / s[5:] if s.startswith("data:") else _Path(s)
