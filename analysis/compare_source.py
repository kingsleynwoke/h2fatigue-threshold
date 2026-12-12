"""Audit the local solver against the author's input ZIP, without executing the ZIP."""

import ast
import hashlib
import sys
import zipfile
from pathlib import Path

from .core import ROOT

EXPECTED = "b08fb68d1dec6a5d718c8a748058500ff58228eea964f634a9ee2bdb1cc76281"


class StripDocstrings(ast.NodeTransformer):
    def without_doc(self, node):
        self.generic_visit(node)
        if ast.get_docstring(node, clean=False) is not None:
            node.body = node.body[1:]
        return node

    visit_ClassDef = without_doc
    visit_FunctionDef = without_doc
    visit_AsyncFunctionDef = without_doc
    visit_Module = without_doc


def syntax(data):
    return ast.dump(StripDocstrings().visit(ast.parse(data)), include_attributes=False)


def compare(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("Unexpected source ZIP digest")
    files = identical = python_files = 0
    docs = []
    prefix = "2_landmark2_hydrogen_fatigue/code/h2fatigue/"
    with zipfile.ZipFile(path) as z:
        names = {
            p[len(prefix) :]
            for p in z.namelist()
            if p.startswith((prefix + "h2fatigue/", prefix + "cases/"))
            and not p.endswith("/")
            and not p.endswith(".pyc")
        }
        local = {
            p.relative_to(ROOT).as_posix()
            for folder in (
                "h2fatigue",
                "cases/x65",
                "cases/x65_help",
                "cases/gradient_flow",
            )
            for p in (ROOT / folder).rglob("*")
            if p.is_file() and p.suffix != ".pyc"
        }
        assert local == names, local.symmetric_difference(names)
        for f in sorted(names):
            old = z.read(prefix + f)
            new = (ROOT / f).read_bytes()
            files += 1
            if f.endswith(".py"):
                python_files += 1
            if new == old:
                identical += 1
            elif f.endswith(".py") and syntax(old) == syntax(new):
                docs.append(f)
            else:
                raise ValueError(f"Unexpected difference in {f}")
    return files, identical, python_files, docs


if __name__ == "__main__":
    files, identical, npy, docs = compare(Path(sys.argv[1]))
    print("Original solver and existing case files checked", files)
    print("Byte-identical files", identical)
    print("Python modules checked", npy)
    print(
        "Files differing only in syntax-neutral text after excluding comments and docstrings"
    )
    print(*docs, sep="\n")
