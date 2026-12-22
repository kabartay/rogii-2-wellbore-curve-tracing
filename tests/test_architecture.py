"""Dependency rule: each layer imports only itself and layers inside it.

``domain`` is numpy-only; ``tracing`` adds scipy and scikit-image; ``models`` adds torch (and scipy, for RowNet's
slot matching, and timm, for its pretrained encoder; Kaggle images ship both); ``kernel`` (the Kaggle entry point)
adds pandas and PIL. Only ``domain``, ``models`` and ``kernel`` ship in the kernel.
"""

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "wct"
ALLOWED = {
    "domain": {"domain"},
    "tracing": {"domain", "tracing"},
    "models": {"domain", "models"},
    "kernel": {"domain", "models", "kernel"},
    "application": {"domain", "application"},
    "adapters": {"domain", "tracing", "application", "adapters", "kernel"},
    "interfaces": {"domain", "tracing", "application", "adapters", "kernel", "interfaces"},
}
THIRD_PARTY = {
    "domain": {"numpy"},
    "tracing": {"numpy", "scipy", "skimage"},
    "models": {"numpy", "scipy", "torch", "timm"},
    "kernel": {"numpy", "torch", "pandas", "PIL"},
    "application": {"numpy"},
}
STDLIB = set(sys.stdlib_module_names)


def _imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


@pytest.mark.parametrize("layer", sorted(ALLOWED))
def test_layer_imports(layer):
    files = list((ROOT / layer).rglob("*.py"))
    assert files, f"layer {layer} has no module"
    for path in files:
        for name in _imports(path):
            parts = name.split(".")
            if parts[0] == "wct":
                assert len(parts) > 1, f"{path} imports the wct package root"
                assert parts[1] in ALLOWED[layer], f"{path} imports {name}"
            elif layer in THIRD_PARTY:
                assert parts[0] in STDLIB | THIRD_PARTY[layer], f"{path} imports {name}"


def test_every_module_has_a_docstring():
    for path in ROOT.rglob("*.py"):
        assert ast.get_docstring(ast.parse(path.read_text())), f"{path} has no module docstring"
