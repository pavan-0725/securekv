"""Attacks see only the view (Phase T12; decisions D15, CLAUDE.md §4.2).

Proposal §8: "all attacks take as input only the server's view". Every .py
under attacks/ may import the standard library, other attacks modules and
securekv.viewlog, and nothing else from the project.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ATTACKS = Path(__file__).resolve().parents[1] / "attacks"
FORBIDDEN_TEXT = "truth.jsonl"


def violations(source: str) -> list[str]:
    """Forbidden imports or ground-truth file names in one module's source."""
    found = []
    if FORBIDDEN_TEXT in source:
        found.append(f"mentions {FORBIDDEN_TEXT}")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            # "from securekv import truthlog" names the submodule in node.names
            mods = ([f"{node.module}.{a.name}" for a in node.names]
                    if node.module == "securekv" else [node.module])
        else:
            continue
        for m in mods:
            top = m.split(".")[0]
            if top in ("traces", "evaluation"):
                found.append(f"imports {m}")
            elif top == "securekv" and m != "securekv.viewlog":
                found.append(f"imports {m}")
    return found


def _attack_files() -> list[Path]:
    return sorted(ATTACKS.rglob("*.py"))


def test_attack_package_exists():
    assert len(_attack_files()) >= 6


@pytest.mark.parametrize("path", _attack_files(), ids=lambda p: str(p.relative_to(ATTACKS)))
def test_attack_module_reads_only_the_view(path):
    assert violations(path.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize(
    "src",
    [
        "import securekv.truthlog",
        "from securekv.truthlog import read_truth",
        "from securekv import truthlog",
        "from securekv import viewlog, truthlog",
        "import securekv",
        "from securekv.protocol import serve_request",
        "import traces.generate",
        "from evaluation import eval_a1",
        f"PATH = 'logs/run/{FORBIDDEN_TEXT}'",
    ],
)
def test_checker_catches_forbidden_access(src):
    assert violations(src)


@pytest.mark.parametrize(
    "src",
    ["from securekv.viewlog import read_view", "from securekv import viewlog",
     "import json", "from attacks.a1.segment import segment", "from . import segment"],
)
def test_checker_allows_view_and_stdlib(src):
    assert violations(src) == []
