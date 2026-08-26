"""The tree must not carry a defect one of its own mutation controls plants."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src" / "dp"
CONTROLS = Path(__file__).resolve().parents[2] / "dp-spike" / "mutation_controls.py"


def planted() -> list[tuple[str, str, str]]:
    """Every (module, planted text) pair the controls declare, read from the controls themselves.

    Returns:
        One (module, original, planted) triple per registered mutation.

    """
    tree = ast.parse(CONTROLS.read_text())
    pairs: list[tuple[str, str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "Mutation":
            module, old, new, _test = (str(ast.literal_eval(arg)) for arg in node.args)
            pairs.append((module, old, new))
    return pairs


def test_no_planted_defect_survives_in_the_tree() -> None:
    """An interrupted control run leaves its plant live, and stale bytecode lets the suite pass over it.

    The plant is a real defect the moment the run that made it dies, so the tree is asked directly
    rather than trusted to whatever a previous process cleaned up. A plant that only ADDS text
    leaves its own original in place, so presence of the plant is the whole test for that one.
    """
    if not CONTROLS.exists():
        pytest.skip(f"{CONTROLS} is absent, so no controls declare what a plant looks like")
    pairs = planted()
    assert pairs, f"{CONTROLS} declares no mutations, so this guard judges nothing"
    live = []
    for module, old, new in pairs:
        source = SRC / module
        if not source.exists():
            continue
        text = source.read_text()
        if new in text and (old not in text or old in new):
            live.append(f"{module} carries {new!r} where {old!r} belongs")
    assert not live, (
        "a mutation control's plant is still in the tree, so either a control run was killed before "
        "it could restore, or one is running RIGHT NOW and this reading is of a moving tree: " + "; ".join(live)
    )
