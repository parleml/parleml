# SPDX-License-Identifier: MIT
"""Where the preset check's scripts find the harness and TabArena's suite: beside them in one folder (this folder, or a
copy of it), or under a larger tree that holds this folder as ``delivery/public-repo/benchmarks``."""
from __future__ import annotations

from pathlib import Path

SUITE = "tabarena24.json"


def places(root: Path) -> tuple[list[Path], Path]:
    """The folders to import the harness from, and the suite's file, under ``root``: a folder that holds the harness's
    modules and ``suites`` beside the scripts, or a tree that holds that folder as
    ``delivery/public-repo/benchmarks``."""
    public = root / "delivery" / "public-repo" / "benchmarks"
    if public.is_dir():
        return [public], public / "suites" / SUITE
    return [root], root / "suites" / SUITE


def is_checkout(root: Path) -> bool:
    """Whether ``root`` is such a tree (and not a folder of the scripts alone)."""
    return (root / "delivery" / "public-repo" / "benchmarks").is_dir()
