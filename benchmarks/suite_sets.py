# SPDX-License-Identifier: MIT
"""A suite as the comparisons read it (:func:`read_suite`): a suite file of ``suites/``, or a set of suites
(``suites/all36.json``) read as one suite, so one command runs every kind of table and one report reads them.

A set names its suites as ``groups``, each with the title its tables have in a report::

    {"name": "all36", "description": "...",
     "groups": [{"suite": "tabarena24.json", "title": "Numeric and categorical tables"}, ...]}

Read as one suite, a set holds each table once. A table two of its suites share (the same name, the same revision of
the same files and the same digest of the table) is the entry of the first group that has it: its fits run once, and
every group that has the table reads them. Two suites that give one name to two different tables are refused. Every
entry carries its own suite's loader (``"loader"``), so each table is read exactly as its own suite reads it.

A report reads the groups back from the same file (:func:`groups`): the tables of each group by name, a table in
every group that has it. An entry that reads a table the suite already holds in another way (``"reading_of"``: the
other entry's name, the same rows with other roles declared) counts in its group's row only: a row over all tables
leaves it out (:func:`second_readings`), so each table weighs once."""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = ["fetched", "groups", "read_suite", "second_readings"]

#: What pins an entry's data: a table of the mirror by its revision, path and digests, a table read from its own
#: files by those files.
_PINS = ("revision", "path", "sha256", "files")


def read_suite(path: Path) -> dict[str, Any]:
    """The suite at ``path``; a set of suites as one suite, each table once (the module's text)."""
    suite = json.loads(Path(path).read_text(encoding="utf-8"))
    if "groups" not in suite:
        return suite
    if "datasets" in suite:
        raise SystemExit(f"{Path(path).name}: a set of suites names its suites (groups), not tables of its own")
    datasets: dict[str, dict[str, Any]] = {}
    for group, member in _members(Path(path), suite):
        for entry in member["datasets"]:
            first = datasets.setdefault(entry["name"], {**entry, "loader": member.get("loader")})
            if _pins(first) != _pins(entry):
                raise SystemExit(f"{Path(path).name}: {group['suite']} gives the name {entry['name']!r} to another "
                                 f"table than an earlier suite of the set")
    return {**suite, "datasets": list(datasets.values())}


def groups(path: Path) -> list[dict[str, Any]]:
    """The groups of tables a report shows apart: each suite of the set at ``path`` as its ``title`` and the names
    of its tables (a table of two suites is in both); a plain suite is one group, titled by its name. A group that
    holds a second reading of a table names it under ``again``, with the entry it reads again."""
    suite = json.loads(Path(path).read_text(encoding="utf-8"))
    members = [(group["title"], member) for group, member in _members(Path(path), suite)] if "groups" in suite \
        else [(suite["name"], suite)]
    return [{"title": title, "datasets": [e["name"] for e in member["datasets"]], **_again(member)}
            for title, member in members]


def second_readings(path: Path) -> dict[str, str]:
    """The entries of the suite or set at ``path`` that read a table another entry already reads (``"reading_of"``),
    by name, each with the name of that other entry."""
    return {name: base for group in groups(path) for name, base in group.get("again", {}).items()}


def _again(member: Mapping[str, Any]) -> dict[str, Any]:
    again = {e["name"]: e["reading_of"] for e in member["datasets"] if e.get("reading_of")}
    return {"again": again} if again else {}


def fetched(chosen: Sequence[dict[str, Any]], cache: Path, *, skip: bool) -> list[dict[str, Any]]:
    """``chosen`` when every file its tables' users fetch themselves is in the cache. With one missing, the run stops
    before any fit and names them all, or with ``skip`` goes on without those tables."""
    missing = {e["name"]: [f["local"] for f in e.get("files", ()) if "local" in f
                           and not (Path(cache) / "role_tables" / e["name"] / f["local"]).exists()] for e in chosen}
    missing = {name: files for name, files in missing.items() if files}
    if not missing:
        return list(chosen)
    named = "; ".join(f"{name} ({', '.join(files)})" for name, files in missing.items())
    if not skip:
        raise SystemExit(f"these tables' files are not downloaded by the harness, and are not in the cache: {named}. "
                         f"python role_tables.py <suite> <table> says where each comes from and where it belongs; "
                         f"--skip-unfetched runs without these tables")
    print(f"left out, their files not fetched: {named}", flush=True)
    return [e for e in chosen if e["name"] not in missing]


def _members(path: Path, suite: Mapping[str, Any]) -> list[tuple[Mapping[str, Any], dict[str, Any]]]:
    """Each group of the set with its suite, read from beside the set's file; a set inside a set is refused."""
    out = []
    for group in suite["groups"]:
        member = json.loads((path.parent / group["suite"]).read_text(encoding="utf-8"))
        if "groups" in member:
            raise SystemExit(f"{path.name}: {group['suite']} is itself a set of suites")
        out.append((group, member))
    return out


def _pins(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {k: entry.get(k) for k in _PINS}
