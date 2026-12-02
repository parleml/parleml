# SPDX-License-Identifier: MIT
"""The loader of the suites whose tables declare column roles: tables with columns TabArena-24 never has (messy strings,
structured codes, token lists, a URL, free text), each naming what its columns are, and tables with a group or
time structure.

A suite read by this loader says ``"loader": "roles"`` (``suites/roles5.json``, ``suites/text5.json``). Each entry
is one of two sources:

``"source": "url"``
    One or more files (``files``: ``sha256``, ``format`` ``csv``/``parquet``/``zip-csv``, a zip's ``member``), stacked
    into one table. A file is public at its ``url`` and downloaded, or it is one its source gives only to an account
    there: ``local`` names the file and ``from`` the page it is downloaded from, and you put it in the table's folder
    of the cache yourself (the harness says where). An entry with ``terms`` prints them before its table is first
    read: what the source allows, which is yours to accept. The entry names the ``target``, the ``task`` and the
    ``metric``, the columns to ``drop``, the column types the file cannot say (``dtypes``:
    ``{"column": "category"}``), an optional seeded subsample (``max_rows``, ``sample_seed``), and its outer split
    (``split``: ``folds`` shuffled folds drawn
    with ``seed``, stratified on a class label). Fold ``k`` tests on the ``k``-th of those folds.
``"source": "tabarena_hf"``
    A table of the TabArena maintainers' Hugging Face mirror (BeyondArena included), its four files checked as the
    public harness checks them (:func:`tabarena.files`): the target, task, metric and the curators' splits come from
    its own files. A group or time axis the curators declared (``group_on``, ``time_on``) is the table's structure.
    ``max_train_rows`` subsamples the training rows of each fold (seeded), never the test rows.

Every file is downloaded once (or put by you) into its own folder under the benchmark cache
(``role_tables/<table>/`` or the ``tabarena_hf/`` layout), checked against the suite's sha256, and read as data
only. ``python role_tables.py <suite> <table>`` prints where a table's files belong and the sha256 of those there.

``roles`` declares what a dtype cannot say, in the words of parleml-fe's ``Columns``: ``text`` (a list),
``tokens`` and ``weighted_tokens`` (``{column: delimiter}``), ``codes`` (``{column: delimiter or "auto"}``),
``messy`` (a list), ``domains`` (``{kind: [columns]}``, the ``data.<kind>_domain`` lists of ParleML's sources:
``url``, ``email``, ``ip``, ``zip``, ``useragent`` ...), and ``times`` (``{column: strftime format}``: a string or
integer column of dates, parsed here into datetimes, so both tools get dates).

Both tools get the same frame, prepared as every suite's is (:func:`tabarena.prepare`): every string column as
text, a missing value staying missing. ParleML reads the roles as settings (:func:`role_settings`), as a user who
declares them in the Columns tab; AutoGluon gets the role columns raw, as strings, and applies its own type
inference (its text n-grams on prose), with or without TabPrep. The structure column (a group key, the time a row
is for) is never a feature: ParleML gets it for its fold scheme only (``engine.split_policy``), AutoGluon never
sees it, and with ``scheme=False`` neither does ParleML. ``run.py`` and ``compare_fe.py`` compare the tables
without a structure only: their arms share their bag folds, which a declared structure would take from them.
"""
from __future__ import annotations

import io
import sys
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import tabarena
from tabarena import Split

__all__ = ["LIBRARY_ROLES", "ROLES", "Loaded", "declares_roles", "files", "library_split", "load", "role_settings"]

#: The roles a suite entry can declare, each a source of ParleML's attributes that ``undeclare`` can turn back into a
#: plain category.
ROLES = ("text", "tokens", "weighted_tokens", "codes", "messy", "domains")
#: The roles parleml-fe's own ``Columns`` takes. ``domains`` are readers of ParleML's engine (a URL, an email
#: address), which the library does not have: for it such a column is a category.
LIBRARY_ROLES = ("text", "tokens", "weighted_tokens", "codes", "messy")
#: What a fold of a structured table tests on, by its structure.
_TEST_KIND = {"group": "unseen groups", "time": "a later period", None: "random rows"}


def declares_roles(suite: Mapping[str, Any]) -> bool:
    """Whether ``suite`` is read by this loader."""
    return suite.get("loader") == "roles"


@dataclass(frozen=True)
class Loaded:
    """One fold of one table: the split ParleML trains on (its frame holding the structure column when the scheme is
    declared), the roles it declares, the structure, and what the record says about the data."""

    split: Split
    roles: dict[str, Any]
    structure: dict[str, str] = field(default_factory=dict)      # {"group": col} or {"time": col}, when declared
    notes: dict[str, Any] = field(default_factory=dict)

    def settings(self) -> dict[str, Any]:
        """The ParleML settings (dotted names) that declare the roles and the fold scheme."""
        return role_settings(self.roles, self.structure)

    def for_autogluon(self) -> Split:
        """The split plain AutoGluon trains on: the same frame without the structure column."""
        drop = [c for c in self.structure.values() if c in self.split.frame.columns]
        return replace(self.split, frame=self.split.frame.drop(columns=drop)) if drop else self.split


def library_split(loaded: Loaded) -> Split:
    """The split of a table with roles for the comparison of parleml-fe with TabPrep (``compare_fe.py``): the frame
    every arm reads, carrying the roles parleml-fe's ``Columns`` takes (:data:`LIBRARY_ROLES`). A column of a domain
    role (a reader of ParleML's engine) is a plain category for the library. A table with a group or time structure
    is refused: the arms share their bag folds."""
    if loaded.structure:
        raise SystemExit(f"{loaded.split.name}: a table with a group or time structure is not part of this "
                         "comparison")
    split = loaded.for_autogluon()
    roles = {role: (dict(value) if isinstance(value, Mapping) else list(value))
             for role, value in loaded.roles.items() if role in LIBRARY_ROLES and value}
    domains = _columns(loaded.roles.get("domains"))
    return replace(split, categorical=[*split.categorical, *domains], roles=roles)


def role_settings(roles: Mapping[str, Any], structure: Mapping[str, str]) -> dict[str, Any]:
    """The ParleML settings that declare ``roles`` (:data:`ROLES`) and the fold ``structure``."""
    out: dict[str, Any] = {}
    delimiters: dict[str, str] = {}
    if roles.get("text"):
        out["data.text_domain"] = list(roles["text"])
    if roles.get("tokens"):
        out["data.mt_domain"] = list(roles["tokens"])
        delimiters.update(roles["tokens"])
    if roles.get("weighted_tokens"):
        out["data.wt_domain"] = list(roles["weighted_tokens"])
        delimiters.update(roles["weighted_tokens"])
    if delimiters:
        out["data.token_delimiters"] = delimiters
    if roles.get("codes"):
        out["data.code_domain"] = list(roles["codes"])
        explicit = {c: d for c, d in roles["codes"].items() if d != "auto"}
        if explicit:
            out["data.code_delimiters"] = explicit
    if roles.get("messy"):
        out["data.dirty_domain"] = list(roles["messy"])
    for kind, columns in (roles.get("domains") or {}).items():
        out[f"data.{kind}_domain"] = list(columns)
    if "group" in structure:
        out["engine.split_policy"] = {"strategy": "grouped", "group_column": structure["group"], "n_folds": 5,
                                      "outer_test_policy": "none"}
    elif "time" in structure:
        out["engine.split_policy"] = {"strategy": "temporal_holdout", "time_column": structure["time"],
                                      "outer_test_policy": "none"}
        out["engine.training_policy"] = "chronological_train_validation"
    return out


#: The tables whose terms this process has printed.
_TERMS_SHOWN: set[str] = set()


def _file_key(f: Mapping[str, Any]) -> str:
    """What names a file of an entry: its URL, or the name of a file its user fetches."""
    return f.get("url") or f["local"]


def _fetched(entry: Mapping[str, Any], f: Mapping[str, Any], folder: Path) -> Path:
    """The file of ``entry`` its user fetches (``local``), where it belongs under the cache, checked against the
    suite's sha256. A missing file stops the run with where to get it and where to put it; a file that is not the one
    the suite pins is left where it is and named, never removed: it is the user's."""
    path = folder / f["local"]
    if not path.exists():
        raise SystemExit(f"{entry['name']}: this table's file is not downloaded by the harness. Get {f['local']!r} "
                         f"from {f['from']} (its source asks for an account and its terms are yours to accept; a "
                         f"download that arrives as a zip holds the file: extract it) and put it at {path}")
    found = tabarena.file_sha256(path)
    if not f.get("sha256"):
        raise SystemExit(f"{entry['name']}: the suite does not pin {f['local']!r} yet, so a run on it could not be "
                         f"repeated. The file at {path} has sha256 {found}: add it to the entry.")
    if found != f["sha256"]:
        raise SystemExit(f"{entry['name']}: {path} is not the file the suite pins (sha256 {found}, the suite's "
                         f"{f['sha256']}): an incomplete download, or another version of {f['local']!r}?")
    return path


def files(entry: Mapping[str, Any], cache: Path) -> dict[str, Path]:
    """The entry's files in their own folder under ``cache``, checked against the suite's sha256 digests: by URL (a
    public file, downloaded once) or by name (a file its user fetched, :func:`_fetched`) for a ``url`` entry, by
    :func:`tabarena.files`' keys for a ``tabarena_hf`` one. An entry's ``terms`` are printed the first time."""
    if entry.get("terms") and entry["name"] not in _TERMS_SHOWN:
        _TERMS_SHOWN.add(entry["name"])
        print(f"{entry['name']}: {entry['terms']}", file=sys.stderr, flush=True)
    if entry["source"] == "tabarena_hf":
        return tabarena.files(entry, cache)
    folder = cache / "role_tables" / entry["name"]
    out = {}
    for f in entry["files"]:
        if "local" in f:
            out[f["local"]] = _fetched(entry, f, folder)
            continue
        if not f.get("sha256"):
            raise SystemExit(f"{entry['name']}: the suite names no sha256 for {f['url']}")
        out[f["url"]] = tabarena._download(f["url"], folder / f["url"].rsplit("/", 1)[1], sha256=f["sha256"])
    return out


def _read(entry: Mapping[str, Any], local: Mapping[str, Path]) -> pd.DataFrame:
    parts = []
    for f in entry["files"]:
        path = local[_file_key(f)]
        if f["format"] == "parquet":
            parts.append(pd.read_parquet(path))
        elif f["format"] == "csv":
            parts.append(pd.read_csv(path, encoding=f.get("encoding", "utf-8")))
        elif f["format"] == "zip-csv":
            with zipfile.ZipFile(path) as z:
                parts.append(pd.read_csv(io.BytesIO(z.read(f["member"])), encoding=f.get("encoding", "utf-8"),
                                         usecols=f.get("columns")))
        else:
            raise SystemExit(f"{entry['name']}: unknown file format {f['format']!r}")
    return pd.concat(parts, ignore_index=True)


def _times(frame: pd.DataFrame, formats: Mapping[str, str]) -> pd.DataFrame:
    """The ``times`` role's columns parsed into datetimes with their formats (an integer or float date such as
    ``20120601`` read as its digits); a cell that does not parse is missing."""
    out = frame.copy()
    for column, fmt in formats.items():
        values = out[column]
        if pd.api.types.is_numeric_dtype(values):
            values = values.astype("Int64").astype("string")
        out[column] = pd.to_datetime(values, format=fmt, errors="coerce")
    return out


def _sample(n: int, size: int | None, seed: int) -> np.ndarray:
    """``size`` of ``n`` positions drawn with ``seed``, in order; all of them when ``size`` is none or larger."""
    if size is None or n <= size:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, size=size, replace=False))


def _outer_folds(y: pd.Series, task: str, folds: int, seed: int) -> list[np.ndarray]:
    from sklearn.model_selection import KFold, StratifiedKFold

    stratified = task != "regression" and int(y.value_counts().min()) >= folds
    splitter = (StratifiedKFold if stratified else KFold)(n_splits=folds, shuffle=True, random_state=seed)
    return [held for _, held in splitter.split(np.zeros(len(y)), y)]


def load(entry: Mapping[str, Any], fold: int, cache: Path, *, repeat: int = 0, undeclare: Sequence[str] = (),
         scheme: bool = True) -> Loaded:
    """Fold ``fold`` of the suite entry ``entry``. ``undeclare`` names roles (:data:`ROLES`) whose columns become
    plain categories, as a user who declared nothing would give them; ``scheme=False`` leaves the structure column
    out of both tools, as a user who did not declare it."""
    unknown = sorted(set(undeclare) - set(ROLES))
    if unknown:
        raise SystemExit(f"--undeclare takes {', '.join(ROLES)}, not {', '.join(unknown)}")
    local = files(entry, cache)
    roles = {k: v for k, v in (entry.get("roles") or {}).items()}
    structure: dict[str, str] = {}
    notes: dict[str, Any] = {"source": entry["source"]}
    if entry["source"] == "tabarena_hf":
        import json

        task = json.loads(local["task"].read_text(encoding="utf-8"))
        if task.get("group_time_on"):
            raise SystemExit(f"{entry['name']}: a group-and-time split is not supported")
        if task.get("group_on"):
            structure["group"] = task["group_on"]
        elif task.get("time_on"):
            structure["time"] = task["time_on"]
        splits = json.loads(local["splits"].read_text(encoding="utf-8"))["splits"]
        if str(repeat) not in splits or str(fold) not in splits[str(repeat)]:
            raise SystemExit(f"{entry['name']}: the curators' splits have no repeat {repeat} fold {fold}")
        train_idx, test_idx = (np.asarray(i) for i in splits[str(repeat)][str(fold)])
        train_idx = train_idx[_sample(len(train_idx), entry.get("max_train_rows"), entry.get("sample_seed", 0))]
        target, problem = task["target_column_name"], tabarena.PROBLEMS[task["problem_type"]]
        metric = tabarena.METRICS[task["objective_metric_name"]]
        declared = json.loads(local["dtypes"].read_text(encoding="utf-8"))
        raw = pd.read_parquet(local["table"])
        rows = np.concatenate([train_idx, test_idx])
        raw = raw.iloc[rows].reset_index(drop=True)
        train_idx, test_idx = np.arange(len(train_idx)), np.arange(len(train_idx), len(rows))
    else:
        target, problem, metric = entry["target"], entry["task"], entry["metric"]
        declared = dict(entry.get("dtypes") or {})
        raw = _read(entry, local)
        raw = raw.iloc[_sample(len(raw), entry.get("max_rows"), entry.get("sample_seed", 0))].reset_index(drop=True)
        spec = entry["split"]
        held = _outer_folds(raw[target].astype(str) if problem != "regression" else raw[target], problem,
                            spec["folds"], spec["seed"])
        if not 0 <= fold < len(held):
            raise SystemExit(f"{entry['name']}: the split has folds 0..{len(held) - 1}, not {fold}")
        test_idx = np.sort(held[fold])
        train_idx = np.setdiff1d(np.arange(len(raw)), test_idx)
    raw = raw.drop(columns=[c for c in entry.get("drop", ()) if c in raw.columns])
    raw = _times(raw, roles.get("times") or {})
    keys = list(structure.values())
    frame, (numeric, categorical, dates) = tabarena.prepare(raw.drop(columns=keys), target, problem, declared)
    if structure:
        notes.update(_structure_notes(raw, structure, train_idx, test_idx))
    notes["test_kind"] = _TEST_KIND[next(iter(structure), None)]
    for role in undeclare:
        roles.pop(role, None)
    roles.pop("times", None)                 # parsed above: the dates are dates for both tools
    declared_roles = {c for role in ROLES for c in _columns(roles.get(role))}
    missing = sorted(declared_roles - set(frame.columns))
    if missing:
        raise SystemExit(f"{entry['name']}: roles name columns the table does not have: {', '.join(missing)}")
    numeric = [c for c in numeric if c not in declared_roles]
    categorical = [c for c in categorical if c not in declared_roles]
    if scheme and structure:
        frame = pd.concat([frame, raw[keys].reset_index(drop=True)], axis=1)
    else:
        structure = {}
    notes["scheme_declared"] = bool(structure)
    notes["roles"] = {r: _columns(roles.get(r)) for r in ROLES if roles.get(r)}
    if undeclare:
        notes["undeclared"] = sorted(undeclare)
    split = Split(entry["name"], frame, target, problem, metric, train_idx, test_idx, numeric, categorical, dates)
    return Loaded(split=split, roles=roles, structure=structure, notes=notes)


def _columns(role: Any) -> list[str]:
    """A role's columns: a list's items, a mapping's keys, or a domain mapping's lists."""
    if not role:
        return []
    if isinstance(role, Mapping):
        values = list(role.values())
        if values and all(isinstance(v, list) for v in values):
            return [c for v in values for c in v]
        return list(role)
    return list(role)


def _structure_notes(raw: pd.DataFrame, structure: Mapping[str, str], train_idx: np.ndarray,
                     test_idx: np.ndarray) -> dict[str, Any]:
    """What the test rows are, beside the training rows: their groups (and how many the training rows share, which
    is none on an honest grouped split) or their period."""
    if "group" in structure:
        column = raw[structure["group"]].astype(str)
        train, test = set(column.iloc[train_idx]), set(column.iloc[test_idx])
        return {"structure": dict(structure), "groups_train": len(train), "groups_test": len(test),
                "groups_shared": len(train & test)}
    times = pd.to_datetime(raw[structure["time"]])
    return {"structure": dict(structure), "train_period": [str(times.iloc[train_idx].min()),
                                                         str(times.iloc[train_idx].max())],
            "test_period": [str(times.iloc[test_idx].min()), str(times.iloc[test_idx].max())]}


def _where(argv: Sequence[str]) -> int:
    """``python role_tables.py <suite> <table> [--cache DIR]``: where the table's files belong under the cache, and
    the sha256 of those that are there (what an entry pins)."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Where a table's files belong, and the sha256 of those there.")
    parser.add_argument("suite")
    parser.add_argument("table")
    parser.add_argument("--cache", default=str(tabarena.DEFAULT_CACHE))
    args = parser.parse_args(argv)
    entries = {e["name"]: e for e in json.loads(Path(args.suite).read_text(encoding="utf-8"))["datasets"]}
    if args.table not in entries:
        raise SystemExit(f"{args.suite} has no table {args.table!r}; it has {', '.join(entries)}")
    entry = entries[args.table]
    if entry["source"] != "url":
        raise SystemExit(f"{args.table} is read from the TabArena mirror: python run.py downloads it")
    folder = Path(args.cache) / "role_tables" / entry["name"]
    for f in entry["files"]:
        path = folder / (f["local"] if "local" in f else f["url"].rsplit("/", 1)[1])
        origin = f"get it from {f['from']}" if "local" in f else "downloaded by the harness"
        state = f"sha256 {tabarena.file_sha256(path)}" if path.exists() else "not there"
        print(f"{path}\n  {origin}; {state}; the suite pins {f.get('sha256') or 'nothing yet'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_where(sys.argv[1:]))
