# SPDX-License-Identifier: MIT
"""The datasets: TabArena's tables on TabArena's own splits, downloaded once and checked.

Each suite entry names a dataset of TabArena (Erickson et al., 2025), fetched from the TabArena maintainers' Hugging
Face mirror at a pinned revision. All four of its files (the table, the task, the splits and the declared column
types) are checked against the suite's sha256 digests, so the rows a fold trains and is scored on are exactly the
curators'. The harness uses repeat 0 of each dataset's splits unless told another (`run.py --repeat`).

Both tools receive the same frame (:func:`prepare`): the declared category columns and every text or boolean column
as text, a missing value staying missing; a class target as codes in sorted label order; numbers and dates as they
are. Nothing else is done to the data.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import shutil
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["DEFAULT_CACHE", "DownloadFailed", "Split", "describe", "file_sha256", "files", "load", "prepare"]

#: Where the datasets are downloaded.
DEFAULT_CACHE = Path.home() / ".cache" / "parleml-bench"

HF_DATASET = "https://huggingface.co/datasets/TabArena/BeyondArena/resolve"
#: The files of one TabArena dataset, by the key the suite's ``sha256`` names them with.
HF_FILES = {"table": "dataset.parquet", "task": "task_metadata.predictive-ml-task-mold-v1.json",
            "splits": "experiment_metadata.predictive-ml-splits-mold-v1.json", "dtypes": "dtypes.json"}
#: TabArena's problem types and metric names, in ours.
PROBLEMS = {"binary_classification": "binary", "multiclass_classification": "multiclass", "regression": "regression"}
METRICS = {"roc_auc": "auc", "log_loss": "logloss", "rmse": "rmse"}
#: Task fields that name a group or time axis: a split the harness does not reproduce, so such a dataset is refused.
AXES = ("group_on", "time_on", "group_time_on")
#: Tries of each download, and the wait before the second (doubled before each next one): the mirror answers a busy
#: moment with a 429 or a 5xx.
DOWNLOAD_TRIES = 3
RETRY_WAIT_S = 10.0


@dataclass(frozen=True, eq=False)
class Split:
    """One fold of one dataset: the prepared table, its target and the curators' train and test rows."""

    name: str
    frame: pd.DataFrame
    target: str
    task: str                   # "binary", "multiclass" or "regression"
    metric: str                 # "auc", "logloss" or "rmse": TabArena's metric for the dataset
    train_idx: np.ndarray
    test_idx: np.ndarray
    numeric: list[str]
    categorical: list[str]
    dates: list[str]
    #: What the columns no dtype describes are, in the words of parleml-fe's ``Columns`` (``text``, ``tokens``,
    #: ``weighted_tokens``, ``codes``, ``messy`` and the domains, ``email``, ``postal_code`` ...): a table of a suite
    #: with roles, for the comparison of parleml-fe
    #: with TabPrep (:func:`role_tables.library_split`). Empty for every other table and use.
    roles: dict[str, Any] = field(default_factory=dict)
    #: The declared domains the installed parleml-fe has no role for, by ParleML's name of the domain: their columns
    #: reach parleml-fe as plain categories (:func:`role_tables.library_split`). Empty when every domain is declared.
    as_categories: dict[str, list[str]] = field(default_factory=dict)

    @property
    def train(self) -> pd.DataFrame:
        return self.frame.iloc[self.train_idx].reset_index(drop=True)

    @property
    def test(self) -> pd.DataFrame:
        return self.frame.iloc[self.test_idx].reset_index(drop=True)

    @property
    def n_classes(self) -> int:
        """How many classes the target has (its distinct values, on a regression target)."""
        return int(self.frame[self.target].nunique())


def load(entry: Mapping[str, Any], fold: int, cache: Path, *, repeat: int = 0) -> Split:
    """Fold ``fold`` of repeat ``repeat`` of the suite entry ``entry``, prepared for both tools."""
    local = files(entry, cache)
    task = json.loads(local["task"].read_text(encoding="utf-8"))
    axes = [k for k in AXES if task.get(k)]
    if axes:
        raise SystemExit(f"{entry['name']}: TabArena splits it by {', '.join(axes)}, which this harness does not do")
    repeats = json.loads(local["splits"].read_text(encoding="utf-8"))["splits"]
    if str(repeat) not in repeats:
        raise SystemExit(f"{entry['name']}: TabArena has {len(repeats)} repeat(s) of its splits, not repeat {repeat}")
    splits = repeats[str(repeat)]
    if str(fold) not in splits:
        raise SystemExit(f"{entry['name']}: TabArena has folds {', '.join(sorted(splits))}, not {fold}")
    train_idx, test_idx = splits[str(fold)]
    problem, target = PROBLEMS[task["problem_type"]], task["target_column_name"]
    declared = json.loads(local["dtypes"].read_text(encoding="utf-8"))
    frame, (numeric, categorical, dates) = prepare(pd.read_parquet(local["table"]), target, problem, declared)
    return Split(entry["name"], frame, target, problem, METRICS[task["objective_metric_name"]],
                 np.asarray(train_idx), np.asarray(test_idx), numeric, categorical, dates)


def files(entry: Mapping[str, Any], cache: Path) -> dict[str, Path]:
    """The suite entry's four files (by the keys of :data:`HF_FILES`), downloaded once into ``cache`` and checked
    against the entry's sha256 digests."""
    digests = entry.get("sha256")
    unnamed = [key for key in HF_FILES if not isinstance(digests, Mapping) or key not in digests]
    if unnamed:
        raise SystemExit(f"{entry['name']}: the suite names no sha256 for its {', '.join(unnamed)} file(s)")
    local = cache / "tabarena_hf" / entry["revision"][:12] / entry["path"]
    return {key: _download(f"{HF_DATASET}/{entry['revision']}/{entry['path']}/{name}", local / name,
                           sha256=digests[key])
            for key, name in HF_FILES.items()}


def prepare(frame: pd.DataFrame, target: str, task: str, declared: Mapping[str, str]
            ) -> tuple[pd.DataFrame, tuple[list[str], list[str], list[str]]]:
    """``(frame, (numeric, category, date columns))``; a column that is none of these is refused, not dropped."""
    frame = frame.reset_index(drop=True)
    features = [c for c in frame.columns if c != target]
    dates = [c for c in features if pd.api.types.is_datetime64_any_dtype(frame[c])]
    categorical = [c for c in features if c not in dates and (
        declared.get(c) == "category" or isinstance(frame[c].dtype, pd.CategoricalDtype)
        or pd.api.types.is_bool_dtype(frame[c]) or pd.api.types.is_string_dtype(frame[c])
        or frame[c].dtype == object)]
    numeric = [c for c in features if c not in dates and c not in categorical
               and pd.api.types.is_numeric_dtype(frame[c])]
    unknown = [c for c in features if c not in {*dates, *categorical, *numeric}]
    if unknown:
        raise SystemExit(f"columns of a type the harness does not prepare: {', '.join(unknown)}")
    out = frame.copy()
    for c in categorical:
        out[c] = out[c].astype(object).where(out[c].isna(), out[c].astype(str))
    out[target] = (out[target].astype(float) if task == "regression"
                   else pd.factorize(out[target].astype(str), sort=True)[0])
    return out[[*numeric, *categorical, *dates, target]], (numeric, categorical, dates)


def describe(split: Split) -> dict[str, Any]:
    """What a record says about its data."""
    return {"dataset": split.name, "task": split.task, "metric": split.metric, "rows_train": len(split.train_idx),
            "rows_test": len(split.test_idx), "numeric": len(split.numeric), "categorical": len(split.categorical),
            "dates": len(split.dates)}


class DownloadFailed(SystemExit):
    """A table's file could not be downloaded, or is not the file the suite pins: the run stops with the message, as
    for any other ``SystemExit``; a driver of several runs can tell it from the harness's other refusals."""


def file_sha256(path: Path) -> str:
    """The sha256 of a file's bytes, as the suites pin it."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, dest: Path, *, sha256: str) -> Path:
    """``url`` fetched once into the cache; a digest that does not match the suite's deletes the file and stops. Two
    runs that want the same file at once (the parts of one run side by side, ``compare_fe.py --part``) fetch it once:
    the second waits for the first, then reads its file."""
    if not dest.exists():
        from filelock import FileLock

        dest.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(dest.with_name(dest.name + ".lock"))):
            if not dest.exists():
                part = dest.with_name(dest.name + ".part")
                _fetch(url, part)
                part.replace(dest)
    if file_sha256(dest) != sha256:
        dest.unlink()
        raise DownloadFailed(f"{dest.name}: the sha256 does not match the suite's; the download was removed")
    return dest


def _fetch(url: str, part: Path) -> None:
    """``url`` written to ``part``, tried :data:`DOWNLOAD_TRIES` times when the connection fails, times out or the
    mirror is busy (429, 5xx); a run that still cannot download stops with the address and how to resume."""
    failed: Exception | None = None
    for attempt in range(1, DOWNLOAD_TRIES + 1):
        try:
            with urllib.request.urlopen(url, timeout=300) as resp, part.open("wb") as fh:   # noqa: S310 - a fixed host
                shutil.copyfileobj(resp, fh)
            return
        except urllib.error.HTTPError as exc:
            if exc.code != 429 and exc.code < 500:
                raise DownloadFailed(f"{url}: {exc.code} {exc.reason}; the suite names a file the mirror does not "
                                     "serve") from exc
            failed = exc
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as exc:
            failed = exc
        if attempt < DOWNLOAD_TRIES:
            time.sleep(RETRY_WAIT_S * 2 ** (attempt - 1))
    raise DownloadFailed(f"{url}: the download failed {DOWNLOAD_TRIES} times (last: {failed}); run the same command "
                         "again to resume, the fits already recorded are kept")
