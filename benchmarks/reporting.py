# SPDX-License-Identifier: MIT
"""What both reports share: reading the results, the fits grouped by dataset, the lift of one arm over another on a
dataset with its interval and verdict, the lift over all datasets with its interval, the libraries every arm must
share, the runs that made the numbers, and Markdown tables.

A **split** is one of TabArena's train/test splits of a dataset: its repeat and its fold. The **error** is ``1 - AUC``
for AUC and the loss itself for log-loss and RMSE. On each split, the **error ratio** is one arm's error divided by the
other's. An arm's **lift** on a dataset is ``1 -`` the geometric mean of its error ratios over the splits both ran, in
percent: +10% means its error is 10% lower. Its 95% interval comes from resampling the held-out rows of every split,
the same rows for both arms, :data:`RESAMPLES` times. A lift whose interval lies above zero is a win, below zero a
loss, and across zero a tie. A dataset where either arm's error is zero on every split has no ratio and no interval:
it is counted as a tie, and the reports say how many of the ties are such datasets (:func:`unrated`). A fit that
failed is a loss for its arm; a split where both arms failed is left out. That interval holds the fitted models fixed:
it does not include the noise of refitting with another seed.

The **lift over all datasets**, the headline, is ``1 -`` the geometric mean of the datasets' error ratios
(:func:`overall_lift`), in percent, with its own 95% interval from resampling the datasets
(:func:`overall_interval`). A geometric mean treats a halved error and a doubled one as opposites that cancel, and
counts each dataset by its relative change, so no dataset carries the result by the size of its numbers. A dataset
where either arm's error is zero has no ratio and is left out of it (and said so).
"""
from __future__ import annotations

import sys
import warnings
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from recording import HARNESS_VERSION, differ, distinct, key, records, run_of, split_label
from scoring import error, metric

__all__ = ["DATASET_RESAMPLES", "LOW_MEMORY_MB", "RESAMPLES", "SHARED_LIBRARIES", "Fits", "Record", "SplitId",
           "as_lift", "by_dataset", "compare", "lift_span", "markdown", "mean_score", "overall_interval",
           "overall_lift", "read", "resampled_log_ratios", "restricted", "runs", "same_libraries", "shared_splits",
           "tally", "unrated", "verdict"]

#: Row resamples behind each interval.
RESAMPLES = 1000
#: Dataset resamples behind the interval of a mean lift over datasets.
DATASET_RESAMPLES = 10_000
#: Resamples drawn and scored at once (bounds the memory of their row indices).
CHUNK = 100
#: Free memory under which a fit is listed: AutoGluon's LightGBM stops boosting early when memory runs low, so such a
#: fit's score may be lower than the machine allows.
LOW_MEMORY_MB = 1500
#: The libraries the models train with: every arm's records must name the same versions of these, beside the same
#: settings and machine (:func:`same_libraries`), wherever each arm was fitted. ParleML's packages are not among them.
SHARED_LIBRARIES = ("autogluon.tabular", "lightgbm", "xgboost", "catboost", "torch", "numpy", "pandas", "scikit-learn")

#: The ``use`` a suite entry gives a table whose licence allows non-commercial use only: its fits carry it, and every
#: headline of a report is given with these tables and again without them (:func:`restricted`).
NON_COMMERCIAL = "non-commercial"

Record = Mapping[str, Any]
#: A split of a dataset: ``(repeat, fold)``.
SplitId = tuple[int, int]
Fits = Mapping[tuple[SplitId, str], Record]


def read(paths: Iterable[Path]) -> list[Record]:
    """This harness version's records; records of another version are left out, and a file with none of this one is
    refused. A fit recorded more than once with the same settings and versions (``--retry-failed``) counts as
    its latest record, which carries how many attempts failed before it (``failed_attempts``)."""
    attempts: dict[tuple[Any, ...], list[Record]] = defaultdict(list)
    for path in paths:
        versions: Counter[Any] = Counter()
        for r in records(path):
            versions[r.get("harness")] += 1
            if r.get("harness") == HARNESS_VERSION:
                attempts[key(r)].append(r)
        other = ", ".join(f"{n} of version {v}" for v, n in sorted(versions.items(), key=str) if v != HARNESS_VERSION)
        if other and not versions[HARNESS_VERSION]:
            raise SystemExit(f"{path.name}: no records of harness version {HARNESS_VERSION} ({other}); the harness "
                             f"version that wrote them reports them")
        if other:
            print(f"{path.name}: left out the records of another harness version ({other})", file=sys.stderr)
    return [{**tries[-1], "failed_attempts": sum("error" in r for r in tries[:-1])} for tries in attempts.values()]


def restricted(records: Iterable[Record]) -> list[str]:
    """The datasets of ``records`` whose licence allows non-commercial use only (:data:`NON_COMMERCIAL`), by name."""
    return sorted({r["dataset"] for r in records if r.get("use") == NON_COMMERCIAL})


def by_dataset(records: Iterable[Record]) -> dict[str, dict[tuple[SplitId, str], Record]]:
    """Each dataset's fits by ``((repeat, fold), arm)``, the datasets smallest first. Two fits of one arm on one split
    (of different versions of the dataset's table, say) are refused: each belongs in its own report."""
    out: dict[str, dict[tuple[SplitId, str], Record]] = defaultdict(dict)
    for r in records:
        slot = ((r["repeat"], r["fold"]), r["arm"])
        if slot in out[r["dataset"]]:
            raise SystemExit(f"{r['dataset']} {split_label(slot[0])}: two fits of {r['arm']} (they differ in "
                             f"{', '.join(differ([out[r['dataset']][slot], r]))}); report each run's file on its own")
        out[r["dataset"]][slot] = r
    return dict(sorted(out.items(), key=lambda kv: next(iter(kv[1].values()))["rows_train"]))


def compare(fits: Fits, reference: str, name: str, ours: str = "parleml") -> dict[str, Any] | None:
    """The lift of ``ours`` (ParleML's arm unless named) over ``reference`` on one dataset: ``1 -`` the geometric mean
    of its error ratios over the splits both arms ran, in percent (``lift``, and the mean log ratio ``log_ratio``),
    its interval, how many splits it covers (``folds``) and each split's own log ratio (``split_log_ratios``, by
    split); or which arm failed ("both" when both failed on every
    split, "each" when each failed on a split the other ran). The splits where both arms failed are left out, and
    listed (``both_failed``). Two arms scored on different held-out rows are refused."""
    splits = shared_splits(fits, [ours, reference])
    if not splits:
        return None
    for s in splits:
        _same_rows(fits[(s, ours)], fits[(s, reference)])
    failed = {s: {arm for arm in (ours, reference) if "error" in fits[(s, arm)]} for s in splits}
    both = [s for s in splits if len(failed[s]) == 2]
    ran = [s for s in splits if s not in both]
    losers = set().union(*(failed[f] for f in ran))
    if not ran or len(losers) == 2:
        return {"failed": "each" if ran else "both", "both_failed": both}
    if losers:
        return {"failed": losers.pop(), "both_failed": both}
    rng = np.random.default_rng(0)
    point, draws = [], np.zeros((RESAMPLES, len(ran)))
    for j, split in enumerate(ran):
        y = np.asarray(fits[(split, ours)]["test_y"])
        mine, theirs = (np.asarray(fits[(split, arm)]["test_pred"]) for arm in (ours, reference))
        point.append(_log_ratio(name, y, mine, theirs))
        # The draws of one resample after another, CHUNK resamples at a time (the same draws as one at a time).
        for start in range(0, RESAMPLES, CHUNK):
            takes = rng.integers(0, len(y), (min(CHUNK, RESAMPLES - start), len(y)))
            draws[start:start + len(takes), j] = resampled_log_ratios(name, y, mine, theirs, takes)
    with warnings.catch_warnings():                     # a dataset with no ratio on any split: NaN, said as such
        warnings.simplefilter("ignore", RuntimeWarning)
        log_ratio = float(np.nanmean(point))
        lo, hi = np.nanpercentile(as_lift(np.nanmean(draws, axis=1)), [2.5, 97.5])
    return {"lift": float(as_lift(log_ratio)), "log_ratio": log_ratio, "ci": (float(lo), float(hi)),
            "folds": len(ran), "both_failed": both, "split_log_ratios": dict(zip(ran, point, strict=True))}


def _same_rows(mine: Record, theirs: Record) -> None:
    """Refuse two fits of one split that were not scored on the same held-out rows of the same table: a mix-up of
    records (another repeat, another revision of the suite) would otherwise score one arm's predictions against the
    other arm's labels."""
    tables = [r["table_sha256"] for r in (mine, theirs) if "table_sha256" in r]
    labels = [r["test_y"] for r in (mine, theirs) if "test_y" in r]
    if len(set(tables)) > 1 or (len(labels) == 2 and labels[0] != labels[1]):
        raise SystemExit(f"{mine.get('dataset')} {split_label((mine.get('repeat', 0), mine.get('fold', 0)))}: "
                         f"{mine.get('arm')} and {theirs.get('arm')} were scored on different held-out rows or "
                         "tables; their records do not belong in one report")


def same_libraries(records: Sequence[Record], libraries: Sequence[str] = SHARED_LIBRARIES,
                   several_machines: bool = False) -> None:
    """Refuse records whose arms trained with different versions of ``libraries`` (:data:`SHARED_LIBRARIES` unless
    named), settings or machine: two environments (the AutoGluon arms where no ParleML is installed, ParleML's
    elsewhere) must hold everything but ParleML equal. ParleML's versions and code are no part of it. With
    ``several_machines`` the machine may differ: the same libraries, settings and seed give the same scores on any
    machine, and only the seconds of fits made on different machines do not compare."""
    skipped = {"machine"} if several_machines else set()
    environments = distinct({k: v for k, v in _shared(r, libraries).items() if k not in skipped} for r in records)
    if len(environments) > 1:
        raise SystemExit(f"the records differ in {', '.join(differ(environments))}, which the models of every arm "
                         f"train with: fit every arm with the same {', '.join(libraries)}, settings and machine (the "
                         "README's two environments say how)")


def _shared(r: Record, libraries: Sequence[str]) -> dict[str, Any]:
    """What drives a record's models beside ParleML: the settings, the machine and the versions of ``libraries``."""
    run = run_of(r)
    return {**{k: run[k] for k in ("seed", "time limit (s)", "CPUs", "machine")},
            **{name: r["versions"].get(name) for name in libraries}}


def verdict(lift: Mapping[str, Any], ours: str = "parleml") -> str:
    """"win", "tie" or "loss" for ``ours`` (ParleML's arm unless named): by the interval, or by which arm failed. A
    dataset with no error ratio (no interval) is a tie (:func:`unrated` counts them)."""
    if "failed" in lift:
        return "loss" if lift["failed"] == ours else "win"
    lo, hi = lift["ci"]
    return "win" if lo > 0 else "loss" if hi < 0 else "tie"


def tally(lifts: Sequence[Mapping[str, Any] | None], ours: str = "parleml") -> tuple[int, dict[str, int], list[float]]:
    """How many datasets were measured, the wins, ties and losses of ``ours`` among them, and the finite mean log
    error ratios of the datasets with one (:func:`compare`), which :func:`overall_lift` reads."""
    measured = [x for x in lifts if x is not None]
    count = {v: sum(verdict(x, ours) == v for x in measured) for v in ("win", "tie", "loss")}
    return len(measured), count, [x["log_ratio"] for x in measured if np.isfinite(x.get("log_ratio", np.nan))]


def unrated(lifts: Sequence[Mapping[str, Any] | None]) -> int:
    """How many of the measured datasets (:func:`compare`) have no error ratio on any split, because either arm's
    error is zero there: :func:`verdict` counts each as a tie, with no interval."""
    return sum(1 for x in lifts if x is not None and "failed" not in x and not np.isfinite(x["log_ratio"]))


def as_lift(log_ratio: Any) -> Any:
    """A mean log error ratio as a lift in percent: ``100 * (1 - exp(log_ratio))``; works on arrays too."""
    return 100.0 * (1.0 - np.exp(log_ratio))


def overall_lift(log_ratios: Sequence[float]) -> float | None:
    """The lift over all datasets: ``1 -`` the geometric mean of the datasets' error ratios, in percent, from their
    log ratios (:func:`tally`); none without one."""
    return float(as_lift(np.mean(log_ratios))) if len(log_ratios) else None


def overall_interval(log_ratios: Sequence[float]) -> tuple[float, float] | None:
    """The 95% interval of :func:`overall_lift`, from resampling the datasets with replacement
    :data:`DATASET_RESAMPLES` times (seed 0); none for fewer than two datasets."""
    if len(log_ratios) < 2:
        return None
    rng = np.random.default_rng(0)
    means = rng.choice(np.asarray(log_ratios, dtype=float), size=(DATASET_RESAMPLES, len(log_ratios))).mean(axis=1)
    lo, hi = np.percentile(as_lift(means), [2.5, 97.5])
    return float(lo), float(hi)


def lift_span(lifted: int, measured: int) -> str:
    """How many of the measured datasets the lift over all datasets reads, said only when not all: a dataset where an
    arm failed (a loss or a win, with no ratio) or where either arm's error is zero has no error ratio."""
    return "" if lifted == measured else f" over {lifted} of {measured} datasets"


def _log_ratio(name: str, y: np.ndarray, ours: np.ndarray, theirs: np.ndarray) -> float:
    """The log of ``ours``' error over ``theirs``'; NaN when either error is zero (no ratio exists) or undefined."""
    reference, mine = error(name, metric(name, y, theirs)), error(name, metric(name, y, ours))
    return float(np.log(mine / reference)) if reference > 0 and mine > 0 else float("nan")


def resampled_log_ratios(name: str, y: np.ndarray, ours: np.ndarray, theirs: np.ndarray,
                         takes: np.ndarray) -> np.ndarray:
    """The log error ratio on each resample, one row of ``takes`` (row indices) each: computed on arrays for the
    metrics :data:`RESAMPLED_METRICS` covers (the same numbers as :func:`_log_ratio`, to float rounding), one resample
    at a time for any other. NaN where either error is zero or the metric is undefined (an AUC on one class); the
    array form counts pairs exactly, so it reads a perfect AUC as perfect where ``roc_auc_score`` can round it under
    1."""
    values = RESAMPLED_METRICS.get(name)
    if values is None:
        return np.array([_log_ratio(name, y[t], ours[t], theirs[t]) for t in takes])
    reference, mine = error(name, values(y, theirs, takes)), error(name, values(y, ours, takes))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((reference > 0) & (mine > 0), np.log(mine / reference), np.nan)


def _rmse_values(y: np.ndarray, pred: np.ndarray, takes: np.ndarray) -> np.ndarray:
    return np.sqrt(((y - pred) ** 2)[takes].mean(axis=1))


def _logloss_values(y: np.ndarray, pred: np.ndarray, takes: np.ndarray) -> np.ndarray:
    """Each resample's log-loss: the mean of its rows' losses, each clipped as scikit-learn clips it."""
    proba = pred if pred.ndim == 2 else np.column_stack([1.0 - pred, pred])
    eps = np.finfo(proba.dtype).eps
    row = -np.log(np.clip(proba[np.arange(len(y)), y.astype(int)], eps, 1 - eps))
    return row[takes].mean(axis=1)


def _auc_values(y: np.ndarray, pred: np.ndarray, takes: np.ndarray) -> np.ndarray:
    """Each resample's ROC AUC, from how often it drew each row: the share of (positive, negative) pairs the positive
    scores higher, a tie counting a half (what ``roc_auc_score`` computes); NaN for a resample of one class."""
    levels, level = np.unique(pred, return_inverse=True)                   # each row's score, as its rank among scores
    cells = 2 * len(levels)
    cell = 2 * level + (y == 1)                                             # each row's (score, class) pair
    # How often each resample drew each (score, class) pair.
    where = (np.arange(len(takes))[:, None] * cells + cell[takes]).ravel()
    drawn = np.bincount(where, minlength=len(takes) * cells).reshape(len(takes), len(levels), 2).astype(float)
    neg, pos = drawn[..., 0], drawn[..., 1]
    below = np.cumsum(neg, axis=1) - neg                                    # negatives scored under each score
    with np.errstate(divide="ignore", invalid="ignore"):
        return (pos * (below + 0.5 * neg)).sum(axis=1) / (pos.sum(axis=1) * neg.sum(axis=1))


#: The metrics :func:`resampled_log_ratios` computes on arrays: name -> each resample's value from ``(y, pred, takes)``.
RESAMPLED_METRICS: dict[str, Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]] = {
    "auc": _auc_values, "logloss": _logloss_values, "rmse": _rmse_values}


def shared_splits(fits: Fits, arms: Sequence[str]) -> list[SplitId]:
    """The splits every one of ``arms`` has a record on."""
    return sorted(set.intersection(*({split for split, a in fits if a == arm} for arm in arms)))


def mean_score(fits: Fits, arm: str, splits: Sequence[SplitId]) -> str:
    """The arm's mean score over ``splits``, "failed" when it failed on one of them."""
    if not splits or (splits[0], arm) not in fits:
        return "–"
    if any("error" in fits[(s, arm)] for s in splits):
        return "failed"
    return f"{np.mean([fits[(s, arm)]['score'] for s in splits]):.4f}"


def runs(records: Sequence[Record], arms: Sequence[str], titles: Mapping[str, str],
         several_machines: bool = False) -> str:
    """What made the numbers: each arm's settings, versions and machine, which must be the same on every record of the
    arm. With ``several_machines`` an arm's records may come from more than one machine: its line names them, the
    one of most fits first."""
    lines = []
    for arm in arms:
        mine = [r for r in records if r["arm"] == arm]
        if not mine:
            continue
        described = list(map(run_of, mine))
        if several_machines:
            machines = Counter(run["machine"] for run in described).most_common()
            said = "; ".join(m if n == len(mine) else f"{m} ({n} of {len(mine)} fits)" for m, n in machines)
            described = [{**run, "machine": said} for run in described]
        found = distinct(described)
        if len(found) > 1:
            raise SystemExit(f"{titles[arm]}: the records come from {len(found)} runs that differ in "
                             f"{', '.join(differ(found))}; report each run's file on its own")
        run = found[0]
        versions = ", ".join(f"{k} {v}" for k, v in run.pop("versions").items() if v is not None)
        lines.append(f"- {titles[arm]}: " + ", ".join(f"{k} {v}" for k, v in run.items() if v is not None)
                     + f"; {versions}")
    return "Runs:\n" + "\n".join(lines)


def markdown(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """A Markdown table."""
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)
