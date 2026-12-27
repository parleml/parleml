# SPDX-License-Identifier: MIT
"""Report the comparison of an AutoGluon preset with and without ParleML's feature engineering in front.

    python preset_report.py results/tabarena24-preset-best_quality.jsonl
    python preset_report.py results/tabarena24-preset-best_quality.jsonl --csv table.csv

One line per table and split that both arms of ``compare_preset.py`` fitted: each arm's score on the held-out rows,
how much lower ParleML's error is than AutoGluon's (``1 - AUC``, the log-loss or the RMSE), the range of that
reduction, the share of each shipped blend's weight on tree models, the seconds AutoGluon's training was given in
each arm (its time budget, not the time it used), the seconds of ParleML's planning before it, the seconds of each
whole fit, the models each trained and the seconds each takes to predict the held-out rows. A split where an arm
failed or has no fit is listed under the table, with the type of each failure, and is not in the table or the counts
(:func:`incomplete`). A fit that succeeded only after failed attempts is in the table and listed under it with the
count of those attempts (:func:`retried`).

The range is the 2.5% to 97.5% span of the reduction over :data:`RESAMPLES` resamples of the held-out rows, drawn with
replacement, the same draw for both arms (a draw that misses a class is drawn again). It holds the two fits as they
are: it says how much the choice of test rows moves the gap, not what another fold or another fit would give.
ParleML is **ahead** on a split when the whole range is above zero, **behind** when the whole range is below zero,
and **level** otherwise.
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from recording import split_label
from reporting import Record, by_dataset, markdown, read, runs, same_libraries
from scoring import error, metric

__all__ = ["FIELDS", "RESAMPLES", "incomplete", "line", "main", "reduction_range", "render", "retried", "verdict"]

#: The resamples of the held-out rows behind each range, and the seed they are drawn with.
RESAMPLES = 2000
SEED = 0
TITLES = {"autogluon": "AutoGluon alone", "parleml": "ParleML's AutoGluon template"}
#: The columns of ``--csv``, one line per table and split (``train_s_*``: the seconds AutoGluon's training was given).
FIELDS = ("dataset", "metric", "rows_train", "rows_test", "columns", "alone", "parleml", "lower_error_pct",
          "low_pct", "high_pct", "tree_weight_pct", "tree_weight_alone_pct", "train_s_alone", "train_s_parleml",
          "planning_s", "fit_s_alone", "fit_s_parleml", "models_alone", "models_parleml", "predict_s_alone",
          "predict_s_parleml")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("results", nargs="+", help="results files written by compare_preset.py")
    parser.add_argument("--markdown", help="also write the report to this file")
    parser.add_argument("--csv", help="also write one line per table and split to this file")
    args = parser.parse_args(argv)
    records = read(Path(p) for p in args.results)
    lines = table(records)
    text = render(records, lines)
    cast(io.TextIOWrapper, sys.stdout).reconfigure(encoding="utf-8")   # the table's dashes, on any console
    print(text)
    if args.markdown:
        Path(args.markdown).write_text(text + "\n", encoding="utf-8")
    if args.csv:
        with Path(args.csv).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n", extrasaction="ignore")
            writer.writeheader()
            writer.writerows(lines)
    return 0


def table(records: Sequence[Record]) -> list[dict[str, Any]]:
    """One line per table and split both arms fitted without failing, the tables smallest first."""
    others = sorted({r["arm"] for r in records} - set(TITLES))
    if others:
        raise SystemExit(f"preset_report.py reads compare_preset.py's results; these hold the arm(s) "
                         f"{', '.join(others)}")
    presets = sorted({r["roster"] for r in records})
    if len(presets) > 1:
        raise SystemExit(f"the records are of {len(presets)} presets ({', '.join(presets)}); report each on its own")
    same_libraries(records)
    lines = []
    for fits in by_dataset(records).values():
        for split in sorted({split for split, _ in fits}):
            alone, ours = fits.get((split, "autogluon")), fits.get((split, "parleml"))
            if alone is None or ours is None or "error" in alone or "error" in ours:
                continue
            lines.append({**line(alone, ours), "split": split_label(split)})
    return lines


def incomplete(records: Sequence[Record]) -> list[str]:
    """The splits :func:`table` leaves out, each with what each arm lacks there: ``"<dataset> fold 0: ParleML's
    AutoGluon template failed (MemoryError)"``, or ``"... AutoGluon alone not fitted"``."""
    said = []
    for dataset, fits in by_dataset(records).items():
        for split in sorted({split for split, _ in fits}):
            lacks = []
            for arm, title in TITLES.items():
                fitted = fits.get((split, arm))
                if fitted is None:
                    lacks.append(f"{title} not fitted")
                elif "error" in fitted:
                    lacks.append(f"{title} failed ({fitted['error']})")
            if lacks:
                said.append(f"{dataset} {split_label(split)}: {'; '.join(lacks)}")
    return said


def retried(records: Sequence[Record]) -> list[str]:
    """The fits that succeeded after failed attempts (``--retry-failed``), each with how many attempts failed."""
    return [f"{r['dataset']} {split_label((r['repeat'], r['fold']))}, {TITLES.get(r['arm'], r['arm'])}: "
            f"{r['failed_attempts']} failed attempt(s) before"
            for r in records if r.get("failed_attempts") and "error" not in r]


def line(alone: Record, ours: Record) -> dict[str, Any]:
    """The two fits of one split as a line of the table (:data:`FIELDS`), numbers formatted as the table shows them."""
    name = ours["metric"]
    y = np.asarray(ours["test_y"])
    if alone["test_y"] != ours["test_y"]:
        raise SystemExit(f"{ours['dataset']}: the two arms were scored on different held-out rows")
    reduction, low, high = reduction_range(name, y, _stored(ours["test_pred"]), _stored(alone["test_pred"]))
    shown = "{:.6g}" if name == "rmse" else "{:.5f}"
    return {
        "dataset": ours["dataset"], "metric": name, "rows_train": ours["rows_train"], "rows_test": ours["rows_test"],
        "columns": ours["numeric"] + ours["categorical"] + ours["dates"],
        "alone": shown.format(alone["score"]), "parleml": shown.format(ours["score"]),
        "lower_error_pct": f"{100.0 * reduction:.2f}", "low_pct": f"{100.0 * low:.2f}",
        "high_pct": f"{100.0 * high:.2f}",
        "tree_weight_pct": f"{100.0 * ours['tree_weight']:.1f}",
        "tree_weight_alone_pct": f"{100.0 * alone['tree_weight']:.1f}",
        "train_s_alone": f"{alone['training_s']:.0f}", "train_s_parleml": f"{ours['training_s']:.0f}",
        "planning_s": f"{ours['planning_s']:.0f}" if ours.get("planning_s") is not None else "",
        "fit_s_alone": f"{alone['fit_s']:.0f}", "fit_s_parleml": f"{ours['fit_s']:.0f}",
        "models_alone": alone["models_trained"], "models_parleml": ours["models_trained"],
        "predict_s_alone": f"{alone['predict_s']:.2f}", "predict_s_parleml": f"{ours['predict_s']:.2f}",
    }


def _stored(pred: Sequence[Any]) -> np.ndarray:
    """A record's held-out predictions as the metrics read them. A record keeps 7 significant digits of each value,
    so a row of class probabilities sums to one only to that precision: each row is scaled back to one."""
    values = np.asarray(pred, dtype=float)
    return values / values.sum(axis=1, keepdims=True) if values.ndim == 2 else values


def reduction_range(name: str, y: np.ndarray, ours: np.ndarray, theirs: np.ndarray) -> tuple[float, float, float]:
    """How much lower the error of ``ours`` is than that of ``theirs`` on the held-out rows (``1 -`` the ratio of the
    errors), and the 2.5% and 97.5% points of that reduction over :data:`RESAMPLES` resamples of the rows."""
    def reduction(rows: np.ndarray | slice) -> float:
        return 1.0 - error(name, metric(name, y[rows], ours[rows])) / error(name, metric(name, y[rows], theirs[rows]))

    classes = 0 if name == "rmse" else len(np.unique(y))
    rng = np.random.default_rng(SEED)
    drawn: list[float] = []
    while len(drawn) < RESAMPLES:
        pick = rng.integers(0, len(y), len(y))
        if classes and len(np.unique(y[pick])) < classes:
            continue
        drawn.append(reduction(pick))
    low, high = np.quantile(np.asarray(drawn), [0.025, 0.975])
    return reduction(slice(None)), float(low), float(high)


def verdict(low: float, high: float) -> str:
    """``ahead`` when the whole range is above zero, ``behind`` when it is below zero, else ``level``."""
    return "ahead" if low > 0 else "behind" if high < 0 else "level"


def render(records: Sequence[Record], lines: Sequence[Mapping[str, Any]]) -> str:
    """The report: the table, the count of splits in each verdict, the splits left out (:func:`incomplete`), the
    fits retried (:func:`retried`) and the runs that made the numbers."""
    left_out, again = incomplete(records), retried(records)
    if not lines:
        raise SystemExit("no split has a fit of both arms" + "".join(f"\n  {said}" for said in left_out))
    preset = next(iter(records))["roster"]
    head = ["Dataset", "Split", "Metric", "AutoGluon alone", "ParleML", "Lower error", "Range", "Verdict",
            "Tree weight (alone → ParleML)", "Training budget s (alone → ParleML)", "Planning s",
            "Fit s (alone → ParleML)", "Models (alone → ParleML)", "Predict s (alone → ParleML)"]
    rows, counts = [], {"ahead": 0, "level": 0, "behind": 0}
    for entry in lines:
        found = verdict(float(entry["low_pct"]), float(entry["high_pct"]))
        counts[found] += 1
        rows.append([entry["dataset"], entry["split"], entry["metric"], entry["alone"], entry["parleml"],
                     f"{entry['lower_error_pct']}%", f"{entry['low_pct']}% to {entry['high_pct']}%", found,
                     f"{entry['tree_weight_alone_pct']}% → {entry['tree_weight_pct']}%",
                     f"{entry['train_s_alone']} → {entry['train_s_parleml']}", entry["planning_s"] or "–",
                     f"{entry['fit_s_alone']} → {entry['fit_s_parleml']}",
                     f"{entry['models_alone']} → {entry['models_parleml']}",
                     f"{entry['predict_s_alone']} → {entry['predict_s_parleml']}"])
    summary = ", ".join(f"{name} on {count}" for name, count in counts.items())
    parts = [
        f"## ParleML's feature engineering in front of AutoGluon's {preset} preset",
        markdown(head, rows),
        f"ParleML's template over {len(lines)} split(s): {summary}. A range is the 2.5% to 97.5% span of the "
        f"reduction over {RESAMPLES:,} resamples of the held-out rows; ahead means the whole range is above zero, "
        "behind that it is below zero. A training budget is the seconds AutoGluon's training was given, not the "
        "seconds it used.",
    ]
    if left_out:
        parts.append(f"{len(left_out)} split(s) where an arm failed or has no fit, not in the table or the "
                     "counts:\n\n" + "\n".join(f"- {said}" for said in left_out))
    if again:
        parts.append("Fits that succeeded after failed attempts:\n\n" + "\n".join(f"- {said}" for said in again))
    parts.append(runs(records, list(TITLES), TITLES))
    return "\n\n".join(parts)


if __name__ == "__main__":
    sys.exit(main())
