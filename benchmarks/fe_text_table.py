# SPDX-License-Identifier: MIT
"""One model family's table over chosen tables of a comparison, from a results file of ``compare_fe.py``.

    python fe_text_table.py results/all36-fe.jsonl --family lightgbm --tables <table>,<table>,... --out table.csv

One line per table named in ``--tables``: each arm's mean score over the folds, how much lower parleml-fe's error is
than the same model's on its raw columns and than with TabPrep (the mean of the folds' reductions), the folds it is
ahead in, and the columns each model read. The arms read are the family's three stock fits: ``autogluon``,
``autogluon-prep`` and ``parleml-fe``. A table without all three on the same folds is refused, since a comparison of
different folds is not one; so is a failed fit.
"""
from __future__ import annotations

import argparse
import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from recording import records as read_records

RAW_ARM, PREP_ARM, FE_ARM = "autogluon", "autogluon-prep", "parleml-fe"
ARMS = (RAW_ARM, PREP_ARM, FE_ARM)
FIELDS = ["dataset", "metric", "rows_train", "folds", "autogluon", "tabprep", "parleml", "vs_autogluon_pct",
          "vs_tabprep_pct", "ahead_autogluon", "ahead_tabprep", "cols_autogluon", "cols_tabprep", "cols_parleml"]

__all__ = ["ARMS", "FIELDS", "main", "of_family", "rows"]


def _error(record: Mapping[str, Any]) -> float:
    return float(1.0 - record["score"] if record["metric"] == "auc" else record["score"])


def _columns(record: Mapping[str, Any]) -> float:
    """The columns the fit's model read: the mean over its fold models (one model per fit in this comparison)."""
    counts = record.get("columns") or {}
    per_model = [counts["mean"]] if "mean" in counts else [m["mean"] for m in counts.values()]
    if not per_model:
        raise ValueError(f"{record['dataset']} fold {record['fold']} {record['arm']}: the record holds no column count")
    return float(sum(per_model) / len(per_model))


def of_family(records: Sequence[Mapping[str, Any]], family: str) -> list[Mapping[str, Any]]:
    """The records of one family's three stock fits."""
    return [r for r in records if r.get("roster") == family and r["arm"] in ARMS]


def rows(records: Sequence[Mapping[str, Any]], tables: Sequence[str]) -> list[dict[str, Any]]:
    """The table's lines for ``tables``, smallest table first, from the three arms' ``records``."""
    by: dict[str, dict[tuple[int, str], Mapping[str, Any]]] = {}
    for record in records:
        if record["arm"] not in ARMS or record["dataset"] not in tables:
            continue
        if record.get("score") is None:
            raise ValueError(f"{record['dataset']} fold {record['fold']} {record['arm']} failed: {record.get('error')}")
        by.setdefault(record["dataset"], {})[(record["fold"], record["arm"])] = record
    unknown = sorted(set(tables) - set(by))
    if unknown:
        raise ValueError(f"--tables names tables the file does not hold: {', '.join(unknown)}")
    out = [_line(dataset, fits) for dataset, fits in by.items()]
    return sorted(out, key=lambda row: int(row["rows_train"]))


def _line(dataset: str, fits: Mapping[tuple[int, str], Mapping[str, Any]]) -> dict[str, Any]:
    folds = sorted({fold for fold, _ in fits})
    missing = [(fold, arm) for fold in folds for arm in ARMS if (fold, arm) not in fits]
    if missing:
        raise ValueError(f"{dataset}: no fit for {missing}; every arm needs the same folds")
    first = fits[(folds[0], FE_ARM)]

    def mean(arm: str, value: Any) -> float:
        return float(sum(value(fits[(fold, arm)]) for fold in folds) / len(folds))

    def against(reference: str) -> tuple[float, int]:
        reductions = [100.0 * (_error(fits[(fold, reference)]) - _error(fits[(fold, FE_ARM)]))
                      / _error(fits[(fold, reference)]) for fold in folds]
        return sum(reductions) / len(reductions), sum(r > 0 for r in reductions)

    vs_raw, ahead_raw = against(RAW_ARM)
    vs_prep, ahead_prep = against(PREP_ARM)
    return {
        "dataset": dataset, "metric": first["metric"], "rows_train": first["rows_train"], "folds": len(folds),
        "autogluon": f"{mean(RAW_ARM, lambda r: r['score']):.4f}",
        "tabprep": f"{mean(PREP_ARM, lambda r: r['score']):.4f}",
        "parleml": f"{mean(FE_ARM, lambda r: r['score']):.4f}",
        "vs_autogluon_pct": f"{vs_raw:.2f}", "vs_tabprep_pct": f"{vs_prep:.2f}",
        "ahead_autogluon": ahead_raw, "ahead_tabprep": ahead_prep,
        "cols_autogluon": f"{mean(RAW_ARM, _columns):.0f}", "cols_tabprep": f"{mean(PREP_ARM, _columns):.0f}",
        "cols_parleml": f"{mean(FE_ARM, _columns):.0f}",
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("results", type=Path, nargs="+", help="results files written by compare_fe.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tables", required=True, help="the tables of the table, comma-separated")
    parser.add_argument("--family", default="lightgbm", help="the model family whose three stock fits are read")
    args = parser.parse_args(argv)
    found = [record for path in args.results for record in read_records(path)]
    table = rows(of_family(found, args.family), tuple(name for name in args.tables.split(",") if name))
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    print(f"{len(table)} tables -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
