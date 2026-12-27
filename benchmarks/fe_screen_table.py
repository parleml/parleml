# SPDX-License-Identifier: MIT
"""The table of parleml-fe in front of a tabular foundation model, from a results file of the screen (``fe_screen.py``).

    python fe_screen_table.py results/<suite>-screen.jsonl --arm screen-content --out fe-foundation-results.csv

One line per table where the arm was fitted (``--arm``: ``screen-content``, the table's own columns with parleml-fe's
content attributes, or ``screen-family``, the output of parleml-fe's foundation family): the model's mean score over
the splits on the table's own columns (``screen-raw``) and with the arm, how much lower the arm's error is and whether
that is clear of the splits' noise (the harness's comparison: its gain and the verdict of its 95% interval,
:func:`reporting.compare`), the splits it is lower in, and the columns the model read. A table where the arm was
skipped (it has no such column) has no line; a table with a failed fit is refused, since the table shows measured
scores only.
"""
from __future__ import annotations

import argparse
import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from reporting import by_dataset, compare, read, verdict

RAW_ARM = "screen-raw"
FIELDS = ["dataset", "model", "arm", "metric", "rows_train", "folds", "raw", "fe", "lower_pct", "clear",
          "lower_folds", "cols_raw", "cols_fe"]


def rows(records: Sequence[Mapping[str, Any]], arm: str) -> list[dict[str, Any]]:
    """The table's lines from the screen's ``records`` of one model, for ``arm`` against the raw columns, smallest
    table first."""
    fitted = [r for r in records if r["arm"] in (RAW_ARM, arm) and "skipped" not in r]
    out: list[dict[str, Any]] = []
    for dataset, fits in by_dataset(fitted).items():
        splits = sorted(split for split, a in fits if a == arm)
        if not splits:
            continue                                    # the arm has no column to add here, or was not run yet
        for split in splits:
            for a in (arm, RAW_ARM):
                if (split, a) not in fits or "error" in fits[(split, a)]:
                    raise ValueError(f"{dataset} split {split}: no measured fit of {a}")
        first = fits[(splits[0], arm)]
        lift = compare(fits, RAW_ARM, str(first["metric"]), ours=arm)
        if lift is None or "failed" in lift:
            raise ValueError(f"{dataset}: {arm} and {RAW_ARM} share no measured split")

        def mean(of: str, value: Any, fits: Any = fits, splits: Any = splits) -> float:
            return sum(value(fits[(split, of)]) for split in splits) / len(splits)

        out.append({
            "dataset": dataset, "model": first["roster"], "arm": arm, "metric": first["metric"],
            "rows_train": first["rows_train"], "folds": len(splits),
            "raw": f"{mean(RAW_ARM, lambda r: r['score']):.4f}", "fe": f"{mean(arm, lambda r: r['score']):.4f}",
            "lower_pct": f"{lift['lift']:.2f}", "clear": verdict(lift, ours=arm),
            "lower_folds": sum(ratio < 0 for ratio in lift["split_log_ratios"].values()),
            "cols_raw": f"{mean(RAW_ARM, lambda r: r['columns']['mean']):.0f}",
            "cols_fe": f"{mean(arm, lambda r: r['columns']['mean']):.0f}",
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", required=True, choices=("screen-content", "screen-family"))
    args = parser.parse_args()
    table = rows(read([args.results]), args.arm)
    if len({row["model"] for row in table}) > 1:
        raise SystemExit("the file holds more than one model: the table is of one")
    with args.out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    print(f"{len(table)} tables -> {args.out}")


if __name__ == "__main__":
    main()
