# SPDX-License-Identifier: MIT
"""The single tree models inside the preset check's two fits, for the explanation of its level rows on parleml.com/fe.

    python preset_hour_models.py <records folder> --out fe-preset-models.csv --tables <dataset>=<folder>,...

Reads the two records ``preset_hour_check.py`` wrote for a table (``<folder>/alone.json`` and
``<folder>/parleml_fe.json``, each with the test score of every model it trained) and writes one line per table:

- how many first-layer tree models the template trained on parleml-fe's columns that AutoGluon alone trained too (the
  same configuration of the preset, matched by name), on how many of them the template's error is lower, and the
  smallest, median and largest reduction;
- how much lower the template's error is at the first-layer blend (``WeightedEnsemble_L2`` in both fits) and at the
  model each fit shipped.

Error is 1 - AUC, the log loss or the RMSE, as in ``preset_hour_table.py``. A configuration only one of the fits
trained (it ran out of time in the other) is not counted.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

TREES = ("LightGBM", "CatBoost", "XGBoost", "RandomForest", "ExtraTrees")
#: The mark the template puts in the name of a model that reads parleml-fe's columns (``LightGBM_FE_XT_BAG_L1``).
FE_MARK = "_FE_"
FIRST_BLEND = "WeightedEnsemble_L2"
FIELDS = ["dataset", "tree_models", "tree_models_better", "min_pct", "median_pct", "max_pct", "first_blend_pct",
          "final_pct", "layers_alone", "layers_parleml"]


def _metric(record: dict[str, Any]) -> str:
    """``rmse`` for a regression record; for a classification the board's scores say which: an AUC is positive."""
    if record.get("final_test"):
        return str(record["final_test"]["metric"])
    best = next(m for m in record["board"] if m["model"] == record["best"])
    return "auc" if best["test"] > 0 else "logloss"


def _error(metric: str, test: float) -> float:
    return 1.0 - test if metric == "auc" else -test


def _reduction(metric: str, alone: float, with_fe: float) -> float:
    return 100.0 * (1.0 - _error(metric, with_fe) / _error(metric, alone))


def _alone_name(name: str, alone: dict[str, Any]) -> str | None:
    """AutoGluon's name of the configuration the template named ``name``: ``LightGBM_FE_r96_BAG_L1`` is
    ``LightGBM_r96_BAG_L1``, ``LightGBM_FE_XT_BAG_L1`` is ``LightGBMXT_BAG_L1``."""
    return next((n for n in (name.replace(FE_MARK, "_"), name.replace(FE_MARK, "")) if n in alone), None)


def line(dataset: str, folder: Path) -> dict[str, Any]:
    alone = json.loads((folder / "alone.json").read_text("utf-8"))
    with_fe = json.loads((folder / "parleml_fe.json").read_text("utf-8"))
    metric = _metric(alone)
    if _metric(with_fe) != metric:
        raise ValueError(f"{dataset}: the two records disagree on the metric")
    board_alone = {m["model"]: m for m in alone["board"]}
    board_fe = {m["model"]: m for m in with_fe["board"]}
    reductions: list[float] = []
    for name, model in board_fe.items():
        if model["level"] != 1 or FE_MARK not in name or not name.startswith(TREES):
            continue
        twin = _alone_name(name, board_alone)
        if twin is not None:
            reductions.append(_reduction(metric, board_alone[twin]["test"], model["test"]))
    if not reductions:
        raise ValueError(f"{dataset}: no tree model of the template has its twin in AutoGluon alone's fit")
    blend = (f"{_reduction(metric, board_alone[FIRST_BLEND]['test'], board_fe[FIRST_BLEND]['test']):.2f}"
             if FIRST_BLEND in board_alone and FIRST_BLEND in board_fe else "")
    final = _reduction(metric, board_alone[alone["best"]]["test"], board_fe[with_fe["best"]]["test"])
    return {
        "dataset": dataset, "tree_models": len(reductions), "tree_models_better": sum(r > 0 for r in reductions),
        "min_pct": f"{min(reductions):.2f}", "median_pct": f"{statistics.median(reductions):.2f}",
        "max_pct": f"{max(reductions):.2f}", "first_blend_pct": blend, "final_pct": f"{final:.2f}",
        "layers_alone": max(int(level) for level in alone["by_level"]) - 1,
        "layers_parleml": max(int(level) for level in with_fe["by_level"]) - 1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("records", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tables", required=True, help="<dataset>=<folder under the records folder>,...")
    args = parser.parse_args()
    lines = [line(dataset, args.records / folder)
             for dataset, folder in (pair.split("=", 1) for pair in args.tables.split(","))]
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(lines)
    for row in lines:
        print(row)


if __name__ == "__main__":
    main()
