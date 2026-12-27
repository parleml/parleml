# SPDX-License-Identifier: MIT
"""The table of feature engineering in front of AutoGluon's Best quality preset on parleml.com/fe, from the fits of
``preset_hour_check.py``:

    python preset_hour_table.py <code root> <records folder> --out fe-preset-results.csv
           --tables <dataset>=<folder prefix>,... [--cache <folder of downloaded tables>]

``<code root>`` is this folder, as for ``preset_hour_check.py``.

For each table the records folder holds two fits of fold 0: ``<prefix>-90`` (the template with feature engineering in
front, arm ``parleml_fe``) and ``<prefix>-alone60`` (AutoGluon alone, arm ``alone``), each with its record and its
saved predictor. One line per table:

- each fit's score on the test rows, from the predictor's own prediction on the raw rows (it must agree with the
  score the fit recorded to four digits, or the table is refused);
- how much lower the template's error is than AutoGluon alone's, with the 2.5% and 97.5% points of that reduction
  over 2,000 resamples of the test rows (drawn with replacement, the same draw for both fits). Error is 1 - AUC,
  the log loss or, for a regression, the RMSE of the predictions the fit kept (``<arm>.test_pred.npy``). The range
  holds the two fitted predictors fixed: it says how much the choice of test rows moves the gap, not what another
  fold or another fit would give;
- the share of the template's final blend that tree models carry (the weights of its members named after LightGBM,
  CatBoost, XGBoost, random forest or extra trees), and the same for AutoGluon alone;
- the seconds each fit had for AutoGluon's training, the seconds of feature engineering's planning, the seconds of
  each whole fit, the models each trained, and the seconds each takes to predict the test rows (models in memory,
  the median of three calls).

It prints each table's line as it is written, then the same in words (:func:`summary`).
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import statistics
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from preset_hour_places import places

warnings.filterwarnings("ignore")

FIELDS = ["dataset", "metric", "rows_train", "rows_test", "columns", "alone", "parleml", "lower_error_pct", "low_pct",
          "high_pct", "tree_weight_pct", "tree_weight_alone_pct", "train_s_alone", "train_s_parleml", "planning_s",
          "fit_s_alone", "fit_s_parleml", "models_alone", "models_parleml", "predict_s_alone", "predict_s_parleml"]
TREES = ("LightGBM", "CatBoost", "XGBoost", "RandomForest", "ExtraTrees")
RESAMPLES = 2000
#: How far the error a fit recorded may be from the one its saved predictor gives now, as a share of the error (of 1
#: when the error is under 1).
TOLERANCE = 1e-4


def _error(truth: np.ndarray, proba: np.ndarray, classes: list[Any], metric: str) -> float:
    from sklearn.metrics import log_loss, roc_auc_score

    if metric == "rmse":
        return float(np.sqrt(np.mean((truth - proba) ** 2)))
    if metric == "auc":
        return 1.0 - float(roc_auc_score(truth == classes[-1], proba[:, -1]))
    return float(log_loss(truth, proba, labels=classes))


def _tree_weight(record: dict[str, Any]) -> float:
    weights = record["weights"][record["best"]]
    return 100.0 * sum(w for name, w in weights.items() if name.startswith(TREES)) / sum(weights.values())


def _predict_seconds(predictor: Any, rows: Any, store: Any, regression: bool) -> float:
    predict = predictor.predict if regression else predictor.predict_proba
    with store:
        predictor.persist()
        predict(rows)
        seconds = []
        for _ in range(3):
            started = time.perf_counter()
            predict(rows)
            seconds.append(time.perf_counter() - started)
        predictor.unpersist()
    return statistics.median(seconds)


def row(root: Path, records: Path, dataset: str, prefix: str, cache: Path) -> dict[str, Any]:
    from autogluon.tabular import TabularPredictor
    from parleml_ml4.engine import fe_bridge

    import tabarena

    suite = json.loads(places(root)[1].read_text("utf-8"))
    entry = next(e for e in suite["datasets"] if e["name"] == dataset)
    split = tabarena.load(entry, 0, cache)
    regression = split.task == "regression"
    metric = "rmse" if regression else "auc" if split.metric == "auc" else "logloss"
    x, truth = split.test.drop(columns=[split.target]), split.test[split.target].to_numpy()

    def load(folder: str, arm: str) -> Any:
        return TabularPredictor.load(str(records / folder / f"model-{arm}"), require_version_match=False,
                                     require_py_version_match=False)

    with_fe, alone = load(f"{prefix}-90", "parleml_fe"), load(f"{prefix}-alone60", "alone")
    rec_fe = json.loads((records / f"{prefix}-90" / "parleml_fe.json").read_text("utf-8"))
    rec_alone = json.loads((records / f"{prefix}-alone60" / "alone.json").read_text("utf-8"))
    classes: list[Any] = []
    if regression:
        # The predictions each fit kept, in the target's own units (the template's are its pipeline's).
        truth = truth.astype(float)
        a = np.load(records / f"{prefix}-90" / "parleml_fe.test_pred.npy")
        b = np.load(records / f"{prefix}-alone60" / "alone.test_pred.npy")
    else:
        with fe_bridge.attached(with_fe):
            p_fe = with_fe.predict_proba(x)
        p_alone = alone.predict_proba(x)
        classes = list(p_alone.columns)
        if list(p_fe.columns) != classes:
            raise ValueError(f"{dataset}: the two fits name their classes differently")
        a, b = p_fe.to_numpy(), p_alone.to_numpy()
    e_fe, e_alone = _error(truth, a, classes, metric), _error(truth, b, classes, metric)

    for record, error in ((rec_fe, e_fe), (rec_alone, e_alone)):
        if regression:
            recorded_error = record["final_test"]["value"]
        else:
            recorded = next(m["test"] for m in record["board"] if m["model"] == record["best"])
            recorded_error = 1.0 - recorded if metric == "auc" else -recorded
        # The check is against a mix-up (another predictor, other rows), which moves the error in its first digits.
        # A predictor loaded from disk does not repeat the fit's own prediction to the last bit, and a few pairs of
        # near-equal rows changing places moves an AUC in its sixth digit (jm1: 0.2352362 against 0.2352394).
        if abs(recorded_error - error) > TOLERANCE * max(1.0, abs(error)):
            raise ValueError(f"{dataset} {record['arm']}: the fit recorded {recorded_error}, "
                             f"the predictor gives {error}")

    rng = np.random.default_rng(0)
    reductions: list[float] = []
    while len(reductions) < RESAMPLES:
        pick = rng.integers(0, len(truth), len(truth))
        if not regression and len(np.unique(truth[pick])) < len(classes):
            continue
        reductions.append(1.0 - _error(truth[pick], a[pick], classes, metric)
                          / _error(truth[pick], b[pick], classes, metric))
    low, high = np.quantile(np.asarray(reductions), [0.025, 0.975])
    shown = (lambda e: 1.0 - e) if metric == "auc" else (lambda e: e)
    return {
        "dataset": dataset, "metric": metric, "rows_train": len(split.train), "rows_test": len(split.test),
        "columns": len(split.numeric) + len(split.categorical) + len(split.dates),
        "alone": f"{shown(e_alone):.6g}" if regression else f"{shown(e_alone):.5f}",
        "parleml": f"{shown(e_fe):.6g}" if regression else f"{shown(e_fe):.5f}",
        "lower_error_pct": f"{100.0 * (1.0 - e_fe / e_alone):.2f}", "low_pct": f"{100.0 * low:.2f}",
        "high_pct": f"{100.0 * high:.2f}",
        "tree_weight_pct": f"{_tree_weight(rec_fe):.1f}", "tree_weight_alone_pct": f"{_tree_weight(rec_alone):.1f}",
        "train_s_alone": f"{rec_alone.get('training_s', rec_alone['time_limit']):.0f}",
        "train_s_parleml": f"{rec_fe.get('training_s', rec_fe['time_limit']):.0f}",
        "planning_s": f"{rec_fe['planning_s']:.0f}", "fit_s_alone": f"{rec_alone['fit_s']:.0f}",
        "fit_s_parleml": f"{rec_fe['fit_s']:.0f}",
        "models_alone": rec_alone["models"], "models_parleml": rec_fe["models"],
        "predict_s_alone": f"{_predict_seconds(alone, x, contextlib.nullcontext(), regression):.2f}",
        "predict_s_parleml": f"{_predict_seconds(with_fe, x, fe_bridge.attached(with_fe), regression):.2f}",
    }


def summary(line: dict[str, Any]) -> str:
    """One table's line in words: the two scores with the metric's direction, how much lower or higher the
    template's error is, and ahead, level or behind (ahead or behind only when the whole range of the resampled
    test rows is on one side of zero)."""
    metric = {"auc": "AUC (higher is better)", "logloss": "log loss (lower is better)",
              "rmse": "RMSE (lower is better)"}[line["metric"]]
    lift, low, high = (float(line[key]) for key in ("lower_error_pct", "low_pct", "high_pct"))
    verdict = "ahead" if low > 0 else "behind" if high < 0 else "level"
    return (f"{line['dataset']}: {metric}: AutoGluon alone {line['alone']}, with parleml-fe in front "
            f"{line['parleml']}: error {abs(lift):.1f}% {'lower' if lift >= 0 else 'higher'} with parleml-fe "
            f"(range over resampled test rows {low:.1f}% to {high:.1f}%): {verdict}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("records", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tables", required=True,
                        help="<dataset>=<folder prefix>, comma-separated, in the page's order")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "parleml-bench")
    args = parser.parse_args()
    for folder in places(args.root.resolve())[0]:
        sys.path.insert(0, str(folder))
    lines = []
    for pair in args.tables.split(","):
        dataset, prefix = pair.split("=")
        lines.append(row(args.root.resolve(), args.records, dataset, prefix, args.cache))
        print(json.dumps(lines[-1]), flush=True)
        print(summary(lines[-1]), flush=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(lines)
    print(f"wrote {args.out}: {len(lines)} tables")


if __name__ == "__main__":
    main()
