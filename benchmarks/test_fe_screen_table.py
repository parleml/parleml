# SPDX-License-Identifier: MIT
"""Checks of the table of parleml-fe in front of a foundation model, without fitting a model:
``python -m pytest test_fe_screen_table.py``."""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import fe_screen_table
from scoring import metric


def _fit(dataset: str, arm: str, fold: int, error: float, columns: int, rows_train: int = 100, **extra: Any
         ) -> dict[str, Any]:
    """A screen record whose RMSE on 200 held-out rows is ``error`` exactly."""
    y, pred = np.zeros(200), np.full(200, error)
    return {"roster": "tabpfn", "dataset": dataset, "repeat": 0, "fold": fold, "arm": arm, "task": "regression",
            "metric": "rmse", "rows_train": rows_train, "rows_test": len(y), "score": metric("rmse", y, pred),
            "columns": {"mean": float(columns), "min": columns, "max": columns}, "test_y": y.tolist(),
            "test_pred": pred.tolist(), **extra}


def _screen() -> list[dict[str, Any]]:
    """``words``: the arm's error is half the raw columns' on both splits. ``plain``: the arm was skipped (nothing to
    add). ``coin``: lower on one split and higher on the other by the same ratio."""
    return [
        *(_fit("words", arm, fold, error, columns, 300)
          for fold in (0, 1) for arm, error, columns in (("screen-raw", 2.0, 5), ("screen-content", 1.0, 9))),
        _fit("plain", "screen-raw", 0, 1.0, 4), {**_fit("plain", "screen-content", 0, 1.0, 4), "skipped": "no column"},
        *(_fit("coin", arm, fold, error, 6, 200) for fold, arm, error in (
            (0, "screen-raw", 1.0), (0, "screen-content", 0.5), (1, "screen-raw", 1.0), (1, "screen-content", 2.0))),
    ]


def test_one_line_per_table_the_arm_was_fitted_on_smallest_first() -> None:
    coin, words = fe_screen_table.rows(_screen(), "screen-content")
    assert (coin["dataset"], words["dataset"]) == ("coin", "words")
    assert words == {"dataset": "words", "model": "tabpfn", "arm": "screen-content", "metric": "rmse",
                     "rows_train": 300, "folds": 2, "raw": "2.0000", "fe": "1.0000", "lower_pct": "50.00",
                     "clear": "win", "lower_folds": 2, "cols_raw": "5", "cols_fe": "9"}
    assert coin["lower_pct"] == "0.00" and coin["clear"] == "tie" and coin["lower_folds"] == 1
    assert list(words) == fe_screen_table.FIELDS


def test_a_failed_fit_is_refused() -> None:
    failed = [{**r, "error": "MemoryError"} if (r["dataset"], r["fold"], r["arm"]) == ("words", 1, "screen-raw") else r
              for r in _screen()]
    with pytest.raises(ValueError, match=r"words split .*: no measured fit of screen-raw"):
        fe_screen_table.rows(failed, "screen-content")
