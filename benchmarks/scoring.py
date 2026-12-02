# SPDX-License-Identifier: MIT
"""The metrics, computed the same way for every arm from its predictions on the held-out rows.

TabArena's metric per task: ROC AUC on a binary target, log-loss on a multiclass one, RMSE on a regression one. A
lift is measured on the error: ``1 - AUC`` for AUC, the metric itself for log-loss and RMSE, so "ParleML's error is
3% lower" means the same thing on every task.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, log_loss, mean_squared_error, roc_auc_score

__all__ = ["error", "held_out", "metric", "scores", "stored"]


def metric(name: str, y: np.ndarray, pred: np.ndarray) -> float:
    """``name`` ("auc", "logloss", "rmse" or "accuracy") of ``pred``: the positive class's probability on a binary
    target, a probability per class on a multiclass one, values on a regression one."""
    if name == "rmse":
        return float(np.sqrt(mean_squared_error(y, pred)))
    if name == "auc":
        return float(roc_auc_score(y, pred))
    probabilities = pred if pred.ndim == 2 else np.column_stack([1.0 - pred, pred])
    if name == "logloss":
        return float(log_loss(y, probabilities, labels=list(range(probabilities.shape[1]))))
    if name == "accuracy":
        return float(accuracy_score(y, probabilities.argmax(axis=1)))
    raise ValueError(f"unknown metric {name!r}")


def error(name: str, value: float) -> float:
    """The error a lift is measured on: ``1 - AUC``, or the loss itself."""
    if name == "auc":
        return 1.0 - value
    if name in ("logloss", "rmse"):
        return value
    raise ValueError(f"no error is defined for {name!r}")


def scores(task: str, name: str, y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """The task's metric (``score``) and, on a class target, log-loss and accuracy, from the arm's predictions."""
    flat = held_out(task, pred)
    out = {"score": metric(name, y, flat)}
    if task != "regression":
        out["logloss"] = metric("logloss", y, flat)
        out["accuracy"] = metric("accuracy", y, flat)
    return out


def held_out(task: str, pred: np.ndarray) -> np.ndarray:
    """The predictions a record keeps: the positive class's probability on a binary target, else as they are."""
    return pred[:, 1] if task == "binary" else pred


def stored(pred: np.ndarray) -> list[Any]:
    """Held-out predictions as a record stores them: each value to 7 significant digits, far below any difference the
    report's intervals resolve, which keeps a large table's record a fraction of its full-precision size."""
    return np.vectorize(lambda v: float(f"{v:.7g}"), otypes=[float])(np.asarray(pred, dtype=float)).tolist()
