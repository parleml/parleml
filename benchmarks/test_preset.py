# SPDX-License-Identifier: MIT
"""Checks of the comparison of an AutoGluon preset with and without ParleML's feature engineering, without fitting a
model: ``python -m pytest test_preset.py``."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import compare_preset
import preset_report
from arms import AUTOGLUON_VERSION
from compare_preset import PresetFit, blend_weights, predict_seconds, run_one, tree_weight
from preset_report import FIELDS, RESAMPLES, reduction_range, verdict
from recording import HARNESS_VERSION, fit_name, key
from scoring import error, metric
from tabarena import Split

ENV = {"versions": {"autogluon.tabular": "1.6.3", "parleml-ml4": "0.9.0"}, "parleml_code": "abc",
       "machine": {"processor": "cpu", "ram_gb": 16, "image": None}}
ENTRY = {"name": "toy", "rows": 8, "revision": "r" * 40, "path": "toy/1",
         "sha256": {"table": "t" * 64, "task": "0" * 64, "splits": "0" * 64, "dtypes": "0" * 64}}


def _args(**extra: object) -> argparse.Namespace:
    return argparse.Namespace(**{"repeat": 0, "seed": 0, "cpus": 1, "time_limit": 60, "keep_models": None,
                                 "preset": "best_quality", **extra})


def _binary_split() -> Split:
    return Split("toy", pd.DataFrame({"x": np.arange(8.0), "y": [0, 1] * 4}), "y", "binary", "auc", np.arange(4),
                 np.arange(4, 8), ["x"], [], [])


class _Predictor:
    """AutoGluon's predictor as the comparison reads it: its shipped model, its models, a blend's fold weights."""

    model_best = "WeightedEnsemble_L3"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def model_names(self) -> list[str]:
        return ["LightGBM_BAG_L1", "NeuralNetTorch_BAG_L1", "CatBoost_BAG_L2", "WeightedEnsemble_L3"]

    def model_info(self, name: str) -> dict:
        assert name == self.model_best
        return {"children_info": {"S1F1": {"model_weights": {"LightGBM_BAG_L1": 0.5, "NeuralNetTorch_BAG_L1": 0.5}},
                                  "S1F2": {"model_weights": {"CatBoost_BAG_L2": 1.0}}}}

    def persist(self) -> None:
        self.calls.append("persist")

    def unpersist(self) -> None:
        self.calls.append("unpersist")


class _Model:
    """What predicts: class probabilities for the held-out rows, each call noted on the predictor's list."""

    def __init__(self, predictor: _Predictor, rows: np.ndarray) -> None:
        self._predictor, self._rows = predictor, rows

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        self._predictor.calls.append("predict")
        return pd.DataFrame(self._rows[:len(X)], columns=[0, 1])


def test_a_blends_weights_are_the_mean_of_its_fold_blends_and_a_single_model_weighs_one() -> None:
    weights = blend_weights(_Predictor(), "WeightedEnsemble_L3")     # type: ignore[arg-type]
    assert weights == {"LightGBM_BAG_L1": 0.25, "NeuralNetTorch_BAG_L1": 0.25, "CatBoost_BAG_L2": 0.5}
    assert blend_weights(_Predictor(), "LightGBM_FE_r131_BAG_L1") == {"LightGBM_FE_r131_BAG_L1": 1.0}   # type: ignore[arg-type]


def test_the_tree_weight_is_the_share_on_tree_models_of_any_layer_and_either_arm() -> None:
    assert tree_weight({"LightGBM_BAG_L1": 0.25, "NeuralNetTorch_BAG_L1": 0.25, "CatBoost_BAG_L2": 0.5}) == 0.75
    assert tree_weight({"LightGBM_FE_r131_BAG_L1": 1.0, "ExtraTrees_FE_BAG_L2": 1.0, "TabM_BAG_L1": 2.0}) == 0.5
    assert tree_weight({"NeuralNetFastAI_BAG_L1": 1.0}) == 0.0


def test_the_prediction_time_is_measured_with_the_models_in_memory_and_releases_them() -> None:
    predictor = _Predictor()
    fitted = PresetFit(_Model(predictor, np.full((4, 2), 0.5)), predictor, 60.0)     # type: ignore[arg-type]
    split = _binary_split()
    seconds = predict_seconds(fitted, split.test.drop(columns=["y"]), split)
    assert seconds >= 0.0
    assert predictor.calls == ["persist", *["predict"] * (1 + compare_preset.PREDICT_CALLS), "unpersist"]


def test_each_arms_record_keeps_its_score_times_and_blend_and_no_model_of_its_own_scores(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A record says what the arm scored and shipped, how long each part took, how many models it trained and the
    tree share of its blend; it holds no score of a single model and nothing of how ParleML chose its columns."""
    split = _binary_split()
    rows = np.array([[0.8, 0.2], [0.3, 0.7], [0.6, 0.4], [0.1, 0.9]])

    def fitted(arm: str, preset: str, split: Split, *, path: str, time_limit: int, **kwargs: object) -> PresetFit:
        Path(path).mkdir(parents=True)
        predictor = _Predictor()
        return PresetFit(_Model(predictor, rows), predictor,                     # type: ignore[arg-type]
                         time_limit * (1.5 if arm == "parleml" else 1.0), 12.3 if arm == "parleml" else None)

    monkeypatch.setattr(compare_preset, "fit", fitted)
    records = {}
    for arm in compare_preset.ARMS:
        header = compare_preset.header(ENTRY, 0, arm, _args(), ENV)
        records[arm] = run_one(arm, _args(), split, header, tmp_path)
        json.dumps(records[arm], allow_nan=False)
    alone, ours = records["autogluon"], records["parleml"]
    assert alone["score"] == ours["score"] == metric("auc", split.test["y"].to_numpy(), rows[:, 1])
    assert ours["test_pred"] == [0.2, 0.7, 0.4, 0.9] and ours["test_y"] == [0, 1, 0, 1]
    assert ours["shipped"] == "WeightedEnsemble_L3" and ours["models_trained"] == 4 and ours["tree_weight"] == 0.75
    assert (alone["training_s"], ours["training_s"]) == (60.0, 90.0)
    assert ours["planning_s"] == 12.3 and "planning_s" not in alone
    assert ours["roster"] == "best_quality" and "fit_s" in ours and "predict_s" in ours
    assert not {"models", "model_test_pred", "columns", "stage_gate", "ensemble_gate"} & set(ours)
    assert key(alone) != key(ours)
    assert not (tmp_path / fit_name("toy", 0, 0, "best_quality", "parleml")).exists()


def test_a_reduction_and_its_range_are_those_of_one_resample_at_a_time() -> None:
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 200)
    ours = np.clip(0.5 + 0.35 * (y - 0.5) + rng.normal(0, 0.2, 200), 0.01, 0.99)
    theirs = np.clip(0.5 + 0.25 * (y - 0.5) + rng.normal(0, 0.2, 200), 0.01, 0.99)
    reduction, low, high = reduction_range("auc", y, ours, theirs)
    whole = 1.0 - error("auc", metric("auc", y, ours)) / error("auc", metric("auc", y, theirs))
    assert reduction == pytest.approx(whole)
    draws, drawn = np.random.default_rng(0), []
    while len(drawn) < RESAMPLES:
        pick = draws.integers(0, 200, 200)
        if len(np.unique(y[pick])) < 2:
            continue
        drawn.append(1.0 - (1.0 - metric("auc", y[pick], ours[pick])) / (1.0 - metric("auc", y[pick], theirs[pick])))
    assert (low, high) == pytest.approx(tuple(np.quantile(drawn, [0.025, 0.975])))
    assert low < reduction < high


def test_a_split_is_ahead_or_behind_only_when_its_whole_range_is_on_one_side_of_zero() -> None:
    assert [verdict(1.0, 9.0), verdict(-2.0, 5.0), verdict(-7.0, -0.5), verdict(0.0, 4.0)] == [
        "ahead", "level", "behind", "level"]


def _record(arm: str, y: np.ndarray, pred: np.ndarray, **extra: object) -> dict:
    return {"harness": HARNESS_VERSION, "roster": "best_quality", "dataset": "toy", "revision": ENTRY["revision"],
            "table_sha256": ENTRY["sha256"]["table"], "repeat": 0, "fold": 0, "arm": arm, "task": "binary",
            "metric": "auc", "rows_train": 400, "rows_test": len(y), "numeric": 3, "categorical": 2, "dates": 0,
            "seed": 0, "time_limit": 3600, "cpus": 8, **ENV, "score": metric("auc", y, pred),
            "test_y": y.tolist(), "test_pred": pred.tolist(), "shipped": "WeightedEnsemble_L3", "fit_s": 3608.2,
            "predict_s": 1.5, "models_trained": 46, "tree_weight": 0.545, "training_s": 3600.0, **extra}


def test_the_report_writes_one_line_per_split_in_the_tables_columns(tmp_path: Path,
                                                                    capsys: pytest.CaptureFixture[str]) -> None:
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 300)
    strong = np.clip(0.5 + 0.45 * (y - 0.5) + rng.normal(0, 0.1, 300), 0.01, 0.99)
    weak = np.clip(0.5 + 0.10 * (y - 0.5) + rng.normal(0, 0.2, 300), 0.01, 0.99)
    results = tmp_path / "toy-preset-best_quality.jsonl"
    lines = [_record("autogluon", y, weak),
             _record("parleml", y, strong, fit_s=6600.4, predict_s=24.71, models_trained=47, tree_weight=0.938,
                     training_s=5400.0, planning_s=1046.0)]
    results.write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    out = tmp_path / "table.csv"
    assert preset_report.main([str(results), "--csv", str(out)]) == 0
    with out.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == list(FIELDS) and len(rows) == 1
    row = rows[0]
    assert (row["dataset"], row["metric"], row["rows_train"], row["rows_test"], row["columns"]) == (
        "toy", "auc", "400", "300", "5")
    assert row["alone"] == f"{metric('auc', y, weak):.5f}" and row["parleml"] == f"{metric('auc', y, strong):.5f}"
    assert float(row["low_pct"]) < float(row["lower_error_pct"]) < float(row["high_pct"])
    assert (row["tree_weight_alone_pct"], row["tree_weight_pct"]) == ("54.5", "93.8")
    assert (row["train_s_alone"], row["train_s_parleml"], row["planning_s"]) == ("3600", "5400", "1046")
    assert (row["fit_s_alone"], row["fit_s_parleml"]) == ("3608", "6600")
    assert (row["models_alone"], row["models_parleml"]) == ("46", "47")
    assert (row["predict_s_alone"], row["predict_s_parleml"]) == ("1.50", "24.71")
    text = capsys.readouterr().out
    assert "best_quality preset" in text and "ahead on 1, level on 0, behind on 0" in text
    assert "| toy | fold 0 | auc |" in text


def test_the_report_leaves_out_a_split_an_arm_failed_and_refuses_other_results(tmp_path: Path) -> None:
    y, pred = np.array([0, 1, 0, 1]), np.array([0.2, 0.7, 0.4, 0.9])
    failed = {k: v for k, v in _record("parleml", y, pred).items() if k not in ("score", "test_pred")}
    assert preset_report.table([_record("autogluon", y, pred), {**failed, "error": "MemoryError"}]) == []
    with pytest.raises(SystemExit, match="no split has a fit of both arms"):
        preset_report.render([_record("autogluon", y, pred)], [])
    with pytest.raises(SystemExit, match=r"reads compare_preset\.py's results"):
        preset_report.table([_record("parleml-fe", y, pred)])
    with pytest.raises(SystemExit, match="different held-out rows"):
        preset_report.line(_record("autogluon", y[::-1], pred), _record("parleml", y, pred))


def test_the_report_lists_the_splits_it_leaves_out_and_the_retried_fits_and_keeps_its_counts() -> None:
    """A split where an arm failed or was not fitted is listed with the failure's type, outside the table and the
    counts; a fit that succeeded after failed attempts stays in the table and is listed with their count. The
    training column is labelled a budget."""
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 200)
    good = np.clip(0.5 + 0.45 * (y - 0.5) + rng.normal(0, 0.1, 200), 0.01, 0.99)
    weak = np.clip(0.5 + 0.10 * (y - 0.5) + rng.normal(0, 0.2, 200), 0.01, 0.99)
    failed = {k: v for k, v in _record("parleml", y, good, fold=1).items() if k not in ("score", "test_pred")}
    records = [_record("autogluon", y, weak, failed_attempts=0), _record("parleml", y, good, failed_attempts=2),
               _record("autogluon", y, weak, fold=1, failed_attempts=0),
               {**failed, "error": "MemoryError", "failed_attempts": 0},
               _record("autogluon", y, weak, fold=2, failed_attempts=0)]
    lines = preset_report.table(records)
    assert [entry["split"] for entry in lines] == ["fold 0"]
    assert preset_report.incomplete(records) == [
        "toy fold 1: ParleML's AutoGluon template failed (MemoryError)",
        "toy fold 2: ParleML's AutoGluon template not fitted"]
    assert preset_report.retried(records) == ["toy fold 0, ParleML's AutoGluon template: 2 failed attempt(s) before"]
    text = preset_report.render(records, lines)
    assert "over 1 split(s): ahead on 1, level on 0, behind on 0" in text
    assert "2 split(s) where an arm failed or has no fit, not in the table or the counts" in text
    assert "- toy fold 1: ParleML's AutoGluon template failed (MemoryError)" in text
    assert "- toy fold 0, ParleML's AutoGluon template: 2 failed attempt(s) before" in text
    assert "Training budget s (alone → ParleML)" in text
    with pytest.raises(SystemExit, match=r"no split has a fit of both arms\n  toy fold 1: .*failed \(MemoryError\)"):
        preset_report.render(records[2:4], [])


def test_the_preset_environment_installs_every_model_of_the_preset_at_the_pinned_autogluon() -> None:
    lines = [line for line in compare_preset.REQUIREMENTS_PRESET.read_text(encoding="utf-8").splitlines()
             if line and not line.startswith("#")]
    assert f"autogluon.tabular[all]=={AUTOGLUON_VERSION}" in lines
    shared = Path(__file__).with_name("requirements.txt").read_text(encoding="utf-8").splitlines()
    assert all(line in shared for line in lines if line.startswith(("parleml-", "pyarrow", "psutil", "filelock")))


def test_every_setting_of_the_parleml_arm_exists_on_the_autogluon_template() -> None:
    """The arm starts from ParleML's AutoGluon template on the preset and sets only what names the data and the run."""
    presets = pytest.importorskip("parleml_ml4.config.presets")
    cfg = presets.autogluon(compare_preset.DEFAULT_PRESET)
    assert cfg.roster.autogluon_preset == compare_preset.DEFAULT_PRESET
    for section, leaf in (("data", "target_column"), ("data", "num_features"), ("data", "cat_features"),
                          ("data", "time_domain"), ("execution", "seed"), ("execution", "n_jobs"),
                          ("execution", "device"), ("engine", "time_limit"), ("engine", "verbosity")):
        assert hasattr(getattr(cfg, section), leaf), f"{section}.{leaf}"
    assert hasattr(cfg, "ml_task") and hasattr(cfg, "eval_metric")
