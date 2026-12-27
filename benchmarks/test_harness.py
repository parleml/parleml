# SPDX-License-Identifier: MIT
"""Checks of the harness itself, without fitting a model: ``python -m pytest test_harness.py``."""
from __future__ import annotations

import argparse
import csv
import importlib
import io
import json
import re
import sys
import time
import types
import urllib.error
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import arms
import compare_fe
import fe_report
import recording
import report
import reporting
import run
import tabarena
from arms import (
    AUTOGLUON_VERSION,
    ROSTERS,
    Fitted,
    autogluon_settings,
    bag_folds,
    candidate_stage,
    class_matrix,
    fold_splits,
    hyperparameters,
    parleml_settings,
    prep_lightgbm,
    prep_lightgbm_settings,
    require,
    spec_of,
    with_tabprep,
)
from recording import HARNESS_VERSION, append, failure, fit_name, key, recorded
from report import render
from reporting import compare, read, verdict
from run import run_one
from scoring import error, metric
from tabarena import Split, prepare

ENV = {"versions": {"autogluon.tabular": "1.6.3", "parleml-ml4": "0.9.0"}, "parleml_code": "abc",
       "machine": {"processor": "cpu", "ram_gb": 16, "image": None}}
#: The environment of a run of the comparison of parleml-fe with TabPrep (:func:`recording.fe_environment`).
FE_ENV = {"versions": {"autogluon.tabular": "1.6.3", "parleml-fe": "0.9.0"}, "parleml_fe_code": "fe1",
          "machine": ENV["machine"]}
#: A suite entry of the mini suites the runs below read.
ENTRY = {"name": "toy", "rows": 20, "revision": "r" * 40, "path": "toy/1",
         "sha256": {"table": "t" * 64, "task": "0" * 64, "splits": "0" * 64, "dtypes": "0" * 64}}


def _record(arm: str, fold: int, y: np.ndarray, pred: np.ndarray, **extra: object) -> dict:
    return {"harness": HARNESS_VERSION, "roster": "lightgbm", "dataset": "toy", "revision": ENTRY["revision"],
            "table_sha256": ENTRY["sha256"]["table"], "repeat": 0, "fold": fold, "arm": arm,
            "task": "regression", "metric": "rmse", "rows_train": 80, "rows_test": len(y), "seed": 0,
            "time_limit": 60, "cpus": 1, **ENV, "score": metric("rmse", y, pred), "fit_s": 10.0, "predict_s": 0.5,
            "columns": _columns(10), "test_y": y.tolist(), "test_pred": pred.tolist(), **extra}


def _columns(mean: float, low: int | None = None, high: int | None = None, family: str = "GBM") -> dict:
    """A record's ``columns``: one model of ``family`` whose fold models read ``mean`` columns (``low`` to ``high``)."""
    name = f"{arms.AUTOGLUON_NAMES[family]}_BAG_L1"
    return {name: {"family": family, "mean": mean, "min": round(mean) if low is None else low,
                   "max": round(mean) if high is None else high}}


def _fits(*records: dict) -> dict:
    """Records as a dataset's fits (:func:`reporting.by_dataset`): by ``((repeat, fold), arm)``."""
    return {((r.get("repeat", 0), r["fold"]), r["arm"]): r for r in records}


def _split(n: int = 20) -> Split:
    frame = pd.DataFrame({"x": np.arange(n, dtype=float), "y": np.linspace(0, 1, n)})
    return Split("toy", frame, "y", "regression", "rmse", np.arange(n // 2), np.arange(n // 2, n), ["x"], [], [])


def test_the_harness_version_pins_what_the_arms_fit() -> None:
    # A change to what an arm fits changes a result: bump HARNESS_VERSION with it, then update this pin.
    lightgbm = ROSTERS["lightgbm"]
    assert HARNESS_VERSION == 13
    assert hyperparameters("autogluon", lightgbm, 0) == {"GBM": [{}]}
    # parleml-fe is fitted once ahead of AutoGluon on the bag folds, and each bag fold model reads its own fold's
    # attributes (compare_fe.py's parleml-fe arms); the linear model reads its form as it is.
    fe_stage = pytest.importorskip("fe_stage")
    assert compare_fe.arm_models("parleml-fe", "lightgbm", _split(), seed=0, ahead="k") == {
        "GBM": [{arms.FEATURE_STAGE_KEY: fe_stage.stage("lightgbm", "k")}]}
    assert compare_fe.arm_models("parleml-fe", "linear", _split(), seed=0, ahead="k") == {
        fe_stage.FormedLinearModel: [{arms.FEATURE_STAGE_KEY: fe_stage.stage("linear", "k")}]}
    # Which families run by default changes no fit's record (each family is its own roster), so records of a run
    # without the neural net report with the neural net's; the reference is a roster of its own.
    assert compare_fe.DEFAULT_FAMILIES == ("lightgbm", "xgboost", "catboost", "random_forest", "extra_trees",
                                           "linear", "neural_net")
    assert compare_fe.arm_models("autogluon", "tabpfn", _split(), seed=0) == {"TABPFN-3": [{}]}
    assert hyperparameters("autogluon-prep", lightgbm, 0) == {"GBM": [prep_lightgbm(0)]}
    stage = candidate_stage(0, keep_raw_categories=False)
    assert with_tabprep(lightgbm, 0) == {"GBM": [{"ag_args": {"name_prefix": "Prep"}, arms.FEATURE_STAGE_KEY: stage}]}
    assert bag_folds(pd.Series(np.arange(10) % 2), "binary", 0).tolist() == [2, 0, 0, 2, 1, 1, 3, 4, 4, 3]
    assert autogluon_settings(seed=3, cpus=4, time_limit=60) == (
        {"learner_kwargs": {"random_state": 3, "label_count_threshold": 1}},
        {"num_bag_folds": 5, "num_bag_sets": 1, "num_stack_levels": 0, "dynamic_stacking": False, "calibrate": False,
         "time_limit": 60, "num_cpus": 4, "num_gpus": 0,
         "ag_args_ensemble": {"model_random_seed": 3, "fold_fitting_strategy": "sequential_local"}})


def test_the_parleml_arm_holds_the_same_settings_equal() -> None:
    # ParleML's arm (run.py) needs ParleML's engine; an environment of requirements-fe.txt has none.
    pytest.importorskip("parleml_ml4")
    held = {k: v for k, v in parleml_settings(ROSTERS["lightgbm"], _split(), seed=3, cpus=4, time_limit=60).items()
            if not k.startswith(("data.", "ml_task", "eval_metric"))}
    assert held == {"roster.models": ["GBM:gbdt"], "engine.num_bag_folds": 5,
                    "engine.num_bag_sets": 1, "engine.num_stack_levels": 0, "engine.dynamic_stacking": False,
                    "engine.refit_full": False, "engine.set_best_to_refit_full": False,
                    "engine.ensemble_advantage_margin": 0.0, "engine.time_limit": 60, "engine.verbosity": 0,
                    "calibration.apply_at_predict_time": False,
                    "target_transform.enable_target_transform_tuning": False, "execution.seed": 3,
                    "execution.n_jobs": 4, "execution.device": "cpu"}


def test_every_parleml_setting_exists_on_the_default_template() -> None:
    pytest.importorskip("parleml_ml4")
    from parleml_ml4.config import presets

    cfg = presets.default()
    for name, value in parleml_settings(ROSTERS["ensemble"], _split(), seed=0, cpus=1, time_limit=60).items():
        arms._put(cfg, name, value)
    assert cfg.engine.ensemble_advantage_margin == 0.0 and cfg.roster.models[-1] == "LR"


def test_the_autogluon_pin_matches_the_requirements() -> None:
    here = Path(__file__).parent
    pins = {name: [line for line in (here / name).read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
            for name in ("requirements.txt", "requirements-autogluon.txt")}
    for lines in pins.values():
        assert f"autogluon.tabular[catboost,xgboost,lightgbm]=={AUTOGLUON_VERSION}" in lines
    # The AutoGluon arms' own environment: the same pins, without ParleML.
    assert pins["requirements-autogluon.txt"] == [line for line in pins["requirements.txt"] if "parleml" not in line]


def test_the_prep_lightgbm_draws_its_generators_with_the_run_seed() -> None:
    def draws(model: dict) -> list[int]:
        return [int(v) for v in re.findall(r"'random_state': (\d+)", str(model[arms.FEATURE_STAGE_KEY]))]

    assert draws(prep_lightgbm(0)) == [84, 42, 168]
    assert draws(prep_lightgbm(5)) == [89, 47, 173]
    assert prep_lightgbm(5)["learning_rate"] == prep_lightgbm(0)["learning_rate"]


def test_a_lift_is_the_drop_in_error_relative_to_the_other_arm() -> None:
    rng = np.random.default_rng(0)
    y = rng.normal(size=400)
    theirs, ours = y + rng.normal(scale=1.0, size=400), y + rng.normal(scale=0.5, size=400)
    fits = _fits(_record("autogluon", 0, y, theirs), _record("parleml", 0, y, ours))
    lift = compare(fits, "autogluon", "rmse")
    expected = 100 * (metric("rmse", y, theirs) - metric("rmse", y, ours)) / metric("rmse", y, theirs)
    assert lift["lift"] == pytest.approx(expected) and lift["folds"] == 1
    assert lift["ci"][0] < lift["lift"] < lift["ci"][1] and verdict(lift) == "win"


def test_a_datasets_lift_over_several_splits_is_one_minus_the_geometric_mean_of_its_error_ratios() -> None:
    """Halving the error on one split and doubling it on the other cancel: a lift of zero."""
    y = np.zeros(40)
    fits = _fits(_record("autogluon", 0, y, np.full(40, 2.0)), _record("parleml", 0, y, np.full(40, 1.0)),
                 _record("autogluon", 1, y, np.full(40, 1.0)), _record("parleml", 1, y, np.full(40, 2.0)))
    lift = compare(fits, "autogluon", "rmse")
    assert lift["lift"] == pytest.approx(0.0, abs=1e-9) and lift["log_ratio"] == pytest.approx(0.0, abs=1e-12)
    assert verdict(lift) == "tie"
    # The headline over datasets does the same with the datasets' ratios, and its interval resamples the datasets.
    ratios = [np.log(0.5), np.log(2.0), np.log(0.8)]
    assert reporting.overall_lift(ratios) == pytest.approx(100 * (1 - 0.8 ** (1 / 3)))
    assert reporting.overall_lift([]) is None and reporting.as_lift(np.log(0.9)) == pytest.approx(10.0)


def _loop_ratios(name: str, y: np.ndarray, ours: np.ndarray, theirs: np.ndarray, takes: np.ndarray) -> np.ndarray:
    return np.array([reporting._log_ratio(name, y[t], ours[t], theirs[t]) for t in takes])


def test_the_resampled_log_ratios_on_arrays_are_the_ratios_of_one_resample_at_a_time(
        monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(1)
    n = 60
    binary = rng.integers(0, 2, n)
    multi = rng.integers(0, 3, n)
    proba = rng.dirichlet(np.ones(3), size=(2, n))
    cases = {
        # Rounded scores, so ties between and within the classes count.
        "auc": (binary, np.round(rng.random(n), 1), np.round(0.3 * binary + 0.7 * rng.random(n), 1)),
        "logloss": (multi, proba[0], proba[1]),
        "rmse": (rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)),
    }
    takes = rng.integers(0, n, (40, n))
    takes[0] = np.flatnonzero(binary == 1)[0]          # a resample of one row: one class, no AUC
    for name, (y, ours, theirs) in cases.items():
        fast = reporting.resampled_log_ratios(name, y, ours, theirs, takes)
        np.testing.assert_allclose(fast, _loop_ratios(name, y, ours, theirs, takes), rtol=1e-9, atol=1e-9,
                                   equal_nan=True)
    assert np.isnan(reporting.resampled_log_ratios("auc", *cases["auc"], takes)[0])
    y = cases["rmse"][0]
    assert np.isnan(reporting.resampled_log_ratios("rmse", y, y + 1, y, takes)).all()   # a perfect reference
    assert np.isnan(reporting.resampled_log_ratios("rmse", y, y, y + 1, takes)).all()   # a perfect arm: no ratio
    monkeypatch.setattr(reporting, "RESAMPLED_METRICS", {})                  # a metric without an array form
    assert np.array_equal(reporting.resampled_log_ratios("rmse", *cases["rmse"], takes),
                          _loop_ratios("rmse", *cases["rmse"], takes))
    # A binary log-loss reads the positive class's probability.
    p = rng.random((2, n))
    np.testing.assert_allclose(reporting.resampled_log_ratios("logloss", binary, p[0], p[1], takes),
                               _loop_ratios("logloss", binary, p[0], p[1], takes), rtol=1e-9)


def test_an_interval_is_the_one_resampling_one_draw_at_a_time_gives() -> None:
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 150)
    fits = _fits(*(_record(arm, f, y, np.clip(0.3 * y + rng.random(150) * (0.9 if arm == "parleml" else 1.0), 0, 1),
                           task="binary", metric="auc") for f in (0, 1) for arm in ("autogluon", "parleml")))
    lift = compare(fits, "autogluon", "auc")
    draws, loop = np.zeros((reporting.RESAMPLES, 2)), np.random.default_rng(0)
    for j in (0, 1):
        ours, theirs = (np.asarray(fits[((0, j), arm)]["test_pred"]) for arm in ("parleml", "autogluon"))
        for i in range(reporting.RESAMPLES):
            take = loop.integers(0, len(y), len(y))
            draws[i, j] = reporting._log_ratio("auc", y[take], ours[take], theirs[take])
    lifts = 100 * (1 - np.exp(np.nanmean(draws, axis=1)))
    assert lift["ci"] == pytest.approx(tuple(np.nanpercentile(lifts, [2.5, 97.5])), abs=1e-9)


def test_an_auc_lift_is_measured_on_one_minus_auc() -> None:
    assert error("auc", 0.9) == pytest.approx(0.1) and error("logloss", 0.3) == 0.3
    with pytest.raises(ValueError):
        error("accuracy", 0.9)


def test_a_failed_fit_is_a_loss_for_its_arm_and_a_fold_both_failed_is_left_out() -> None:
    y = np.linspace(0, 1, 10)
    failed = {"error": "MemoryError"}
    fits = {((0, 0), "autogluon"): _record("autogluon", 0, y, y), ((0, 0), "parleml"): failed}
    assert verdict(compare(fits, "autogluon", "rmse")) == "loss"
    assert compare({((0, 0), "autogluon"): failed, ((0, 0), "parleml"): failed}, "autogluon",
                   "rmse")["failed"] == "both"
    # Both failed on fold 1 only: the fold is left out, the lift stands on fold 0.
    two = {**_fits(*(_record(a, 0, y, y + 0.1) for a in ("autogluon", "parleml"))),
           ((0, 1), "autogluon"): failed, ((0, 1), "parleml"): failed}
    assert compare(two, "autogluon", "rmse")["both_failed"] == [(0, 1)]
    assert compare(two, "autogluon", "rmse")["folds"] == 1
    # Each arm failed on a fold the other ran: neither lost the dataset alone.
    each = {((0, 0), "autogluon"): failed, ((0, 0), "parleml"): _record("parleml", 0, y, y),
            ((0, 1), "autogluon"): _record("autogluon", 1, y, y), ((0, 1), "parleml"): failed}
    assert compare(each, "autogluon", "rmse") == {"failed": "each", "both_failed": []}


def test_records_of_two_repeats_are_two_splits_and_never_score_one_arm_against_the_others_labels(
        tmp_path: Path) -> None:
    """Repeat 0 is a tie; ParleML alone has run repeat 1, on other test rows. The lift reads repeat 0 alone, where
    both arms ran, never AutoGluon's repeat-0 predictions against ParleML's repeat-1 labels."""
    rng = np.random.default_rng(0)
    y0, y1 = rng.normal(size=50), rng.normal(size=50)
    lines = [_record("autogluon", 0, y0, y0 + 0.5), _record("parleml", 0, y0, y0 + 0.5),
             _record("parleml", 0, y1, y1 + 0.1, repeat=1)]
    path = tmp_path / "r.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in lines) + "\n", encoding="utf-8")
    records = read([path])
    assert len(records) == 3
    lift = compare(reporting.by_dataset(records)["toy"], "autogluon", "rmse")
    assert lift["lift"] == pytest.approx(0.0) and lift["folds"] == 1 and verdict(lift) == "tie"
    assert "| toy | regression | 130 | rmse | 0.5000 | 0.5000 | +0.00% [+0.00, +0.00] (1/2 splits) |" in render(records)
    # Two arms scored on different rows of one split: refused, whatever mixed their records up.
    mixed = _fits(_record("autogluon", 0, y0, y0 + 0.5), _record("parleml", 0, y1, y1 + 0.1))
    with pytest.raises(SystemExit, match="toy fold 0: parleml and autogluon were scored on different held-out rows"):
        compare(mixed, "autogluon", "rmse")
    # So are two arms on two versions of the dataset's table, and two fits of one arm on one split.
    with pytest.raises(SystemExit, match="different held-out rows or tables"):
        compare(_fits(_record("autogluon", 0, y0, y0), _record("parleml", 0, y0, y0, table_sha256="u" * 64)),
                "autogluon", "rmse")
    with pytest.raises(SystemExit, match="toy repeat 1 fold 0: two fits of parleml"):
        reporting.by_dataset([*records, {**records[2], "table_sha256": "u" * 64}])


def test_each_repeat_has_its_own_default_results_file() -> None:
    folder = Path("results")
    assert recording.results_file(folder, "tabarena24", "lightgbm", 0) == folder / "tabarena24-lightgbm.jsonl"
    assert recording.results_file(folder, "tabarena24", "fe", 1) == folder / "tabarena24-fe-r1.jsonl"
    assert recording.split_label((0, 2)) == "fold 2" and recording.split_label((1, 2)) == "repeat 1 fold 2"


def test_the_report_counts_a_retried_fit_once_and_renders_a_table(tmp_path: Path) -> None:
    y = np.linspace(0, 1, 50)
    lines = [_record("autogluon", 0, y, y + 0.3, fit_s=10.0, columns=_columns(4)),
             {**_record("parleml", 0, y, y), "error": "MemoryError"},
             _record("parleml", 0, y, y + 0.1, fit_s=40.0, predict_s=0.25, shipped_specs=["GBM:interactions"],
                     columns=_columns(12.2, 12, 13))]
    path = tmp_path / "r.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in lines), encoding="utf-8")
    records = read([path])
    assert len(records) == 2
    text = render(records)
    assert "| toy | regression |" in text and "1 win, 0 ties, 0 losses" in text and "| GBM:interactions |" in text
    assert "Fitted again after a failure: toy fold 0 ParleML." in text and "ParleML code abc" in text
    assert "ParleML's fit took a median 4.0x AutoGluon's time, its prediction a median 0.5x (1 splits both" in text
    # Each arm's fit and prediction times, in the table and as medians under it.
    assert ("| AutoGluon fit (s) | ParleML fit (s) | AutoGluon predict (s) | ParleML predict (s) | AutoGluon columns | "
            "ParleML columns | ParleML shipped |") in text
    # The columns: the mean over the fold models, their least and most when they differ.
    assert "| 10 | 40 | 0.50 | 0.25 | 4 | 12 (12–13) | GBM:interactions |" in text
    assert ("Median fit time: AutoGluon 10 s, ParleML 40 s. Median prediction time on the held-out rows: AutoGluon "
            "0.50 s, ParleML 0.25 s. Median columns a model reads: AutoGluon 4, ParleML 12.") in text
    assert ("ParleML's models read a median 3.0x more columns than AutoGluon's (1 model on the splits both fitted)."
            in text)


def test_the_report_counts_the_columns_each_familys_model_reads_and_parlemls_ratio_against_each_arm() -> None:
    y = np.linspace(0, 1, 50)
    counts = {"autogluon": _columns(4), "autogluon-prep": _columns(200.2, 199, 201), "parleml": _columns(12)}
    records = [{**_record(a, f, y, y + 0.1), "columns": counts[a], "failed_attempts": 0}
               for a in counts for f in (0, 1)]
    text = render(records)
    assert "| 4 | 200 (199–201) | 12 |" in text
    assert "ParleML's models read a median 16.7x fewer columns than AutoGluon with TabPrep's (2 models on the" in text
    assert "ParleML's models read a median 3.0x more columns than AutoGluon's (2 models" in text
    # On a roster of several families each family is named, and the ratio pairs each family's models.
    both = {**_columns(12), **_columns(30, family="CAT")}
    tabprep = {**_columns(240), **_columns(90, family="CAT")}
    text = render([{**r, "columns": both if r["arm"] == "parleml" else tabprep if r["arm"] == "autogluon-prep" else
                    r["columns"]} for r in records])
    assert "| GBM 240, CAT 90 | GBM 12, CAT 30 |" in text
    # 240 / 12 = 20 and 90 / 30 = 3 on each split: a median of 11.5 over the 4 models.
    assert "ParleML's models read a median 11.5x fewer columns than AutoGluon with TabPrep's (4 models" in text
    # A failed fit reads no columns.
    failed = [{**r, "error": "MemoryError"} if r["arm"] == "parleml" else r for r in records]
    assert "Median columns a model reads: AutoGluon 4, AutoGluon with TabPrep 200, ParleML –." in render(failed)


def _ensemble_record(arm: str, y: np.ndarray, shipped: np.ndarray, models: dict[str, tuple[str, np.ndarray, dict]],
                     **extra: object) -> dict:
    """A record of the ``ensemble`` roster: its shipped predictions, and each family's model (``models``: family ->
    its name, held-out predictions and columns), beside a LightGBM its fit does not name for the family."""
    return {**_record(arm, 0, y, shipped, roster="ensemble", failed_attempts=0),
            "family_models": {f: name for f, (name, _, _) in models.items()},
            "models": {name: metric("rmse", y, pred) for name, pred, _ in models.values()}
            | {"LightGBM_GBDT_BAG_L1": 9.0, "WeightedEnsemble_L2": metric("rmse", y, shipped)},
            "model_test_pred": {name: pred.tolist() for name, pred, _ in models.values()},
            "columns": {name: {"family": f, **width} for f, (name, _, width) in models.items()}
            | {"LightGBM_GBDT_BAG_L1": {"family": "GBM", "mean": 99.0, "min": 99, "max": 99}}, **extra}


def test_each_familys_table_compares_the_arms_models_of_that_family_from_the_same_fits() -> None:
    """On the ensemble roster, one table per family: each arm's model of the family (the one its fit names), scored,
    resampled and judged as the shipped models are, with the columns it reads and no times; none on one family."""
    rng = np.random.default_rng(0)
    y = rng.random(80)
    noise = rng.normal(size=80)
    good, bad = y + 0.05 * noise, y + 0.3 * noise
    prefix = {"autogluon": "", "autogluon-prep": "Prep", "parleml": ""}
    gbm = {"autogluon": bad, "autogluon-prep": good, "parleml": good}          # ParleML: a win, then a tie
    cat = {"autogluon": good, "autogluon-prep": good, "parleml": bad}          # ParleML: two losses
    gbm_columns = {"autogluon": {"mean": 4.0, "min": 4, "max": 4}, "parleml": {"mean": 12.0, "min": 12, "max": 12},
                   "autogluon-prep": {"mean": 200.2, "min": 199, "max": 201}}
    records = [_ensemble_record(a, y, y + 0.1 * noise, {
        f: (f"{prefix[a]}{arms.AUTOGLUON_NAMES[f]}_BAG_L1", preds[a], width)
        for f, preds, width in (("GBM", gbm, gbm_columns[a]), ("CAT", cat, {"mean": 6.0, "min": 6, "max": 6}))})
        for a in arms.ARMS]
    text = render(records)
    gbm_table = text.split("### ensemble: LightGBM")[1].split("### ensemble: CatBoost")[0]
    cat_table = text.split("### ensemble: CatBoost")[1].split("### ensemble: XGBoost")[0]
    assert ("| Dataset | Task | Rows | Metric | AutoGluon | AutoGluon with TabPrep | ParleML | Lift vs AutoGluon | "
            "Lift vs AutoGluon with TabPrep | AutoGluon columns | AutoGluon with TabPrep columns | ParleML columns |"
            in gbm_table) and "fit (s)" not in gbm_table and "predict (s)" not in gbm_table
    # Each arm's score of its model of the family, the one its record names (never the LightGBM_GBDT beside it).
    scores = [f"{metric('rmse', y, gbm[a]):.4f}" for a in arms.ARMS]
    lift = compare(_fits(*(report.family_fit(r, "GBM") for r in records)), "autogluon", "rmse")
    lo, hi = lift["ci"]
    assert f"| toy | regression | 160 | rmse | {' | '.join(scores)} | {lift['lift']:+.2f}% [{lo:+.2f}, {hi:+.2f}] | " \
        "+0.00% [+0.00, +0.00] | 4 | 200 (199–201) | 12 |" in gbm_table
    # The same paired interval and rule as the shipped table: a win against AutoGluon, a tie against TabPrep's.
    assert lift["lift"] > 0 and verdict(lift) == "win"
    assert "**ParleML vs AutoGluon, LightGBM:** 1 dataset: 1 win, 0 ties, 0 losses; lift over all datasets " \
        f"{lift['lift']:+.2f}%." in gbm_table
    assert "**ParleML vs AutoGluon with TabPrep, LightGBM:** 1 dataset: 0 wins, 1 tie, 0 losses" in gbm_table
    assert "ParleML's models read a median 16.7x fewer columns than AutoGluon with TabPrep's (1 model" in gbm_table
    assert "1 dataset: 0 wins, 0 ties, 1 loss" in cat_table and "| 6 | 6 | 6 |" in cat_table
    assert "They show no times: ParleML plans the feature engineering of every family" in text
    # A family no arm trained: every arm failed, the dataset left out.
    xgb_table = text.split("### ensemble: XGBoost")[1].split("### ensemble: Random forest")[0]
    assert "| failed | failed | failed | – | – |" in xgb_table and "no datasets measured yet." in xgb_table
    # A model that failed to train in one arm: a loss for that arm on the family's table, as a failed fit is.
    weakened = [{**r, "family_models": {"CAT": r["family_models"]["CAT"]}} if r["arm"] == "parleml" else r
                for r in records]
    gbm_table = render(weakened).split("### ensemble: LightGBM")[1].split("### ensemble: CatBoost")[0]
    assert "| ParleML failed | ParleML failed |" in gbm_table and "0 wins, 0 ties, 1 loss" in gbm_table
    # The shipped table is the roster's: the weighted ensembles, with their times.
    assert text.index("## ensemble") < text.index("| AutoGluon fit (s) |") < text.index("### ensemble: LightGBM")
    # A roster of one family has no family table: its table is that family's.
    one = [{**r, "roster": "lightgbm"} for r in records]
    assert "###" not in render(one) and "no times" not in render(one)


class _Child:
    def __init__(self, columns: int) -> None:
        self._features_internal = [f"c{i}" for i in range(columns)]


class _Bag:
    """What AutoGluon's bagged model is to :func:`arms.fold_model_columns`: its fold models' names, each loaded."""

    def __init__(self, *columns: int) -> None:
        self.models = [f"S1F{k}" for k in range(len(columns))]
        self._children = dict(zip(self.models, columns, strict=True))

    def load_child(self, name: str) -> _Child:
        return _Child(self._children[name])


def test_a_models_columns_are_its_fold_models_columns_after_its_own_feature_generators() -> None:
    models = {"PrepLightGBM_BAG_L1": _Bag(199, 200, 201, 201, 200), "CatBoost_BAG_L1": _Bag(7, 7),
              "LightGBM": _Child(4), "WeightedEnsemble_L2": _Bag(1)}
    predictor = types.SimpleNamespace(
        _trainer=types.SimpleNamespace(load_model=models.__getitem__), model_names=lambda: list(models))
    assert arms.fold_model_columns(predictor, "PrepLightGBM_BAG_L1") == [199, 200, 201, 201, 200]
    assert arms.fold_model_columns(predictor, "LightGBM") == [4]                     # a model that is not bagged
    # Each model but the ensemble, with its family: the mean over its fold models, the least and the most.
    assert arms.model_columns(predictor) == {
        "PrepLightGBM_BAG_L1": {"family": "GBM", "mean": 200.2, "min": 199, "max": 201},
        "CatBoost_BAG_L1": {"family": "CAT", "mean": 7.0, "min": 7, "max": 7},
        "LightGBM": {"family": None, "mean": 4.0, "min": 4, "max": 4}}
    assert [arms.family_of_model(n) for n in ("LightGBM_BAG_L1", "PrepXGBoost_BAG_L1", "WeightedEnsemble_L2")] == [
        "GBM", "XGB", None]


def test_the_reports_mean_lift_says_over_how_many_datasets_when_a_failure_leaves_one_without() -> None:
    y = np.linspace(0, 1, 50)
    records = [{**_record(a, 0, y, y + (0.2 if a == "autogluon" else 0.1)), "failed_attempts": 0}
               for a in ("autogluon", "parleml")]
    records += [{**_record("autogluon", 0, y, y + 0.2), "dataset": "big", "rows_train": 90, "failed_attempts": 0},
                {**_record("parleml", 0, y, y), "dataset": "big", "rows_train": 90, "error": "MemoryError: x",
                 "failed_attempts": 0}]
    text = render(records)
    assert "2 datasets: 1 win, 0 ties, 1 loss; lift over all datasets +50.00% over 1 of 2 datasets." in text
    assert "over 1 of" not in render(records[:2])


def test_a_dataset_without_an_error_ratio_stays_a_tie_and_the_report_says_how_many_ties_are_such() -> None:
    """A perfect arm on every split has no error ratio and no interval: counted as a tie, as before, and said."""
    y = np.linspace(0, 1, 50)
    records = [{**_record(a, 0, y, y + (0.2 if a == "autogluon" else 0.1)), "failed_attempts": 0}
               for a in ("autogluon", "parleml")]
    records += [{**_record("autogluon", 0, y, y + 0.2), "dataset": "big", "rows_train": 90, "failed_attempts": 0},
                {**_record("parleml", 0, y, y), "dataset": "big", "rows_train": 90, "failed_attempts": 0}]
    lifts = {name: compare(fits, "autogluon", "rmse") for name, fits in reporting.by_dataset(records).items()}
    assert {name: verdict(x) for name, x in lifts.items()} == {"toy": "win", "big": "tie"}
    assert reporting.unrated(list(lifts.values())) == 1
    text = render(records)
    assert ("2 datasets: 1 win, 1 tie, 0 losses (of the ties, 1 without an error ratio: an arm's error is zero "
            "there); lift over all datasets +50.00% over 1 of 2 datasets.") in text
    assert "without an error ratio" not in render(records[:2])


def test_the_report_names_a_blend_by_its_members_and_lists_weakened_and_short_fits(tmp_path: Path) -> None:
    y = np.linspace(0, 1, 50)
    blend = {"shipped": "WeightedEnsemble_L2", "shipped_specs": ["GBM:gbdt", "GBM:candidates"],
             "model_failures": [{"model": "LightGBM_INTERACTIONS_BAG_L1", "error": "MemoryError",
                                 "spec": "GBM:interactions"}]}
    records = [{**_record("autogluon", 0, y, y + 0.3), "min_avail_mb": 900, "failed_attempts": 0},
               {**_record("parleml", 0, y, y + 0.1), **blend, "failed_attempts": 0}]
    text = render(records)
    assert "| GBM:gbdt + GBM:candidates |" in text
    assert ("A model failed to train, the arm shipped without it: toy fold 0 ParleML (GBM:interactions: MemoryError)."
            in text)
    assert "Ran under 1,500 MB of free memory, where AutoGluon trains less: toy fold 0 AutoGluon (900 MB)." in text
    # Two variants of one family shipped together: a blend against one model, listed.
    assert ("ParleML shipped more than one model of a family, a blend against the other arms' single model of it, so "
            "not a comparison model against model: toy fold 0 ParleML (GBM:gbdt + GBM:candidates).") in text
    # A blend across families is what every arm may ship on the ensemble roster.
    across = {**records[1], "shipped_specs": ["GBM:candidates", "CAT:symmetric"]}
    text = render([records[0], across])
    assert "| GBM:candidates + CAT:symmetric |" in text and "blend against" not in text
    assert report.families_shipped_twice(["GBM:candidates", "CAT:symmetric", "CAT:candidates"]) == ["CAT"]


def test_the_report_shows_the_folds_a_lift_covers_when_a_dataset_is_part_run() -> None:
    y = np.linspace(0, 1, 50)
    full = [_record(a, f, y, y + 0.1 * (a == "autogluon") + 0.01) for a in ("autogluon", "parleml") for f in (0, 1)]
    part = [{**r, "dataset": "half", "fold": 0} for r in full[:1] + full[2:3]]
    text = render([{**r, "failed_attempts": 0} for r in full + part])
    assert "(1/2 splits)" in text and text.count("splits)") == 1


def test_the_reports_headline_is_the_geometric_mean_of_the_error_ratios_with_its_interval_over_datasets() -> None:
    y = np.linspace(0, 1, 50)
    records = [{**_record(a, 0, y, y + (0.2 if a == "autogluon" else e)), "dataset": d, "failed_attempts": 0}
               for d, e in (("a", 0.1), ("b", 0.4), ("c", 0.05)) for a in ("autogluon", "parleml")]
    # Ratios 0.5, 2 and 0.25: the halving and the doubling cancel, the geometric mean is 0.25 ** (1/3).
    ratios = [np.log(0.5), np.log(2.0), np.log(0.25)]
    lo, hi = reporting.overall_interval(ratios) or (0.0, 0.0)
    lift = 100 * (1 - 0.25 ** (1 / 3))
    assert f"3 datasets: 2 wins, 0 ties, 1 loss; lift over all datasets {lift:+.2f}% [{lo:+.2f}, {hi:+.2f}]." in (
        render(records))


def test_the_report_refuses_arms_trained_with_other_libraries() -> None:
    y = np.linspace(0, 1, 50)
    records = [{**_record("autogluon", 0, y, y + 0.2), "failed_attempts": 0},
               {**_record("parleml", 0, y, y + 0.1), "failed_attempts": 0,
                "versions": {**ENV["versions"], "lightgbm": "4.7.1"}}]
    with pytest.raises(SystemExit, match="the records differ in lightgbm, which the models of every arm train with"):
        render(records)
    # ParleML's own versions are no part of it: the AutoGluon arms may run where no ParleML is installed.
    alone = {**records[0], "versions": {**ENV["versions"], "parleml-ml4": None}, "parleml_code": None}
    assert "| toy |" in render([alone, {**records[1], "versions": ENV["versions"]}])


def test_the_report_refuses_another_harness_version_and_mixed_runs(tmp_path: Path) -> None:
    y = np.zeros(5)
    old = tmp_path / "old.jsonl"
    old.write_text(json.dumps({**_record("autogluon", 0, y, y), "harness": HARNESS_VERSION - 1}), encoding="utf-8")
    with pytest.raises(SystemExit, match="no records of harness version"):
        read([old])
    mixed = tmp_path / "mixed.jsonl"
    mixed.write_text("\n".join(json.dumps(r) for r in [_record("autogluon", 0, y, y),
                                                        {**_record("autogluon", 0, y, y), "seed": 1}]),
                     encoding="utf-8")
    with pytest.raises(SystemExit, match="differ in seed"):
        render(read([mixed]))
    with pytest.raises(SystemExit, match="differ in seed"):
        report.runs(read([mixed]), ["autogluon"], report.TITLES)


def test_the_fe_report_takes_a_fit_made_on_another_machine_only_when_asked() -> None:
    """A fit made again on another machine completes a run when the report is told so: the same libraries, settings
    and seed give the same scores anywhere. Unasked it is refused, and a difference in anything else stays refused."""
    y = np.zeros(5)
    here = [{**_record(arm, fold, y, y), "roster": "lightgbm", "parleml_fe_code": "fe1"}
            for arm in ("autogluon", "parleml-fe") for fold in (0, 1)]
    elsewhere = {**here[1], "machine": {**ENV["machine"], "processor": "another cpu", "ram_gb": 64}}
    records = [here[0], elsewhere, *here[2:]]
    with pytest.raises(SystemExit, match="differ in machine"):
        fe_report.comparison_records(records)
    assert len(fe_report.comparison_records(records, several_machines=True)) == 4
    made = report.runs(records, ["autogluon", "parleml-fe"], fe_report.TITLES, several_machines=True)
    assert "machine cpu, 16 GB (1 of 2 fits); another cpu, 64 GB (1 of 2 fits)" in made
    assert made.count("another cpu") == 1                       # the other arm's line names its one machine plainly
    with pytest.raises(SystemExit, match="differ in machine"):
        report.runs(records, ["autogluon"], fe_report.TITLES)
    with pytest.raises(SystemExit, match="differ in seed"):
        fe_report.comparison_records([here[0], {**elsewhere, "seed": 1}], several_machines=True)


def test_a_torn_last_line_is_skipped_by_resume_and_report_and_the_next_record_starts_a_line(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    y = np.linspace(0, 1, 5)
    path = tmp_path / "r.jsonl"
    whole = [json.dumps(_record(a, 0, y, y)) for a in ("autogluon", "parleml")]
    path.write_text("\n".join(whole) + "\n" + whole[0][:40], encoding="utf-8")
    assert len(recorded(path)) == 2 and len(read([path])) == 2
    assert "line 3 is not a whole record" in capsys.readouterr().err
    # Said once per process, however often the file is read.
    assert len(recorded(path)) == 2 and len(read([path])) == 2 and "not a whole record" not in capsys.readouterr().err
    append(path, _record("autogluon-prep", 0, y, y))
    assert [json.loads(line)["arm"] for line in path.read_text(encoding="utf-8").splitlines()[3:]] == [
        "autogluon-prep"]


def test_a_relaunch_skips_recorded_fits_and_a_failure_stays_unless_retried(tmp_path: Path) -> None:
    y = np.zeros(5)
    path = tmp_path / "r.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in [
        _record("autogluon", 0, y, y), {**_record("parleml", 0, y, y), "error": "ValueError"}]), encoding="utf-8")
    ag, ours = (key(_record(arm, 0, y, y)) for arm in ("autogluon", "parleml"))
    assert recorded(path) == {ag, ours}
    assert recorded(path, retry_failed=True) == {ag}
    # New ParleML code refits ParleML, not AutoGluon.
    assert key(_record("autogluon", 0, y, y, parleml_code="def")) == ag
    assert key(_record("parleml", 0, y, y, parleml_code="def")) != ours
    # Another CPU count is another fit, so a relaunch never mixes them in one file.
    assert key(_record("autogluon", 0, y, y, cpus=8)) != ag
    # Another repeat of TabArena's splits is another split, and so is another revision of the dataset's table.
    assert key(_record("autogluon", 0, y, y, repeat=1)) != ag
    assert key(_record("autogluon", 0, y, y, table_sha256="u" * 64)) != ag
    assert key(_record("autogluon", 0, y, y, revision="s" * 40)) != ag


def _args(**extra: object) -> argparse.Namespace:
    return argparse.Namespace(**{"repeat": 0, "seed": 0, "cpus": 1, "time_limit": 60, "keep_models": None, **extra})


def _header(arm: str) -> dict:
    return run.header(ENTRY, 0, "lightgbm", arm, _args(), ENV)


def test_a_score_the_results_cannot_hold_is_recorded_as_an_error_with_a_local_trace(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fitted(*args: object, **kwargs: object) -> Fitted:
        return Fitted(predict=lambda X: np.zeros(len(X)), model=None, per_model=lambda X: {"m": np.zeros(len(X))},
                      details={"family_models": {}})

    monkeypatch.setattr(run, "fit", fitted)
    monkeypatch.setattr(run, "metric", lambda *a: float("nan"))       # each model's score: NaN
    record = run_one("autogluon", "lightgbm", _args(), _split(), _header("autogluon"), tmp_path)
    assert record["error"] == "ValueError" and "trace" not in record
    assert record["failed_at"].startswith("recording.py:") and "score" not in record and "fit_s" in record
    assert "min_avail_mb" in record and record["peak_rss_mb"] > 0
    assert record["revision"] == ENTRY["revision"] and record["rows_train"] == 10
    log = tmp_path / f"{fit_name('toy', 0, 0, 'lightgbm', 'autogluon')}.log"
    assert "Traceback" in log.read_text(encoding="utf-8") and "Out of range float values" in log.read_text()
    json.dumps(record, allow_nan=False)


def test_every_arms_record_scores_each_model_and_keeps_each_familys_held_out_predictions(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every arm's record carries each trained model's held-out score (``models``) and the held-out predictions of
    the model that stands for each family (``model_test_pred``, in ``test_pred``'s form: the positive class's
    probability on a binary target), never the ensemble's twice; no gate verdict of ParleML's reaches it."""
    split = Split("toy", pd.DataFrame({"x": np.arange(8.0), "y": [0, 1] * 4}), "y", "binary", "auc", np.arange(4),
                  np.arange(4, 8), ["x"], [], [])
    rows = np.array([[0.8, 0.2], [0.3, 0.7], [0.6, 0.4], [0.1, 0.9]])

    def fitted(arm: str, *args: object, path: str, **kwargs: object) -> Fitted:
        Path(path).mkdir(parents=True)
        names = {"GBM": "PrepLightGBM_BAG_L1" if arm == "autogluon-prep" else "LightGBM_BAG_L1"}
        return Fitted(predict=lambda X: rows, model=object(),
                      per_model=lambda X: {names["GBM"]: rows, "LightGBM_GBDT_BAG_L1": rows[::-1],
                                           "WeightedEnsemble_L2": rows},
                      details={"shipped": "WeightedEnsemble_L2", "family_models": names, "model_failures": []})

    monkeypatch.setattr(run, "fit", fitted)
    kept = tmp_path / "kept"
    for arm in arms.ARMS:
        record = run_one(arm, "lightgbm", _args(keep_models=str(kept)), split, _header(arm), tmp_path / "work")
        name = record["family_models"]["GBM"]
        assert set(record["models"]) == {name, "LightGBM_GBDT_BAG_L1", "WeightedEnsemble_L2"}
        assert record["models"][name] == record["score"] == metric("auc", split.test["y"].to_numpy(), rows[:, 1])
        assert record["model_test_pred"] == {name: [0.2, 0.7, 0.4, 0.9]} == {name: record["test_pred"]}
        assert not {"stage_gate", "ensemble_gate"} & set(record)
    assert [p.name for p in (kept / fit_name("toy", 0, 0, "lightgbm", "parleml")).iterdir()] == []


class _ByModelPipeline:
    """What ParleML's fitted pipeline is to the ParleML arm (:func:`arms.fit`): its predictor, the roster it
    resolved, and each model's own predictions (``predict_by_model``, ml4's public API)."""

    def __init__(self, task: str, names: list[str], requested: tuple[str, ...]) -> None:
        self.task, self.requested_models = task, requested
        self.predictor = types.SimpleNamespace(
            model_best="WeightedEnsemble_L2", model_names=lambda: [*names, "WeightedEnsemble_L2"],
            model_failures=lambda: pd.DataFrame({"model": [], "exc_type": []}),
            model_info=lambda name: {"stacker_info": {"base_model_names": list(names)}})
        self.names = [*names, "WeightedEnsemble_L2"]

    def predict_by_model(self, X: pd.DataFrame) -> dict:
        if self.task == "regression":            # points in the target's units, a Series each
            return {name: pd.Series(np.full(len(X), float(k)), index=X.index) for k, name in enumerate(self.names)}
        # Uncalibrated class-probability frames, whose columns need not be in code order.
        return {name: pd.DataFrame({1: np.full(len(X), 0.1 * (k + 1)), 0: np.full(len(X), 1 - 0.1 * (k + 1))},
                                   index=X.index) for k, name in enumerate(self.names)}


def _fit_parleml_on(monkeypatch: pytest.MonkeyPatch, pipeline: _ByModelPipeline, roster: str, split: Split,
                    tmp_path: Path) -> Fitted:
    parleml_ml4 = pytest.importorskip("parleml_ml4")            # ParleML's arm needs its engine

    class AutoSupervised:
        def __init__(self, cfg: object) -> None:
            pass

        def fit(self, train: pd.DataFrame, path: str) -> _ByModelPipeline:
            return pipeline

    monkeypatch.setattr(parleml_ml4, "AutoSupervised", AutoSupervised)
    return arms.fit("parleml", ROSTERS[roster], split, path=str(tmp_path), seed=0, cpus=1, time_limit=60)


def test_the_parleml_arm_hands_back_each_models_predictions_in_the_harness_form(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Through ml4's public ``predict_by_model``, converted as the AutoGluon arms' models are (:func:`arms.by_model`):
    values on a regression target, class probabilities in class-code order otherwise."""
    names = ["LightGBM_BAG_L1", "CatBoost_BAG_L1"]
    requested = ("GBM:interactions", "CAT:interactions")
    fitted = _fit_parleml_on(monkeypatch, _ByModelPipeline("regression", names, requested), "ensemble", _split(),
                             tmp_path)
    X = _split().test.drop(columns="y")
    out = fitted.per_model(X)
    assert {k: v.tolist() for k, v in out.items()} == {"LightGBM_BAG_L1": [0.0] * 10, "CatBoost_BAG_L1": [1.0] * 10,
                                                       "WeightedEnsemble_L2": [2.0] * 10}
    assert fitted.details["family_models"] == {"GBM": "LightGBM_BAG_L1", "CAT": "CatBoost_BAG_L1"}
    assert fitted.details["shipped_specs"] == ["GBM:interactions", "CAT:interactions"]
    split = Split("toy", pd.DataFrame({"x": np.arange(6.0), "y": [0, 1, 2] * 2}), "y", "multiclass", "logloss",
                  np.arange(3), np.arange(3, 6), ["x"], [], [])
    fitted = _fit_parleml_on(monkeypatch, _ByModelPipeline("multiclass", names, requested), "ensemble", split,
                             tmp_path)
    proba = fitted.per_model(split.test.drop(columns="y"))
    assert proba["LightGBM_BAG_L1"][0].tolist() == pytest.approx([0.9, 0.1, 1e-15], abs=1e-14)   # by class code
    assert proba["CatBoost_BAG_L1"].shape == (3, 3)


def test_each_family_stands_as_its_one_model_or_as_the_rosters_own_spec() -> None:
    """The AutoGluon arms train one model per family (TabPrep's with the ``Prep`` prefix); a ParleML fit of several
    models of one family stands as the one of the roster's spec, and a family no rule settles has none."""
    assert arms.family_models(["PrepLightGBM_BAG_L1", "PrepCatBoost_BAG_L1", "WeightedEnsemble_L2"]) == {
        "GBM": "PrepLightGBM_BAG_L1", "CAT": "PrepCatBoost_BAG_L1"}
    several = ["LightGBM_GBDT_BAG_L1", "LightGBM_CANDIDATES_BAG_L1", "CatBoost_BAG_L1"]
    assert arms.family_models(several) == {"CAT": "CatBoost_BAG_L1"}
    assert arms.family_models(several, lambda m: "GBDT" in m) == {"GBM": "LightGBM_GBDT_BAG_L1",
                                                                   "CAT": "CatBoost_BAG_L1"}
    assert arms.family_models(several, lambda m: m.startswith("LightGBM")) == {"CAT": "CatBoost_BAG_L1"}


def test_a_parleml_fit_of_two_models_of_a_family_stands_as_the_one_of_the_rosters_spec(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _ByModelPipeline("regression", ["LightGBM_CANDIDATES_BAG_L1", "LightGBM_GBDT_BAG_L1"],
                                ("GBM:candidates", "GBM:gbdt"))
    fitted = _fit_parleml_on(monkeypatch, pipeline, "lightgbm", _split(), tmp_path)    # the roster's spec: GBM:gbdt
    assert fitted.details["family_models"] == {"GBM": "LightGBM_GBDT_BAG_L1"}


def test_every_arms_prediction_time_is_one_call_on_the_same_held_out_rows(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``predict_s`` times the fitted arm's own predict on the held-out rows, the whole path (its feature engineering
    runs inside it), once, the same rows for every arm; each model's own scoring after it is not timed."""
    seen: dict[str, list[list[float]]] = {}

    def fitted(arm: str, *args: object, **kwargs: object) -> Fitted:
        def predict(X: pd.DataFrame) -> np.ndarray:
            seen.setdefault(arm, []).append(X["x"].tolist())
            time.sleep(0.05)
            return np.zeros(len(X))

        def per_model(X: pd.DataFrame) -> dict[str, np.ndarray]:
            time.sleep(0.3)
            return {"m": np.zeros(len(X))}

        def columns() -> dict:
            time.sleep(0.3)                             # loading the fold models: after the timings, in neither
            return _columns(12)

        return Fitted(predict=predict, model=object(), details={"shipped": "m", "family_models": {}},
                      per_model=per_model, columns=columns)

    monkeypatch.setattr(run, "fit", fitted)
    split = _split()
    for arm in arms.ARMS:
        record = run_one(arm, "lightgbm", _args(), split, _header(arm), tmp_path)
        assert 0.05 <= record["predict_s"] < 0.3 and record["predict_s"] == round(record["predict_s"], 3)
        assert record["fit_s"] < 0.3 and record["columns"] == _columns(12)
    held_out = split.test["x"].tolist()
    assert seen == {arm: [held_out] for arm in arms.ARMS}


def test_a_failed_fits_record_keeps_the_exceptions_type_and_never_its_message() -> None:
    """A message can name a column of the data or the person who ran the fit: it stays in the local log."""
    for exc in (KeyError("income__TE_mean"), OSError(r"C:\Users\Jane.Doe\x.bin"), ValueError("num__a_div_b")):
        try:
            raise exc
        except Exception as caught:
            out = failure(caught)
        assert out["error"] == type(exc).__name__ and set(out) == {"error", "failed_at"}
        assert out["failed_at"].startswith("test_harness.py:")


def test_a_fit_out_of_disk_or_memory_records_nothing_and_stops_the_run(tmp_path: Path) -> None:
    """A full disk or a MemoryError says nothing of the arm: no record (which would count as a loss and be skipped by
    a relaunch), and the run stops with what to do; any other error is the fit's result."""
    import errno

    from recording import OutOfResources, out_of, record_fit

    def failing(exc: BaseException) -> Callable[[dict], dict]:
        def fit(_: dict) -> dict:
            raise exc
        return fit

    def wrapped() -> None:                              # a library that re-raises the error as its own
        try:
            raise OSError(errno.ENOSPC, "No space left on device")
        except OSError as inner:
            raise RuntimeError("could not save the model") from inner

    for exc, short in ((MemoryError(), "memory"), (OSError(errno.ENOSPC, "full"), "disk"),
                       (OSError(22, "disk full", None, 112), "disk")):
        with pytest.raises(OutOfResources, match=f"ran out of {short}.*Nothing was recorded.*run the same command"):
            record_fit({"arm": "parleml-fe"}, tmp_path / "fit.log", failing(exc))
        assert (tmp_path / "fit.log").exists()
    try:
        wrapped()
    except RuntimeError as caught:
        assert out_of(caught) == "disk"
    assert issubclass(OutOfResources, SystemExit) and out_of(ValueError("x")) is None
    assert out_of(OSError(errno.ENOENT, "missing")) is None
    assert record_fit({"arm": "a"}, tmp_path / "fit.log", failing(ValueError("x")))["error"] == "ValueError"


def test_fits_are_named_by_dataset_repeat_fold_roster_and_arm() -> None:
    assert all("-" not in roster for roster in ROSTERS)
    assert fit_name("blood-transfusion-service-center", 0, 2, "lightgbm", "autogluon-prep") == (
        "blood-transfusion-service-center-fold2-lightgbm-autogluon-prep")
    assert fit_name("heloc", 1, 0, "catboost", "parleml") == "heloc-repeat1-fold0-catboost-parleml"


def test_kept_models_move_to_their_fits_folder_and_otherwise_go(tmp_path: Path) -> None:
    from recording import keep_or_remove

    for name in ("first", "second"):
        fitted = tmp_path / name
        fitted.mkdir()
        (fitted / "model.pkl").write_text(name)
        keep_or_remove(fitted, str(tmp_path / "kept"), "toy-fold0-lightgbm-parleml")    # the second replaces it
        assert not fitted.exists()
    assert (tmp_path / "kept" / "toy-fold0-lightgbm-parleml" / "model.pkl").read_text() == "second"
    gone = tmp_path / "gone"
    gone.mkdir()
    keep_or_remove(gone, None, "unused")
    assert not gone.exists()


def test_xgboost_installed_as_xgboost_cpu_is_recorded_by_its_version(monkeypatch: pytest.MonkeyPatch) -> None:
    installed = {"xgboost-cpu": "3.3.0", "autogluon.tabular": AUTOGLUON_VERSION}

    def version(name: str) -> str:
        if name not in installed:
            raise recording.metadata.PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(recording.metadata, "version", version)
    versions = recording.environment()["versions"]
    assert versions["xgboost"] == "3.3.0" and versions["catboost"] is None


def test_a_run_writes_the_packages_the_requirements_reach_beside_the_results(tmp_path: Path) -> None:
    path = recording.write_constraints(tmp_path / "suite-lightgbm.jsonl")
    assert path.name == "suite-lightgbm.constraints.txt"
    pins = path.read_text(encoding="utf-8").splitlines()
    names = {line.split("==")[0].lower().replace("_", "-").replace(".", "-") for line in pins}
    # AutoGluon and what it needs, numpy among them; nothing the requirements do not reach (the test runner).
    assert {"autogluon-tabular", "numpy", "lightgbm", "psutil"} <= names and "pytest" not in names
    assert pins == sorted(pins, key=str.lower)


def test_the_constraints_follow_the_requirements_and_their_extras(tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    class Dist:
        def __init__(self, name: str, requires: list[str]) -> None:
            self.metadata, self.version, self.requires = {"Name": name}, "1.0", requires

    dists = {"top": Dist("top", ["mid", "opt; extra == 'more'", "never; extra == 'other'", "gone"]),
             "mid": Dist("mid", ["leaf>=1"]), "leaf": Dist("leaf", []), "opt": Dist("opt", []),
             "never": Dist("never", []), "unrelated": Dist("unrelated", [])}

    def distribution(name: str) -> Dist:
        if name not in dists:
            raise recording.metadata.PackageNotFoundError(name)
        return dists[name]

    monkeypatch.setattr(recording.metadata, "distribution", distribution)
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("# a comment\ntop[more]==1.0  # why\n-r other.txt\n", encoding="utf-8")
    assert recording.constraints(requirements) == ["leaf==1.0", "mid==1.0", "opt==1.0", "top==1.0"]


def test_parlemls_model_names_read_back_as_its_roster_specs() -> None:
    """Against the roster the run resolved: one set per family names each family's model by the family
    (``LightGBM_BAG_L1`` is ``GBM:interactions``); a roster of variants reads their suffixes."""
    pytest.importorskip("parleml_ml4")
    assert spec_of("LightGBM_BAG_L1", ["GBM:interactions"]) == "GBM:interactions"
    assert spec_of("LinearModel_BAG_L1", ["GBM:interactions", "LR:interactions"]) == "LR:interactions"
    variants = ["GBM:gbdt", "GBM:candidates", "GBM:interactions"]
    assert [spec_of(f"LightGBM_{s}_BAG_L1", variants) for s in ("GBDT", "CANDIDATES", "INTERACTIONS")] == variants
    assert [spec_of(n, ["LR", "LR:candidates"]) for n in ("LinearModel_BAG_L1", "LinearModel_CANDIDATES_BAG_L1")] == [
        "LR", "LR:candidates"]
    assert spec_of("WeightedEnsemble_L2", ["GBM:interactions"]) is None


def test_probabilities_are_read_by_class_code() -> None:
    proba = pd.DataFrame({2: [0.2], 0: [0.5], 1: [0.3]})
    assert class_matrix(proba, 3)[0].tolist() == pytest.approx([0.5, 0.3, 0.2])
    assert class_matrix(pd.DataFrame({0: [0.4], 1: [0.6]}), 3)[0, 2] == pytest.approx(1e-15, abs=1e-14)


def test_every_roster_names_the_same_models_for_both_tools() -> None:
    for roster in ROSTERS.values():
        assert {spec.split(":")[0] for spec in roster.parleml} == set(roster.autogluon)
        assert roster.parleml_models() == list(roster.parleml)
    assert ROSTERS["lightgbm"].parleml_models() == ["GBM:gbdt"]


def test_a_parleml_older_than_the_stage_gate_or_another_autogluon_is_refused(
        monkeypatch: pytest.MonkeyPatch) -> None:
    installed = {"parleml-ml4": "0.8.0", "autogluon.tabular": AUTOGLUON_VERSION}
    monkeypatch.setattr(arms, "installed", installed.get)
    monkeypatch.setattr(arms, "_requires", lambda package: ["parleml-fe==0.9.0"])
    with pytest.raises(SystemExit, match=r"parleml-ml4 0\.8\.0 is older than this benchmark needs \(0\.9\.0\)"):
        require(["parleml"])
    # A release after the ones this harness was written for is refused too: its benchmark is that release's.
    installed["parleml-ml4"] = "0.10.0"
    with pytest.raises(SystemExit, match=r"parleml-ml4 0\.10\.0 is newer than this benchmark runs \(before 0\.10\)"):
        require(["parleml"])
    # ParleML's engine runs the parleml-fe release it asks for.
    installed["parleml-ml4"] = "0.9.1"
    with pytest.raises(SystemExit, match=r"parleml-ml4 asks for parleml-fe==0\.9\.0, and parleml-fe is not installed"):
        require(["parleml"])
    installed["parleml-fe"] = "0.9.1"
    with pytest.raises(SystemExit, match=r"parleml-fe==0\.9\.0, and parleml-fe 0\.9\.1 is installed"):
        require(["parleml"])
    installed["parleml-fe"] = "0.9.0"
    require(["parleml"])
    del installed["parleml-fe"]
    require(["autogluon", "autogluon-prep"])
    # The comparison with TabPrep stops before any fit without a parleml-fe of the same releases.
    with pytest.raises(SystemExit, match=r"parleml-fe is not installed\. Install the benchmark's requirements"):
        require(compare_fe.ARMS)
    with pytest.raises(SystemExit, match=r"parleml-fe is not installed\. .*: pip install -r requirements-fe\.txt$"):
        require(compare_fe.ARMS, (), "requirements-fe.txt")
    installed["parleml-fe"] = "0.8.0"
    with pytest.raises(SystemExit, match=r"parleml-fe 0\.8\.0 is older than this benchmark needs \(0\.9\.0\)"):
        require(compare_fe.ARMS)
    installed["parleml-fe"] = "0.9.0"
    require(compare_fe.ARMS)
    installed["autogluon.tabular"] = "1.5.0"
    with pytest.raises(SystemExit, match=r"AutoGluon 1\.5\.0 is installed; this benchmark trains with 1\.6\.3"):
        require(["autogluon"])


def test_the_neural_net_roster_needs_pytorch_before_any_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    """AutoGluon installs PyTorch only with its neural-net extras: without it every AutoGluon fit of the neural net
    would fail, and each failure would count as a ParleML win."""
    installed = {"autogluon.tabular": AUTOGLUON_VERSION}
    monkeypatch.setattr(arms, "installed", installed.get)
    require(["autogluon"], [ROSTERS["lightgbm"], ROSTERS["ensemble"]])
    with pytest.raises(SystemExit, match="AutoGluon's NeuralNetTorch needs PyTorch, which is not installed"):
        require(["autogluon"], [ROSTERS["neural_net"]])
    # The comparison of parleml-fe with TabPrep fits the neural net by default, and names the PyTorch to install.
    with pytest.raises(SystemExit, match=r'needs PyTorch, which is not installed: pip install "torch>=2\.10,<2\.14"'):
        require(["autogluon"], [ROSTERS[f] for f in compare_fe.DEFAULT_FAMILIES], "requirements-fe.txt")
    require(["autogluon"], [ROSTERS[f] for f in compare_fe.DEFAULT_FAMILIES if f != "neural_net"],
            "requirements-fe.txt")
    installed["torch"] = "2.10.0"
    require(["autogluon"], [ROSTERS["neural_net"]])
    # Every requirements file installs it, so every environment holds the same libraries.
    here = Path(__file__).parent
    for name in ("requirements.txt", "requirements-autogluon.txt", "requirements-fe.txt"):
        assert any(line.startswith("torch") for line in (here / name).read_text(encoding="utf-8").splitlines())


def test_the_forests_bag_five_fold_models_in_every_arm() -> None:
    for arm in ("autogluon", "autogluon-prep"):
        for name, family in (("random_forest", "RF"), ("extra_trees", "XT"), ("ensemble", "RF"), ("ensemble", "XT")):
            (model,) = hyperparameters(arm, ROSTERS[name], 0)[family]
            assert model["ag_args_ensemble"] == {"use_child_oof": False}, (arm, name, family)


def test_every_familys_candidate_arm_runs_the_prep_lightgbms_generators_packaged_for_the_family() -> None:
    """LightGBM's TabPrep arm is the Prep LightGBM; every other family keeps AutoGluon's settings and runs the Prep
    LightGBM's generators with its draws, the raw categories kept for the families that read them."""
    whole = prep_lightgbm(4)[arms.FEATURE_STAGE_KEY]
    models = hyperparameters("autogluon-prep", ROSTERS["ensemble"], 4)
    assert models["GBM"] == [prep_lightgbm(4)]
    for family in ("CAT", "XGB", "RF", "XT", "LR"):
        (model,) = models[family]
        assert set(model) - {"ag_args_ensemble"} == {arms.FEATURE_STAGE_KEY, "ag_args"}
        assert model["ag_args"] == {"name_prefix": "Prep"}
        stage = model[arms.FEATURE_STAGE_KEY]
        assert stage["feature_generators"] == whole["feature_generators"]
        assert ("passthrough_types" in stage) == (family not in arms.READS_RAW_CATEGORIES)
    assert hyperparameters("autogluon-prep", ROSTERS["neural_net"], 0)["NN_TORCH"][0][arms.FEATURE_STAGE_KEY] == (
        {"feature_generators": prep_lightgbm(0)[arms.FEATURE_STAGE_KEY]["feature_generators"]})


def test_autogluons_prep_lightgbm_carries_its_feature_stage() -> None:
    stage = prep_lightgbm(0)[arms.FEATURE_STAGE_KEY]
    assert stage["passthrough_types"] == {"invalid_raw_types": ["category", "object"]}


def test_both_tools_get_the_same_prepared_frame() -> None:
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0], "city": ["a", None, "b"], "flag": [True, False, True],
                          "id": [7, 8, 7], "y": ["no", "yes", "no"]})
    out, (numeric, categorical, dates) = prepare(frame, "y", "binary", {"id": "category"})
    assert numeric == ["x"] and categorical == ["city", "flag", "id"] and dates == []
    assert out["y"].tolist() == [0, 1, 0] and out["city"].tolist()[::2] == ["a", "b"] and out["city"].isna()[1]
    assert out["id"].tolist() == ["7", "8", "7"]


def test_a_column_of_another_type_is_refused_not_dropped() -> None:
    frame = pd.DataFrame({"x": [1.0, 2.0], "span": pd.to_timedelta([1, 2], unit="D"), "y": [0.5, 1.5]})
    with pytest.raises(SystemExit, match="span"):
        prepare(frame, "y", "regression", {})


def test_a_suite_entry_without_every_digest_is_refused(tmp_path: Path) -> None:
    from tabarena import files

    entry = {"name": "toy", "revision": "r" * 40, "path": "toy/1", "sha256": {"table": "0" * 64}}
    with pytest.raises(SystemExit, match="no sha256 for its task, splits, dtypes file"):
        files(entry, tmp_path)


# The suite whose tables declare column roles (role_tables.py, suites/roles5.json).

def _role_suite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict, dict]:
    """A suite with one table read from a local file: a number, a category, a note (text), tags (tokens), a job
    title (messy), a ticket (a code) and a binary label."""
    import role_tables

    rng = np.random.default_rng(0)
    n = 60
    table = pd.DataFrame({
        "x": rng.normal(size=n), "city": rng.choice(["a", "b", "c"], n),
        "note": rng.choice(["late again", "asked for a refund", "no issues"], n),
        "tags": rng.choice(["red,blue", "blue", "green,red"], n), "title": rng.choice(["Sr Eng", "sr. engineer"], n),
        "ticket": rng.choice(["A/5 21171", "PC 17599"], n), "y": rng.integers(0, 2, n)})
    path = tmp_path / "toy.csv"
    table.to_csv(path, index=False)
    entry = {"name": "toy", "rows": n, "source": "url", "origin": "made here", "licence": "none needed",
             "files": [{"url": "https://example.invalid/toy.csv", "format": "csv", "sha256": "a" * 64}],
             "target": "y", "task": "binary", "metric": "auc", "split": {"folds": 3, "seed": 0},
             "roles": {"text": ["note"], "tokens": {"tags": ","}, "messy": ["title"], "codes": {"ticket": "auto"}}}
    monkeypatch.setattr(role_tables, "files", lambda entry, cache: {f["url"]: path for f in entry["files"]})
    return {"name": "toyroles", "loader": "roles", "datasets": [entry]}, entry


def test_a_table_with_roles_hands_parleml_its_roles_and_every_arm_the_same_rows(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ParleML is told what the columns are, as a user who declares them; the AutoGluon arms read the same frame and
    infer the types themselves. The roles' columns are no plain number or category of ParleML's."""
    suite, entry = _role_suite(tmp_path, monkeypatch)
    fold = run.load_fold(suite, entry, 0, tmp_path, 0)
    assert fold.settings == {"data.text_domain": ["note"], "data.mt_domain": ["tags"],
                             "data.token_delimiters": {"tags": ","}, "data.code_domain": ["ticket"],
                             "data.dirty_domain": ["title"]}
    assert fold.roles == {"text": ["note"], "tokens": ["tags"], "codes": ["ticket"], "messy": ["title"]}
    pd.testing.assert_frame_equal(fold.parleml.frame, fold.autogluon.frame)
    assert (fold.parleml.numeric, fold.parleml.categorical) == (["x"], ["city"])
    assert len(fold.parleml.test_idx) == 20 and not set(fold.parleml.test_idx) & set(fold.parleml.train_idx)
    # A suite without roles: one split for every arm, no settings.
    monkeypatch.setattr(run, "load", lambda entry, fold, cache, repeat=0: _split())
    plain = run.load_fold({"name": "tabarena24"}, ENTRY, 0, tmp_path, 0)
    assert plain.parleml is plain.autogluon and plain.settings == {} and plain.roles == {}


def test_a_table_read_from_its_own_files_is_pinned_by_their_digests(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, entry = _role_suite(tmp_path, monkeypatch)
    assert run.identity(ENTRY) == (ENTRY["revision"], ENTRY["sha256"]["table"])
    revision, digest = run.identity(entry)
    assert revision == "files" and len(digest) == 64
    other = {**entry, "files": [{**entry["files"][0], "sha256": "b" * 64}]}
    assert run.identity(other)[1] != digest
    header = run.header(entry, 0, "lightgbm", "parleml", _args(), ENV)
    assert (header["revision"], header["table_sha256"]) == ("files", digest)


def test_only_parlemls_arm_takes_a_tables_roles_and_never_a_setting_the_arms_share(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="takes no ParleML settings"):
        arms.fit("autogluon-prep", ROSTERS["lightgbm"], _split(), path=str(tmp_path), seed=0, cpus=1, time_limit=60,
                 settings={"data.text_domain": ["note"]})
    pytest.importorskip("parleml_ml4")
    with pytest.raises(ValueError, match=r"cannot set what every arm holds equal: engine\.num_bag_folds"):
        arms.fit("parleml", ROSTERS["lightgbm"], _split(), path=str(tmp_path), seed=0, cpus=1, time_limit=60,
                 settings={"engine.num_bag_folds": 3})


def test_the_published_suite_with_roles_names_a_licence_and_a_digest_for_every_table() -> None:
    """What is published must be publishable: every table's source states a licence, every file has its sha256, and
    no table has a group or time structure (the arms share their bag folds)."""
    import json

    import role_tables

    suite = json.loads((recording.HERE / "suites" / "roles5.json").read_text(encoding="utf-8"))
    # Five tables, one of them read twice: the county employees with two columns as messy strings, then as word lists.
    assert role_tables.declares_roles(suite) and len({entry["origin"] for entry in suite["datasets"]}) == 5
    assert [entry["name"] for entry in suite["datasets"]].count("employee_salaries_words") == 1
    for entry in suite["datasets"]:
        assert entry["source"] == "url" and entry["origin"], entry["name"]
        assert entry["licence"] and "internal" not in entry["licence"].lower(), entry["name"]
        assert "not verified" not in entry["licence"].lower(), entry["name"]
        assert all(len(f["sha256"]) == 64 for f in entry["files"]), entry["name"]
        assert any(entry["roles"].get(role) for role in role_tables.ROLES), entry["name"]


# The tables a user fetches (a file's ``local`` name, an entry's ``terms``; suites/text5.json).

def _fetched_entry(sha256: str | None) -> dict:
    spec = {"local": "toy.csv", "format": "csv", "from": "https://example.invalid/datasets/toy"}
    return {"name": "toy", "rows": 4, "source": "url", "origin": "made here", "licence": "none needed",
            "terms": "Free to use; its source gives the file to an account.",
            "files": [{**spec, "sha256": sha256} if sha256 else spec],
            "target": "y", "task": "binary", "metric": "auc", "split": {"folds": 2, "seed": 0}}


def test_a_table_its_user_fetches_is_read_from_the_cache_and_checked(tmp_path: Path,
                                                                    capsys: pytest.CaptureFixture[str]) -> None:
    """A file the harness cannot download: a missing one stops the run with where to get it and where to put it; one
    the suite does not pin stops with its digest; one of another version is named and left in place; the pinned one
    is read, and the table's terms are printed the first time only."""
    import hashlib

    import role_tables

    role_tables._TERMS_SHOWN.clear()
    folder = tmp_path / "role_tables" / "toy"
    with pytest.raises(SystemExit, match=r"Get 'toy.csv' from https://example.invalid/datasets/toy .* put it at"):
        role_tables.files(_fetched_entry("a" * 64), tmp_path)
    folder.mkdir(parents=True)
    content = b"x,y\n1,0\n2,1\n3,0\n4,1\n"
    (folder / "toy.csv").write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    with pytest.raises(SystemExit, match=f"does not pin 'toy.csv' yet.*sha256 {digest}"):
        role_tables.files(_fetched_entry(None), tmp_path)
    with pytest.raises(SystemExit, match="is not the file the suite pins"):
        role_tables.files(_fetched_entry("a" * 64), tmp_path)
    assert (folder / "toy.csv").exists()                              # the user's file is never removed
    entry = _fetched_entry(digest)
    capsys.readouterr()
    assert role_tables.files(entry, tmp_path) == {"toy.csv": folder / "toy.csv"}
    loaded = role_tables.load(entry, 0, tmp_path)
    assert loaded.split.frame.shape == (4, 2) and len(loaded.split.test_idx) == 2
    assert run.identity(entry)[0] == "files" and run.identity(_fetched_entry(None))[0] == "files"
    # Printed once per table in a process: by the checks above, not again by these two reads.
    assert "toy: Free to use" not in capsys.readouterr().err
    role_tables._TERMS_SHOWN.clear()
    role_tables.files(entry, tmp_path)
    assert capsys.readouterr().err.count("toy: Free to use; its source gives the file to an account.") == 1
    assert role_tables._where(["--cache", str(tmp_path), str(_suite_file(tmp_path, entry)), "toy"]) == 0
    assert f"sha256 {digest}" in capsys.readouterr().out


def _suite_file(tmp_path: Path, entry: dict) -> Path:
    import json

    path = tmp_path / "suite.json"
    path.write_text(json.dumps({"name": "toys", "loader": "roles", "datasets": [entry]}), encoding="utf-8")
    return path


def test_the_suite_of_fetched_tables_states_each_tables_terms() -> None:
    """Every table of ``text5`` states its licence as read and the terms its user accepts; every file is pinned by
    its sha256, and a file the user fetches names where it comes from."""
    import json

    import role_tables

    suite = json.loads((recording.HERE / "suites" / "text5.json").read_text(encoding="utf-8"))
    assert role_tables.declares_roles(suite) and len(suite["datasets"]) == 5
    for entry in suite["datasets"]:
        assert entry["source"] == "url" and entry["origin"] and entry["licence"] and entry["terms"], entry["name"]
        assert any(entry["roles"].get(role) for role in role_tables.ROLES), entry["name"]
        for spec in entry["files"]:
            assert len(spec["sha256"]) == 64, entry["name"]
            if "local" in spec:
                assert spec["from"].startswith("https://www.kaggle.com/datasets/"), entry["name"]
    fetched = [e["name"] for e in suite["datasets"] if any("local" in f for f in e["files"])]
    assert fetched == ["fake_job_postings", "womens_clothing_reviews"]


def test_the_library_comparison_tells_parleml_fe_a_tables_roles(tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """``compare_fe.py`` on a suite with roles: every arm reads the same frame, parleml-fe is told the text, token,
    code and messy columns and the domains as its ``Columns`` takes them (a domain by the library's name of it), and a
    column of a domain the library does not read is a category."""
    import role_tables

    suite, entry = _role_suite(tmp_path, monkeypatch)
    entry["roles"]["domains"] = {"zip": ["city"]}
    split = compare_fe.load_split(suite, entry, 0, tmp_path, 0)
    assert split.roles == {"text": ["note"], "tokens": {"tags": ","}, "messy": ["title"], "codes": {"ticket": "auto"},
                           "postal_code": ["city"]}
    assert (split.numeric, split.categorical) == (["x"], [])
    assert set(split.roles) <= set(role_tables.LIBRARY_ROLES)
    pfe = pytest.importorskip("parleml_fe")
    columns = pfe.Columns(numeric=split.numeric, categorical=split.categorical, times=split.dates, **split.roles)
    assert list(columns.text) == ["note"] and dict(columns.tokens) == {"tags": ","}
    assert list(columns.postal_code) == ["city"]
    entry["roles"]["domains"] = {"street": ["city"]}                    # a kind only ParleML's engine reads
    split = compare_fe.load_split(suite, entry, 0, tmp_path, 0)
    assert "street" not in split.roles and split.categorical == ["city"]
    # A suite without roles: the split as it always was.
    monkeypatch.setattr(compare_fe, "load", lambda entry, fold, cache, repeat=0: _split())
    assert compare_fe.load_split({"name": "tabarena24"}, ENTRY, 0, tmp_path, 0).roles == {}


# The business-domain tables (suites/business2.json): a synthetic table generated by synthetic_tables.py, a public one
# (roles5's table of web addresses).

def test_the_synthetic_claims_table_is_the_same_table_from_the_same_seed_and_another_from_another() -> None:
    import synthetic_tables

    first, again = synthetic_tables.claims(rows=600, seed=3), synthetic_tables.claims(rows=600, seed=3)
    pd.testing.assert_frame_equal(first, again)
    assert synthetic_tables.table_sha256(first) == synthetic_tables.table_sha256(again)
    assert synthetic_tables.table_sha256(synthetic_tables.claims(rows=600, seed=4)) != \
        synthetic_tables.table_sha256(first)
    # The wide fields name a row; the label is a rare class.
    assert first["email"].nunique() > 0.95 * len(first) and first["phone"].nunique() > 0.95 * len(first)
    assert 0.02 < first["referred"].mean() < 0.15


def test_a_synthetic_entry_is_generated_checked_against_its_digest_and_read_with_its_roles(tmp_path: Path) -> None:
    import role_tables
    import synthetic_tables

    entry = {"name": "claims_small", "rows": 600, "source": "synthetic", "generator": "claims", "seed": 3,
             "sha256": synthetic_tables.table_sha256(synthetic_tables.claims(rows=600, seed=3)),
             "origin": "synthetic", "licence": "MIT", "target": "referred", "task": "binary", "metric": "auc",
             "roles": {"domains": {"email": ["email"], "zip": ["policy_zip", "claim_zip"], "useragent": ["user_agent"]},
                       "times": {"claim_date": "%Y-%m-%d"}},
             "split": {"folds": 3, "seed": 0}}
    suite = {"name": "toys", "loader": "roles", "datasets": [entry]}
    assert role_tables.files(entry, tmp_path) == {} and not list(tmp_path.iterdir())      # nothing downloaded
    split = compare_fe.load_split(suite, entry, 0, tmp_path, 0)
    assert split.roles == {"email": ["email"], "postal_code": ["policy_zip", "claim_zip"], "user_agent": ["user_agent"]}
    assert split.dates == ["claim_date"] and "email" not in split.categorical
    assert run.identity(entry) == ("synthetic", entry["sha256"])
    fold = run.load_fold(suite, entry, 0, tmp_path, 0)
    assert fold.settings["data.zip_domain"] == ["policy_zip", "claim_zip"]
    with pytest.raises(SystemExit, match="not the one the suite pins"):
        role_tables.load({**entry, "sha256": "0" * 64}, 0, tmp_path)
    with pytest.raises(SystemExit, match="no generator"):
        role_tables.load({**entry, "generator": "nothing"}, 0, tmp_path)


def test_a_domain_the_installed_release_has_no_role_for_reaches_it_as_a_category_and_the_record_says_so(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A parleml-fe release older than the domain roles (0.9.1's ``Columns``) runs every table: a declared domain it
    has no role for is a plain category, as it was before the roles, and the fit's record names it."""
    import role_tables
    import synthetic_tables

    entry = {"name": "claims_small", "rows": 600, "source": "synthetic", "generator": "claims", "seed": 3,
             "sha256": synthetic_tables.table_sha256(synthetic_tables.claims(rows=600, seed=3)),
             "target": "referred", "task": "binary", "metric": "auc",
             "roles": {"domains": {"email": ["email"], "zip": ["policy_zip", "claim_zip"]}},
             "split": {"folds": 3, "seed": 0}}
    loaded = role_tables.load(entry, 0, tmp_path)
    released = frozenset({"numeric", "categorical", "times", "text", "tokens", "weighted_tokens", "codes", "messy",
                          "entity", "base_time", "drop"})                             # parleml-fe 0.9.1's Columns
    split = role_tables.library_split(loaded, takes=released)
    assert split.roles == {} and {"email", "policy_zip", "claim_zip"} <= set(split.categorical)
    assert split.as_categories == {"email": ["email"], "zip": ["policy_zip", "claim_zip"]}
    # Only the missing role falls back; the one the release has is declared.
    split = role_tables.library_split(loaded, takes=released | {"email"})
    assert split.roles == {"email": ["email"]} and split.as_categories == {"zip": ["policy_zip", "claim_zip"]}
    assert "email" not in split.categorical
    # With the library in the path, its own Columns decides.
    pfe = pytest.importorskip("parleml_fe")
    assert role_tables.installed_roles() == frozenset(f.name for f in __import__("dataclasses").fields(pfe.Columns))
    # The record of a parleml-fe fit names the domains that reached it as categories.
    monkeypatch.setattr(compare_fe, "fit_and_predict", lambda *a, **k: (np.full(len(split.test), 0.5), {}))
    seen: dict = {}

    def record_fit(record: dict, log: Path, fit: Callable) -> dict:
        seen.update(record)
        return record

    monkeypatch.setattr(compare_fe, "record_fit", record_fit)
    compare_fe.fit_one("parleml-fe", "lightgbm", split, {"fold": 0}, work=tmp_path, args=argparse.Namespace(
        repeat=0, seed=0, cpus=1, time_limit=60, keep_models=False))
    assert seen["domains_as_categories"] == {"zip": ["policy_zip", "claim_zip"]}


def test_the_business_suite_says_its_synthetic_table_is_synthetic_and_pins_every_table() -> None:
    """What is published must be publishable: the synthetic table is said to be synthetic, generated by the published
    code, and pinned by the digest of the table that code generates; the public table names its licence and its file's
    digest; every domain a table declares is one parleml-fe reads."""
    import json

    import role_tables
    import synthetic_tables

    suite = json.loads((recording.HERE / "suites" / "business2.json").read_text(encoding="utf-8"))
    assert role_tables.declares_roles(suite) and len(suite["datasets"]) == 2
    assert "SYNTHETIC" in suite["description"] and "nothing of accuracy on real data" in suite["description"]
    for entry in suite["datasets"]:
        assert entry["origin"] and entry["licence"] and entry["roles"].get("domains"), entry["name"]
        # The street address is a domain of the ParleML app alone: a plain category for the library.
        assert set(entry["roles"]["domains"]) <= {*role_tables.LIBRARY_DOMAINS, "address"}, entry["name"]
        assert entry["task"] == "binary" and entry["rows"] <= 30_000, entry["name"]
        if entry["source"] == "synthetic":
            assert entry["origin"].startswith("Synthetic") and entry["generator"] in synthetic_tables.GENERATORS
            table = synthetic_tables.generate(entry)                # the digest it pins is the generated table's
            assert len(table) == entry["rows"] and 0.05 <= table[entry["target"]].mean() <= 0.10
        else:
            assert entry["source"] == "url" and all(len(f["sha256"]) == 64 for f in entry["files"]), entry["name"]
            assert "read 20" in entry["licence"], entry["name"]
    # Not part of the set of suites whose results are published.
    assert "business2.json" not in {g["suite"] for g in json.loads(
        (recording.HERE / "suites" / "all36.json").read_text(encoding="utf-8"))["groups"]}


def test_every_domain_the_harness_hands_parleml_fe_is_a_role_of_the_library() -> None:
    import role_tables

    domains = pytest.importorskip("parleml_fe.domains")
    assert set(role_tables.LIBRARY_DOMAINS.values()) == set(domains.DOMAIN_ROLES)


# The tables with a place (suites/coords5.json), and a mirror table read inside a suite with roles.

def test_a_mirror_table_of_a_suite_with_roles_is_read_as_a_suite_without_roles_reads_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``"source": "tabarena"``: the plain loader's frame, rows and positions, so the fit is ``tabarena24``'s of the
    same table; nothing declared, no settings."""
    import role_tables
    import tabarena

    split = _split()
    monkeypatch.setattr(role_tables, "files", lambda entry, cache: {})
    monkeypatch.setattr(tabarena, "load", lambda entry, fold, cache, repeat=0: split)
    entry = {**ENTRY, "source": "tabarena"}
    suite = {"name": "places", "loader": "roles", "datasets": [entry]}
    fold = run.load_fold(suite, entry, 0, tmp_path, 0)
    assert fold.parleml.frame is split.frame and fold.autogluon.frame is split.frame
    assert list(fold.parleml.train_idx) == list(split.train_idx)
    assert list(fold.parleml.test_idx) == list(split.test_idx)
    assert (fold.parleml.numeric, fold.parleml.categorical, fold.parleml.dates) == (["x"], [], [])
    assert fold.settings == {} and fold.roles == {}
    assert run.identity(entry) == run.identity(ENTRY)
    library = compare_fe.load_split(suite, entry, 0, tmp_path, 0)
    assert library.frame is split.frame and library.roles == {}


def test_the_suite_of_tables_with_a_place_is_publishable_and_shares_its_tables_with_tabarena24() -> None:
    """Every table of ``coords5`` names its source, its licence, its pinned files and its coordinate columns, and
    declares no role; a table that is also in ``tabarena24`` pins the same files, read the same way."""
    import json

    import role_tables
    import tabarena

    suites = recording.HERE / "suites"
    suite = json.loads((suites / "coords5.json").read_text(encoding="utf-8"))
    published = {e["name"]: e for e in json.loads((suites / "tabarena24.json").read_text(encoding="utf-8"))["datasets"]}
    assert role_tables.declares_roles(suite) and suite["selection_rule"] and len(suite["datasets"]) == 5
    assert [e["rows"] for e in suite["datasets"]] == sorted(e["rows"] for e in suite["datasets"])
    shared = 0
    for entry in suite["datasets"]:
        assert entry["origin"] and entry["licence"] and not entry.get("roles"), entry["name"]
        assert entry["coordinates"] and all(len(pair) == 2 for pair in entry["coordinates"]), entry["name"]
        if entry["source"] == "url":
            assert all(len(f["sha256"]) == 64 for f in entry["files"]), entry["name"]
            assert entry["task"] == "regression" and entry["split"] == {"folds": 3, "seed": 0}, entry["name"]
            continue
        assert entry["source"] == "tabarena", entry["name"]
        assert sorted(entry["sha256"]) == sorted(tabarena.HF_FILES) and len(entry["revision"]) == 40, entry["name"]
        twin = published.get(entry["name"])
        if twin:
            shared += 1
            assert run.identity(entry) == run.identity(twin), entry["name"]
            assert (entry["path"], entry["sha256"], entry["rows"]) == (twin["path"], twin["sha256"], twin["rows"])
    assert shared == 3


# The comparison of parleml-fe with TabPrep (compare_fe.py, fe_report.py).

def _mixed_split(n: int = 60) -> Split:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"x": rng.normal(size=n), "z": rng.integers(0, 5, n).astype(float),
                          "city": rng.choice(["a", "b", "c"], n).astype(object), "y": rng.integers(0, 2, n)})
    frame.loc[3, "city"] = None
    half = n * 2 // 3
    return Split("toy", frame, "y", "binary", "auc", np.arange(half), np.arange(half, n), ["x", "z"], ["city"], [])


def test_the_fe_comparison_runs_raw_tabprep_and_parleml_fe_on_every_family_the_neural_net_included() -> None:
    assert compare_fe.ARMS == ("autogluon", "autogluon-prep", "parleml-fe", "autogluon-prep-lightgbm-raw",
                               "autogluon-prep-lightgbm", "parleml-fe-prep-lightgbm")
    families = compare_fe.FAMILIES
    assert families == ("lightgbm", "xgboost", "catboost", "random_forest", "extra_trees", "linear", "neural_net")
    # Each family is a one-family roster of the comparison with ParleML, under the name parleml-fe gives it.
    assert all(len(ROSTERS[f].autogluon) == 1 for f in families)
    pfe_families = pytest.importorskip("parleml_fe.families")
    assert set(families) <= {f.name for f in pfe_families.FAMILIES}
    # The Prep LightGBM's settings are a LightGBM's: their three arms run on the LightGBM table alone.
    # The neural net's TabPrep arm keeps the raw categories beside TabPrep's attributes, as CatBoost's does.
    expected = {"lightgbm": compare_fe.ARMS, **{f: ("autogluon", "autogluon-prep", "parleml-fe") for f in families[1:]},
                "tabpfn": ("autogluon", "parleml-fe")}
    assert expected == compare_fe.FAMILY_ARMS
    assert "NN_TORCH" in arms.READS_RAW_CATEGORIES
    assert compare_fe.FE_ARMS == ("parleml-fe", "parleml-fe-prep-lightgbm", compare_fe.VARIANT_ARM)
    # Every family runs by default, the neural net included; the reference model only when named.
    args = compare_fe._arguments([])
    assert args.families == list(families) == list(compare_fe.DEFAULT_FAMILIES) and args.folds == [0, 1, 2]
    assert compare_fe._arguments(["--families", "neural_net,linear"]).families == ["linear", "neural_net"]
    assert args.arms == list(compare_fe.ARMS)
    assert compare_fe._arguments(["--arms", "autogluon-prep,autogluon"]).arms == ["autogluon", "autogluon-prep"]
    for wrong in (["--families", "ensemble"], ["--arms", "parleml"]):
        with pytest.raises(SystemExit):
            compare_fe._arguments(wrong)


class _Predictor:
    """What AutoGluon's ``TabularPredictor`` is to the comparison: trained on a frame, predicting new rows."""

    def __init__(self, models: dict, train: pd.DataFrame) -> None:
        self.models, self.train = models, train

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        assert list(X.columns) == [c for c in self.train.columns if c != "y"]   # the columns it trained on
        return pd.DataFrame({0: np.full(len(X), 0.4), 1: np.full(len(X), 0.6)})


def _fake_autogluon(monkeypatch: pytest.MonkeyPatch, seen: list) -> None:
    def train(models: dict, split: Split, frame: pd.DataFrame, **kwargs: object) -> _Predictor:
        seen.append((models, frame, kwargs))
        return _Predictor(models, frame)

    monkeypatch.setattr(compare_fe, "train_autogluon", train)
    monkeypatch.setattr(compare_fe, "model_columns", lambda predictor: {
        "WhicheverModel_BAG_L1": {"family": "GBM", "mean": 200.2, "min": 199, "max": 201}})


def test_raw_and_tabprep_train_the_rosters_models_at_autogluons_defaults_on_the_raw_columns_and_the_shared_folds(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list = []
    _fake_autogluon(monkeypatch, seen)
    split = _mixed_split()
    folds = bag_folds(split.train["y"], "binary", 3)
    for family in compare_fe.FAMILIES:
        for arm in ("autogluon", "autogluon-prep"):
            pred, times = compare_fe.fit_and_predict(arm, family, split, path=tmp_path, seed=3, cpus=2, time_limit=60)
            models, frame, kwargs = seen[-1]
            # Every family at AutoGluon's defaults; TabPrep adds its feature generators only.
            assert models == (hyperparameters("autogluon", ROSTERS[family], 3) if arm == "autogluon" else
                              with_tabprep(ROSTERS[family], 3))
            assert frame.equals(split.train)
            assert np.array_equal(kwargs.pop("folds"), folds)                        # the folds every arm bags on
            assert kwargs == {"path": str(tmp_path), "seed": 3, "cpus": 2, "time_limit": 60}
            assert pred.shape == (len(split.test_idx), 2)
            assert set(times) == {"model_fit_s", "fit_s", "model_predict_s", "predict_s", "columns"}
            assert times["predict_s"] == times["model_predict_s"]          # TabPrep transforms inside the model
            assert times["columns"] == {"mean": 200.2, "min": 199, "max": 201}  # the model's, its family aside
    # LightGBM's TabPrep arm is a default LightGBM running TabPrep's generators, none of the Prep LightGBM's settings.
    (lightgbm,) = seen[1][0]["GBM"]
    assert lightgbm == {"ag_args": {"name_prefix": "Prep"},
                        arms.FEATURE_STAGE_KEY: candidate_stage(3, keep_raw_categories=False)}
    tuned = set(prep_lightgbm(3)) - {arms.FEATURE_STAGE_KEY, "ag_args"}
    assert {"learning_rate", "num_leaves", "extra_trees", "ag_args_ensemble"} <= tuned and tuned.isdisjoint(lightgbm)
    assert seen[5][0]["CAT"][0][arms.FEATURE_STAGE_KEY] == candidate_stage(3, keep_raw_categories=True)


def test_autogluons_prep_lightgbm_as_shipped_is_read_from_autogluon_and_runs_on_lightgbm_alone(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The fourth arm on LightGBM is AutoGluon's own Prep LightGBM, settings included, read from AutoGluon's
    portfolio, on the raw columns and the shared folds."""
    from autogluon.tabular.configs.zeroshot.zeroshot_portfolio_commercial_2026_08_05 import (
        hyperparameter_portfolio_commercial_2026_08_05 as portfolio,
    )

    seen: list = []
    _fake_autogluon(monkeypatch, seen)
    split = _mixed_split()
    compare_fe.fit_and_predict("autogluon-prep-lightgbm", "lightgbm", split, path=tmp_path, seed=0, cpus=2,
                               time_limit=60)
    models, frame, kwargs = seen[-1]
    assert models == {"GBM": [portfolio["GBM"][0]]} and frame.equals(split.train)
    assert np.array_equal(kwargs["folds"], bag_folds(split.train["y"], "binary", 0))
    (shipped,) = models["GBM"]
    assert shipped["num_leaves"] == portfolio["GBM"][0]["num_leaves"] and shipped["extra_trees"] is True
    with pytest.raises(ValueError, match="no arm 'autogluon-prep-lightgbm' on xgboost"):
        compare_fe.fit_and_predict("autogluon-prep-lightgbm", "xgboost", split, path=tmp_path, seed=0, cpus=1,
                                   time_limit=60)


def test_one_split_into_bag_folds_is_what_parleml_fe_and_autogluon_both_use() -> None:
    rng = np.random.default_rng(0)
    for task, y in (("binary", rng.integers(0, 2, 103)), ("multiclass", rng.integers(0, 3, 103)),
                    ("regression", rng.normal(size=103))):
        folds = bag_folds(pd.Series(y), task, 7)
        splits = fold_splits(folds)
        assert sorted(np.unique(folds)) == [0, 1, 2, 3, 4] and np.array_equal(folds, bag_folds(pd.Series(y), task, 7))
        assert not np.array_equal(folds, bag_folds(pd.Series(y), task, 8))           # drawn with the seed
        for k, (train, held) in enumerate(splits):
            assert np.array_equal(held, np.flatnonzero(folds == k)) and len(train) + len(held) == len(y)
        if task != "regression":                                                     # stratified by the class
            for label in np.unique(y):
                counts = np.bincount(folds[y == label], minlength=5)
                assert counts.max() - counts.min() <= 1
        # parleml-fe, given the folds, cross-fits over exactly them.
        pfe = pytest.importorskip("parleml_fe")
        bound = pfe.Folds.from_indices(splits, by="random").bind(pd.RangeIndex(len(y)))
        assert [(t.tolist(), h.tolist()) for t, h in bound] == [(t.tolist(), h.tolist()) for t, h in splits]
        # AutoGluon, given each row's fold as its groups, bags on exactly them, fold 0 first.
        cv_splitter = pytest.importorskip("autogluon.common.utils.cv_splitter")
        bagged = cv_splitter.CVSplitter(n_splits=5, groups=pd.Series(folds), stratify=task != "regression",
                                        bin=task == "regression", random_state=8).split(None, pd.Series(y))
        assert [(np.sort(t).tolist(), np.sort(h).tolist()) for t, h in bagged] == [
            (t.tolist(), h.tolist()) for t, h in splits]


def test_autogluon_gets_the_folds_as_its_groups_column(monkeypatch: pytest.MonkeyPatch) -> None:
    tabular = pytest.importorskip("autogluon.tabular")
    made: dict = {}

    class Predictor:
        def __init__(self, **kwargs: object) -> None:
            made["init"] = kwargs

        def fit(self, train: pd.DataFrame, **kwargs: object) -> None:
            made["train"] = train

    monkeypatch.setattr(tabular, "TabularPredictor", Predictor)
    split = _mixed_split()
    folds = bag_folds(split.train["y"], "binary", 0)
    arms.train_autogluon({"GBM": [{}]}, split, split.train, path="x", seed=0, cpus=1, time_limit=60, folds=folds)
    assert made["init"]["groups"] == arms.FOLD_COLUMN
    assert made["train"][arms.FOLD_COLUMN].tolist() == folds.tolist()
    assert made["train"].drop(columns=[arms.FOLD_COLUMN]).equals(split.train)
    arms.train_autogluon({"GBM": [{}]}, split, split.train, path="x", seed=0, cpus=1, time_limit=60)
    assert "groups" not in made["init"] and arms.FOLD_COLUMN not in made["train"]   # run.py's arms: AutoGluon's folds
    with pytest.raises(ValueError, match="already have a column '__bag_fold__'"):
        arms.train_autogluon({"GBM": [{}]}, split, made["train"].assign(**{arms.FOLD_COLUMN: 0}), path="x", seed=0,
                             cpus=1, time_limit=60, folds=folds)


def _autogluon_rows(n: int = 40) -> tuple[pd.DataFrame, pd.Series, object, pd.DataFrame]:
    """Rows as AutoGluon hands them to a model (after its own feature generation), their labels, AutoGluon's record
    of their types, and the raw rows: two numbers, a category, a category of two values and a date."""
    generators = pytest.importorskip("autogluon.features.generators")
    rng = np.random.default_rng(0)
    raw = pd.DataFrame({"x": rng.normal(size=n), "z": rng.integers(0, 5, n).astype(float),
                        "city": rng.choice(["a", "b", "c"], n).astype(object),
                        "member": rng.choice(["yes", "no"], n).astype(object),
                        "joined": pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 900, n), unit="D")})
    pipeline = generators.AutoMLPipelineFeatureGenerator(verbosity=0)
    rows = pipeline.fit_transform(raw)
    return rows, pd.Series(rng.integers(0, 2, n)), pipeline.feature_metadata, raw


def _fake_ahead(monkeypatch: pytest.MonkeyPatch, fe_stage: types.ModuleType, raw: pd.DataFrame,
                form: Callable[[pd.DataFrame], pd.DataFrame], fit_s: float = 3.0) -> tuple[str, list]:
    """A parleml-fe fitted ahead, faked: every fold's part (and the all-rows parts) gives ``form`` of the raw rows,
    whatever rows a fold trained on; each call recorded (``calls``: the step, the fold, the index of the rows)."""
    calls: list = []

    class Part:
        def __init__(self, k: int) -> None:
            self.index = k

        def fit_output(self, X: pd.DataFrame, family: str | None = None) -> pd.DataFrame:
            calls.append(("fit_output", self.index, X.index.tolist()))
            return form(X)

        def transform(self, X: pd.DataFrame, family: str | None = None) -> pd.DataFrame:
            calls.append(("transform", self.index, X.index.tolist()))
            return form(X)

    fitted = types.SimpleNamespace(fold_for=lambda index: Part(0), fold=Part,
                                   transform=lambda X, family=None: Part(-1).transform(X, family))
    monkeypatch.setattr(fe_stage, "_AHEAD", {"ahead": fe_stage._Ahead(types.SimpleNamespace(fitted_=fitted),
                                                                      "lightgbm", raw, fit_s)})
    return "ahead", calls


def test_parleml_fe_is_fitted_once_ahead_on_the_bag_folds_and_each_fold_model_reads_its_own_fold() -> None:
    """parleml-fe is fitted once, before AutoGluon, its folds the bag folds; a fold model's stage hands over its fold's
    training rows' attributes as the fit made them and transforms every other row (its held-out fold, the test rows)
    with its fold's part, fitting nothing; AutoGluon's memory estimate reads the parts fitted on all training rows."""
    fe_stage = pytest.importorskip("fe_stage")
    pfe = pytest.importorskip("parleml_fe")
    split = _mixed_split(150)
    folds = bag_folds(split.train["y"], "binary", 3)
    X, y = split.train.drop(columns=["y"]), split.train["y"]
    X_test = split.test.drop(columns=["y"])
    with pytest.raises(ValueError, match="test rows' labels repeat training rows' labels"):
        fe_stage.fit_ahead("lightgbm", split, folds, X_test, seed=3, cpus=1)
    X_test = X_test.set_axis(pd.RangeIndex(len(X), len(X) + len(X_test)))
    key = fe_stage.fit_ahead("lightgbm", split, folds, X_test, seed=3, cpus=1)
    run = fe_stage._AHEAD[key]
    assert list(fe_stage._AHEAD) == [key] and run.family == "lightgbm" and run.fit_s > 0
    assert [(t.tolist(), h.tolist()) for t, h in run.engineer.folds_] == [
        (t.tolist(), h.tolist()) for t, h in fold_splits(folds)]
    fitted = run.engineer.fitted_
    for k, (train, held) in enumerate(fold_splits(folds)):
        stage = fe_stage.FeatureEngineerStage(family="lightgbm", ahead=key, target_type="binary", verbosity=0)
        # AutoGluon hands its own form of the rows; the stage finds them by their labels, whether or not the model
        # says it is training (the forests and the neural net never pass is_train).
        flag = {"is_train": True} if k % 2 else {}
        out = stage.fit_transform(X.iloc[train].assign(x=0.0), y.iloc[train], problem_type="binary", **flag)
        part = fitted.fold(k)
        assert stage.fold == k and out.index.equals(X.index[train])
        pd.testing.assert_frame_equal(out, part.fit_output(X.iloc[train], family="lightgbm"))
        pd.testing.assert_frame_equal(stage.transform(X.iloc[held]), part.transform(X.iloc[held], family="lightgbm"))
        pd.testing.assert_frame_equal(stage.transform(X_test), part.transform(X_test, family="lightgbm"))
    # AutoGluon's memory estimate: a throwaway copy, on some of a fold model's rows, sized on the all-rows parts.
    estimate = fe_stage.FeatureEngineerStage(family="lightgbm", ahead=key, target_type="binary", verbosity=0)
    sample = X.index[fold_splits(folds)[0][0][:30]]
    out = estimate.fit_transform(X.loc[sample], y.loc[sample], problem_type="binary")
    assert estimate.fold == -1
    pd.testing.assert_frame_equal(out, fitted.transform(X.loc[sample], family="lightgbm"))
    # A fold model trains on a bag fold's rows, never on others; a stage without its parleml-fe is refused.
    with pytest.raises(pfe.errors.FoldMismatchError):
        fe_stage.FeatureEngineerStage(family="lightgbm", ahead=key, target_type="binary", verbosity=0).fit_transform(
            X.loc[sample], y.loc[sample], problem_type="binary", is_train=True)
    with pytest.raises(RuntimeError, match="not fitted ahead"):
        fe_stage.FeatureEngineerStage(family="lightgbm", ahead="other", target_type="binary",
                                      verbosity=0).fit_transform(X, y, problem_type="binary", is_train=True)


def test_autogluon_builds_the_parleml_fe_stage_as_the_models_one_generator() -> None:
    """The stage holds the key of the parleml-fe fitted ahead alone, and AutoGluon's model hook builds it as the
    model's only feature generator: nothing of TabPrep, no passthrough of the raw columns."""
    fe_stage = pytest.importorskip("fe_stage")
    from autogluon.tabular.models import LGBModel

    inside = fe_stage.stage("lightgbm", "ahead")
    assert inside == {"feature_generators": [(fe_stage.FeatureEngineerStage, {"family": "lightgbm",
                                                                              "ahead": "ahead"})]}
    built = LGBModel(problem_type="binary").get_preprocessor(ag_params=inside)
    assert type(built) is fe_stage.FeatureEngineerStage
    assert (built.family, built.ahead, built.target_type, built.fold) == ("lightgbm", "ahead", "binary", None)


def test_the_fe_arms_fit_parleml_fe_ahead_and_the_stock_model_or_the_prep_lightgbm_settings_read_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fe_stage = pytest.importorskip("fe_stage")
    seen: list = []
    ahead: list = []
    _fake_autogluon(monkeypatch, seen)
    monkeypatch.setattr(compare_fe, "_fe_times", lambda predictor, model, X: {"fe_fit_s": 2.5, "fe_transform_s": 0.25})

    def fit_ahead(family: str, split_: Split, folds_: np.ndarray, X_test: pd.DataFrame, **kwargs: object) -> str:
        ahead.append((family, folds_, X_test, kwargs))
        return f"ahead-{len(ahead)}"

    monkeypatch.setattr(fe_stage, "fit_ahead", fit_ahead)
    split = _mixed_split()
    folds = bag_folds(split.train["y"], "binary", 3)

    def fitted(arm: str, family: str) -> tuple[dict, dict, str]:
        _, times = compare_fe.fit_and_predict(arm, family, split, path=tmp_path, seed=3, cpus=2, time_limit=60)
        models, frame, kwargs = seen[-1]
        # Every arm trains on the raw training rows and the shared folds.
        assert frame.equals(split.train) and np.array_equal(kwargs["folds"], folds)
        return models, times, f"ahead-{len(ahead)}"

    for family in compare_fe.FAMILIES:
        models, times, key_ = fitted("parleml-fe", family)
        # parleml-fe fitted ahead on the shared folds, the test rows labelled after the training rows.
        fam, fe_folds, X_test, kwargs = ahead[-1]
        assert fam == family and np.array_equal(fe_folds, folds)
        assert kwargs == {"seed": 3, "cpus": 2, "settings": None}   # parleml-fe's defaults, the stock model's family
        assert X_test.index.tolist() == list(range(len(split.train), len(split.train) + len(split.test)))
        assert X_test.reset_index(drop=True).equals(split.test.drop(columns=["y"]))
        # The stock model at AutoGluon's defaults reading it through its own feature generator; the linear model
        # and the neural net read its form as it is.
        inside = fe_stage.stage(family, key_)
        assert models == {fe_stage.FORMED.get(key, key): [{**m, arms.FEATURE_STAGE_KEY: inside} for m in each]
                          for key, each in hyperparameters("autogluon", ROSTERS[family], 3).items()}
        assert set(models) == ({fe_stage.FormedLinearModel} if family == "linear" else {fe_stage.FormedNeuralNet}
                               if family == "neural_net" else set(ROSTERS[family].autogluon))
        # parleml-fe's own seconds beside the model's; the fit, parleml-fe's then the model's.
        assert times == {"model_fit_s": times["model_fit_s"],
                         "fit_s": round(times["model_fit_s"] + 2.5, 1),
                         "model_predict_s": times["model_predict_s"], "predict_s": times["model_predict_s"],
                         "fe_fit_s": 2.5, "fe_transform_s": 0.25, "columns": {"mean": 200.2, "min": 199, "max": 201}}
    # On LightGBM: the Prep LightGBM's settings on the raw columns, with TabPrep (as shipped), with parleml-fe.
    settings = prep_lightgbm_settings(3)
    tuned = {"learning_rate", "num_leaves", "extra_trees", "lambda_l1", "lambda_l2", "ag_args_ensemble"}
    assert tuned <= set(settings) and arms.FEATURE_STAGE_KEY not in settings
    assert settings == {k: v for k, v in prep_lightgbm(3).items() if k != arms.FEATURE_STAGE_KEY}
    fitted_ahead = len(ahead)
    raw_models, raw_times, _ = fitted("autogluon-prep-lightgbm-raw", "lightgbm")
    assert raw_models == {"GBM": [settings]} and "fe_fit_s" not in raw_times
    assert fitted("autogluon-prep-lightgbm", "lightgbm")[0] == {"GBM": [prep_lightgbm(3)]}
    assert len(ahead) == fitted_ahead                                    # no parleml-fe for the AutoGluon arms
    fe_models, fe_times, key_ = fitted("parleml-fe-prep-lightgbm", "lightgbm")
    # parleml-fe is told the Prep LightGBM's settings by its family name, the regularized LightGBM.
    assert ahead[-1][0] == "lightgbm_extra_trees" and ahead[-1][3] == {"seed": 3, "cpus": 2, "settings": None}
    assert compare_fe.fe_family("parleml-fe-prep-lightgbm", "lightgbm") == "lightgbm_extra_trees"
    assert fe_models == {"GBM": [{**settings, arms.FEATURE_STAGE_KEY: fe_stage.stage("lightgbm_extra_trees", key_)}]}
    assert fe_times["fe_fit_s"] == 2.5
    # The parleml-fe arms' stage carries parleml-fe alone, none of TabPrep's generators.
    for models in (seen[0][0], seen[-1][0]):
        for each in models.values():
            for model in each:
                assert [g for g, _ in model[arms.FEATURE_STAGE_KEY]["feature_generators"]] == [
                    fe_stage.FeatureEngineerStage]
    for arm in compare_fe.PREP_SETTINGS_ARMS:
        with pytest.raises(ValueError, match=f"no arm '{arm}' on catboost"):
            compare_fe.fit_and_predict(arm, "catboost", split, path=tmp_path, seed=0, cpus=1, time_limit=60)
    with pytest.raises(ValueError, match="no arm 'parleml'"):
        compare_fe.fit_and_predict("parleml", "lightgbm", split, path=tmp_path, seed=0, cpus=1, time_limit=60)
    with pytest.raises(ValueError, match="reads parleml-fe fitted ahead"):
        compare_fe.arm_models("parleml-fe", "lightgbm", split, seed=0)


def test_parleml_fes_seconds_are_its_one_fit_and_the_fold_models_mean_transform(
        monkeypatch: pytest.MonkeyPatch) -> None:
    fe_stage = pytest.importorskip("fe_stage")
    rows, y, metadata, raw = _autogluon_rows()
    key, calls = _fake_ahead(monkeypatch, fe_stage, raw, lambda X: X[["x", "z"]], fit_s=3.04)
    children = []
    for k in range(3):
        stage = fe_stage.FeatureEngineerStage(family="lightgbm", ahead=key, target_type="binary", verbosity=0)
        stage.fit_transform(rows, y, feature_metadata_in=metadata, is_train=True)
        stage.fold = k
        # The model's own preprocessing ahead of its feature generators (LightGBM renames columns; here none).
        children.append(types.SimpleNamespace(name=f"S1F{k + 1}", _model_specific_feature_generators=stage,
                                              preprocess=lambda X, preprocess_stateful: X))

    class Bag:
        def __init__(self) -> None:
            self.models = [c.name for c in children]

        def load_child(self, name: str) -> types.SimpleNamespace:
            return next(c for c in children if c.name == name)

    predictor = types.SimpleNamespace(_trainer=types.SimpleNamespace(load_model=lambda name: Bag()),
                                      transform_features=lambda X: rows.loc[X.index])
    calls.clear()
    times = fe_stage.fold_times(predictor, "LightGBM_BAG_L1", raw.iloc[:5])
    # parleml-fe's one fit; each fold model transforms the test rows with its own fold's part.
    assert times["fe_fit_s"] == 3.0 and times["fe_transform_s"] >= 0.0
    assert calls == [("transform", k, [0, 1, 2, 3, 4]) for k in range(3)]
    children[1]._model_specific_feature_generators = None
    with pytest.raises(ValueError, match="fold model S1F2 ran no parleml-fe"):
        fe_stage.fold_times(predictor, "LightGBM_BAG_L1", raw.iloc[:5])
    # A bag refitted into one model on all training rows (a model's own refit_folds, as TabPFN's) reads the parts
    # fitted on all of them; a fold model among others never does.
    refit = children[0]._model_specific_feature_generators
    refit.fold, refit.all_rows = -1, True
    children[:] = [children[0]]
    assert fe_stage.fold_times(predictor, "LightGBM_BAG_L1", raw.iloc[:5])["fe_fit_s"] == 3.0
    children.append(types.SimpleNamespace(name="S1F2", _model_specific_feature_generators=refit,
                                          preprocess=lambda X, preprocess_stateful: X))
    with pytest.raises(ValueError, match="S1F1 read the parts fitted on all training rows"):
        fe_stage.fold_times(predictor, "LightGBM_BAG_L1", raw.iloc[:5])
    refit.all_rows = False
    children[:] = [children[0]]
    with pytest.raises(ValueError, match="S1F1 read the parts fitted on all training rows"):
        fe_stage.fold_times(predictor, "LightGBM_BAG_L1", raw.iloc[:5])


def _fe_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *options: str) -> tuple[Path, list[str]]:
    """A mini suite of one dataset, run by ``compare_fe.main`` on fold 0 with fake fits."""
    suite = tmp_path / "mini.json"
    suite.write_text(json.dumps({"name": "mini", "datasets": [ENTRY]}), encoding="utf-8")
    fits: list[str] = []

    def fit_and_predict(arm: str, family: str, split: Split, **kwargs: object) -> tuple[np.ndarray, dict]:
        fits.append(f"{family} {arm}")
        if arm == "autogluon-prep" and family == "xgboost":
            raise ValueError("the model could not train")
        extra = {"fe_fit_s": 1.0, "fe_transform_s": 0.5} if arm in compare_fe.FE_ARMS else {}
        return np.linspace(0, 1, len(split.test_idx)), {"fit_s": 2.0, "predict_s": 0.5,
                                                         "columns": {"mean": 4.0, "min": 4, "max": 4}, **extra}

    monkeypatch.setattr(compare_fe, "HERE", tmp_path)
    monkeypatch.setattr(recording, "FITS", tmp_path / ".fits")
    monkeypatch.setattr(compare_fe, "require", lambda *args: None)
    monkeypatch.setattr(compare_fe, "fe_environment", lambda: FE_ENV)
    monkeypatch.setattr(compare_fe, "load", lambda entry, fold, cache, repeat: _split())
    monkeypatch.setattr(compare_fe, "fit_and_predict", fit_and_predict)
    assert compare_fe.main(["--suite", str(suite), "--folds", "0", "--cache", str(tmp_path), *options]) == 0
    return tmp_path / "results" / "mini-fe.jsonl", fits


def test_a_comparison_run_records_every_family_and_arm_once_and_resumes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out, fits = _fe_run(tmp_path, monkeypatch)
    assert fits == [f"{family} {arm}" for family in compare_fe.DEFAULT_FAMILIES
                    for arm in compare_fe.FAMILY_ARMS[family]]
    assert "lightgbm autogluon-prep-lightgbm" in fits and "lightgbm parleml-fe-prep-lightgbm" in fits
    assert "xgboost autogluon-prep-lightgbm-raw" not in fits and len(fits) == 6 + 6 * 3
    assert fits[-3:] == ["neural_net autogluon", "neural_net autogluon-prep", "neural_net parleml-fe"]
    assert not any(f.startswith("tabpfn") for f in fits)                           # the reference when named only
    written = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [(r["roster"], r["arm"]) for r in written] == [(f.split()[0], f.split()[1]) for f in fits]
    failed = next(r for r in written if r["roster"] == "xgboost" and r["arm"] == "autogluon-prep")
    assert failed["error"] == "ValueError" and "score" not in failed
    log = tmp_path / ".fits" / "mini-fe" / "toy-fold0-xgboost-autogluon-prep.log"
    assert "the model could not train" in log.read_text(encoding="utf-8")
    assert all(r["harness"] == HARNESS_VERSION and r["parleml_fe_code"] == "fe1" for r in written)
    assert all(r["revision"] == ENTRY["revision"] and r["table_sha256"] == "t" * 64 for r in written)
    # Written with the first record: the packages requirements-fe.txt reaches.
    pinned = (tmp_path / "results" / "mini-fe.constraints.txt").read_text(encoding="utf-8").splitlines()
    assert pinned == recording.constraints(recording.REQUIREMENTS_FE)
    # A relaunch fits nothing again; with --retry-failed, the failed fit alone.
    assert _fe_run(tmp_path, monkeypatch)[1] == []
    assert _fe_run(tmp_path, monkeypatch, "--retry-failed")[1] == ["xgboost autogluon-prep"]


def test_a_variant_fits_only_its_arm_into_its_own_file_keyed_by_its_settings(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """parleml-fe with some settings changed, on the stock model only, into results/<suite>-fe-<variant>.jsonl; its
    records name the variant and its settings, whose digest keys its fits; a setting the installed parleml-fe does not
    have stops the run before any fit, named."""
    pytest.importorskip("parleml_fe")
    variants = tmp_path / "v.json"
    variants.write_text(json.dumps({"variants": {
        "fewer": {"interactions.max_crosses": 2}, "more": {"interactions.max_crosses": 3},
        "unknown": {"interactions.no_such_setting": 1}, "refused": {"interactions.max_crosses": -1}}}),
        encoding="utf-8")
    options = ("--families", "lightgbm,xgboost", "--variant-file", str(variants))
    _, fits = _fe_run(tmp_path, monkeypatch, *options, "--variant", "fewer")
    assert fits == ["lightgbm parleml-fe-variant", "xgboost parleml-fe-variant"]
    out = tmp_path / "results" / "mini-fe-fewer.jsonl"
    written = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert {r["variant"] for r in written} == {"fewer"} and not (tmp_path / "results" / "mini-fe.jsonl").exists()
    assert written[0]["fe_settings"] == {"interactions.max_crosses": 2}
    assert _fe_run(tmp_path, monkeypatch, *options, "--variant", "fewer")[1] == []         # resumed
    # Other settings are other fits, even written to the same file.
    other = {**written[0], "fe_settings_sha256": compare_fe.read_variant(variants, "more")["fe_settings_sha256"]}
    assert recording.key(other) != recording.key(written[0])
    assert recording.key({**written[0], "arm": "parleml-fe"}) != recording.key(written[0])
    with pytest.raises(SystemExit, match=r"has no setting interactions\.no_such_setting"):
        _fe_run(tmp_path, monkeypatch, *options, "--variant", "unknown")
    with pytest.raises(SystemExit, match="parleml-fe refuses the variant's settings"):
        _fe_run(tmp_path, monkeypatch, *options, "--variant", "refused")
    with pytest.raises(SystemExit, match="has no variant 'none'; its variants: fewer, more"):
        _fe_run(tmp_path, monkeypatch, *options, "--variant", "none")
    with pytest.raises(SystemExit):
        compare_fe._arguments(["--variant", "fewer"])                    # without its file
    assert compare_fe.VARIANT_ARM not in compare_fe.ARMS and compare_fe.VARIANT_ARM not in compare_fe.arms_of("tabpfn")


def test_the_report_gives_each_variant_against_the_defaults_and_the_raw_columns() -> None:
    variant = {"variant": "fewer", "fe_settings": {"interactions.max_crosses": 2},
               "fe_settings_sha256": "abc"}
    # On a the variant's error is 0.5 (parleml-fe's 1, the raw columns' 2); on b 1, as parleml-fe's.
    mine = [{**_fe_record("parleml-fe", "a", 0.5), "arm": compare_fe.VARIANT_ARM, **variant},
            {**_fe_record("parleml-fe", "b", 1.0), "arm": compare_fe.VARIANT_ARM, **variant}]
    records = fe_report.comparison_records([*_two_datasets(), *mine])
    text = fe_report.variants_markdown([r for r in records if r["arm"] != compare_fe.VARIANT_ARM], records)
    assert text.startswith("### Settings fewer against the defaults: LightGBM\n\nparleml-fe with "
                           "`interactions.max_crosses = 2`; every other setting at its default.")
    assert "**fewer against parleml-fe at its defaults:** 1 win, 1 tie, 0 losses over 2 datasets; lift over all " \
        "datasets +29.29%" in text
    assert "**fewer against the raw columns:** 1 win, 1 tie, 0 losses over 2 datasets; lift over all datasets " \
        "+50.00%" in text
    assert "different builds" not in text
    assert fe_report.variants_markdown(_two_datasets(), _two_datasets()) == ""
    # A variant fitted with another build of parleml-fe than the defaults it is set against: the table says so.
    other = fe_report.comparison_records([*_two_datasets(), *({**r, "parleml_fe_code": "fe2"} for r in mine)])
    text = fe_report.variants_markdown([r for r in other if r["arm"] != compare_fe.VARIANT_ARM], other)
    assert "The two ran on different builds of parleml-fe (code fe2 against fe1 at the defaults)" in text


def test_a_relaunch_with_other_settings_or_versions_is_refused_before_any_fit(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out, _ = _fe_run(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match=r"mini-fe\.jsonl holds autogluon fits of another run, which differs in seed: "
                                         r"write this run to another file \(--out\)"):
        _fe_run(tmp_path, monkeypatch, "--seed", "1")
    newer = {**FE_ENV, "versions": {**FE_ENV["versions"], "lightgbm": "4.7.1"}}
    fe = recording.REQUIREMENTS_FE
    with pytest.raises(SystemExit, match="differs in versions"):
        recording.check_same_run(out, ["autogluon"], {"seed": 0, "time_limit": 14400, "cpus": run.DEFAULT_CPUS},
                                 newer, fe)
    # Another arm, or the same run, goes on.
    recording.check_same_run(out, ["parleml"], {"seed": 1, "time_limit": 60, "cpus": 1}, newer, fe)
    recording.check_same_run(out, ["autogluon"], {"seed": 0, "time_limit": 14400, "cpus": run.DEFAULT_CPUS}, FE_ENV,
                             fe)
    # The environment that started the file pins the packages requirements-fe.txt reaches: another one is refused,
    # naming the comparison's requirements.
    pinned = out.with_name("mini-fe.constraints.txt")
    pinned.write_text(pinned.read_text(encoding="utf-8").replace("numpy==", "numpy==0.0.0+"), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"the environment differs from the one that started mini-fe\.jsonl \(numpy.*"
                                         r"pip install -r requirements-fe\.txt -c mini-fe\.constraints\.txt"):
        recording.check_same_run(out, ["autogluon"], {"seed": 0, "time_limit": 14400, "cpus": run.DEFAULT_CPUS},
                                 FE_ENV, fe)


def test_a_wrong_argument_writes_nothing_and_a_second_run_on_the_same_file_stops(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recording, "FITS", tmp_path / ".fits")
    suite = tmp_path / "mini.json"
    suite.write_text(json.dumps({"name": "mini", "datasets": [ENTRY]}), encoding="utf-8")
    out = tmp_path / "out.jsonl"
    for main in (run.main, compare_fe.main):
        with pytest.raises(SystemExit, match="not in the suite: helox"):
            main(["--suite", str(suite), "--datasets", "helox", "--out", str(out)])
    assert list(tmp_path.iterdir()) == [suite]
    with (recording.exclusive(out), pytest.raises(SystemExit, match=r"another run is writing out\.jsonl"),
          recording.exclusive(out)):
        pass
    with recording.exclusive(out):                      # released when the first run ends
        pass
    # The parts of one driver's run write the same file at once; two runs of one part still stop each other.
    with (recording.exclusive(out, "lightgbm-a"), recording.exclusive(out, "lightgbm-b"),
          pytest.raises(SystemExit, match=r"another run is writing out\.jsonl"),
          recording.exclusive(out, "lightgbm-a")):
        pass
    # A part and a run of the whole file keep each other out, whichever came first.
    monkeypatch.setattr(recording, "PART_WAIT_S", 0)
    with (recording.exclusive(out, "lightgbm-a"), pytest.raises(SystemExit, match="another run is writing"),
          recording.exclusive(out)):
        pass
    with (recording.exclusive(out), pytest.raises(SystemExit, match="another run is writing"),
          recording.exclusive(out, "lightgbm-a")):
        pass
    with recording.exclusive(out), recording.exclusive(out.with_name("other.jsonl"), "lightgbm-a"):
        pass                                            # another file's parts are no concern of this file's run
    # A part removes nothing of the fit folder (the other parts train there); a run of the whole file clears it.
    left = recording.FITS / out.stem / "a-fit-of-another-part"
    left.mkdir(parents=True)
    assert recording.work_folder(out, "lightgbm-a") == left.parent and left.exists()
    assert recording.work_folder(out) == left.parent and not left.exists()


def test_the_autogluon_arms_of_the_comparison_run_alone_where_no_parleml_is_installed(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(arms, "installed", {"autogluon.tabular": AUTOGLUON_VERSION}.get)
    require(["autogluon", "autogluon-prep"])                                         # no parleml-fe asked for
    _, fits = _fe_run(tmp_path, monkeypatch, "--arms", "autogluon,autogluon-prep")
    assert fits == [f"{family} {arm}" for family in compare_fe.DEFAULT_FAMILIES
                    for arm in ("autogluon", "autogluon-prep")]


def test_the_comparison_needs_parleml_fe_before_any_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*args: object) -> None:
        raise SystemExit("parleml-fe is not installed.")

    monkeypatch.setattr(compare_fe, "require", missing)
    monkeypatch.setattr(compare_fe, "fit_and_predict", lambda *a, **k: pytest.fail("fitted"))
    suite = tmp_path / "mini.json"
    suite.write_text(json.dumps({"name": "mini", "datasets": [ENTRY]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="parleml-fe is not installed"):
        compare_fe.main(["--suite", str(suite), "--out", str(tmp_path / "out.jsonl")])
    assert not (tmp_path / "out.jsonl").exists()


def _fe_record(arm: str, dataset: str, rmse: float | None, roster: str = "lightgbm", fold: int = 0,
               **extra: object) -> dict:
    """A comparison record whose RMSE is ``rmse`` exactly (a failed fit for ``None``)."""
    y = np.zeros(50)
    # parleml-fe's prediction holds its transform of the test rows (0.5) and the model's predictions (1.0).
    times = ({"fe_fit_s": 3.0, "fe_transform_s": 0.5, "predict_s": 1.5} if arm in compare_fe.FE_ARMS else
             {"predict_s": 1.0})
    # The columns the model reads: the raw columns, TabPrep's (the Prep LightGBM's) and parleml-fe's output.
    low, mean, high = {"autogluon": (4, 4.0, 4), "autogluon-prep": (199, 200.2, 201), "parleml-fe": (12, 12.0, 12),
                       "autogluon-prep-lightgbm-raw": (4, 4.0, 4), "autogluon-prep-lightgbm": (180, 180.0, 180),
                       "parleml-fe-prep-lightgbm": (14, 14.0, 14)}[arm]
    record = {**_record(arm, fold, y, np.full(50, rmse or 0.0)), "dataset": dataset, "roster": roster,
              "rows_train": {"a": 80, "b": 100, "c": 120}[dataset], "parleml_fe_code": "fe1", **times,
              "columns": {"mean": mean, "min": low, "max": high},
              "failed_attempts": 0, **extra}
    if rmse is None:
        record = {k: v for k, v in record.items() if k not in ("score", "test_pred")} | {"error": "MemoryError"}
    return record


def _two_datasets(roster: str = "lightgbm") -> list[dict]:
    """On dataset a the raw columns' error is 2, TabPrep's 1.5 and parleml-fe's 1; on b the raw columns and parleml-fe
    both 1 and TabPrep failed."""
    return [_fe_record("autogluon", "a", 2.0, roster), _fe_record("autogluon-prep", "a", 1.5, roster),
            _fe_record("parleml-fe", "a", 1.0, roster, fit_s=20.0), _fe_record("autogluon", "b", 1.0, roster),
            _fe_record("autogluon-prep", "b", None, roster), _fe_record("parleml-fe", "b", 1.0, roster, fit_s=20.0)]


def test_every_published_table_states_its_licence_with_the_date_read_and_non_commercial_ones_say_so() -> None:
    """A reader checks reuse from the suite file: each table of the published suites names its licence and when it
    was read; a table for non-commercial use only carries ``"use": "non-commercial"``, which takes it out of the
    headlines given for any use."""
    import suite_sets

    for name in ("tabarena24", "roles5", "text5", "coords5", "business2"):
        suite = json.loads((recording.HERE / "suites" / f"{name}.json").read_text(encoding="utf-8"))
        for entry in suite["datasets"]:
            assert entry.get("source") == "synthetic" or re.search(r"read 20\d\d-\d\d-\d\d", entry["licence"]), \
                (name, entry["name"])
            assert entry.get("use") in (None, reporting.NON_COMMERCIAL), (name, entry["name"])
            assert ("use" in entry) == ("BY-NC" in entry["licence"]), (name, entry["name"])
    every = suite_sets.read_suite(recording.HERE / "suites" / "all36.json")["datasets"]
    assert sorted(e["name"] for e in every if e.get("use")) == [
        "data_scientist_salary", "imdb_genre_prediction", "miami_housing", "product_sentiment_machine_hack"]


def test_every_headline_is_given_again_without_the_tables_for_non_commercial_use() -> None:
    """A table whose licence allows non-commercial use only (``"use"`` of its entry, carried by its records) counts in
    every number, and each headline and row over all tables is given again without it."""
    records = [{**r, "use": "non-commercial"} if r["dataset"] == "b" else r for r in _two_datasets()]
    assert reporting.restricted(records) == ["b"] and reporting.restricted(_two_datasets()) == []
    text = fe_report.comparison_markdown(records)
    assert ("**parleml-fe against TabPrep FE, same LightGBM:** 2 wins, 0 ties, 0 losses over 2 datasets; lift over "
            "all datasets +33.33% over 1 of 2 datasets.") in text
    assert ("Without the 1 table whose licence allows non-commercial use only (b):\n\n**parleml-fe against TabPrep "
            "FE, same LightGBM:** 1 win, 0 ties, 0 losses over 1 dataset; lift over all datasets +33.33%") in text
    assert "non-commercial" not in fe_report.comparison_markdown(_two_datasets())
    grouped = fe_report.grouped_markdown(records, [{"title": "All", "datasets": ["a", "b"]}])
    assert "| All tables for any use, each once | 1 of 1 |" in grouped and "For any use: without" in grouped
    # The comparison of the products (run.py's records): the same, in its notes and its rows over all tables.
    y = np.linspace(0, 1, 50)
    limited = {"dataset": "toy2", "failed_attempts": 0, "use": "non-commercial"}
    products = [{**_record("autogluon", 0, y, y + 0.3), "failed_attempts": 0},
                {**_record("parleml", 0, y, y + 0.1), "failed_attempts": 0},
                {**_record("autogluon", 0, y, y + 0.1), **limited}, {**_record("parleml", 0, y, y + 0.3), **limited}]
    text = render(products, [{"title": "All", "datasets": ["toy", "toy2"]}])
    assert ("**ParleML vs AutoGluon, without the tables whose licence allows non-commercial use only (toy2):** "
            "1 dataset: 1 win, 0 ties, 0 losses") in text
    assert "| All tables for any use, each once | 1 of 1 | 1 dataset: 1 win" in text
    # The use is the suite entry's, on every record of its table.
    assert run.header({**ENTRY, "use": "non-commercial"}, 0, "lightgbm", "parleml", argparse.Namespace(
        repeat=0, seed=0, cpus=1, time_limit=60), ENV)["use"] == "non-commercial"
    assert "use" not in run.header(ENTRY, 0, "lightgbm", "parleml", argparse.Namespace(
        repeat=0, seed=0, cpus=1, time_limit=60), ENV)


def test_the_table_has_raw_tabprep_and_parleml_fe_rows_with_both_lifts_and_the_headline() -> None:
    text = fe_report.comparison_markdown(_two_datasets())
    # a: ranks 3 / 2 / 1; b: TabPrep failed, so raw and parleml-fe tie at 1.5 and TabPrep is 3. Over the raw columns:
    # on a TabPrep's error ratio is 0.75 and parleml-fe's 0.5, wins; on b TabPrep's failure is a loss and parleml-fe
    # ties at a ratio of 1. Over TabPrep: parleml-fe's ratio is 2/3 on a (a win) and TabPrep's failure on b is a win;
    # the raw columns' ratio is 4/3 on a (a loss), and a win on b. A failed fit has no ratio: the lift over TabPrep
    # reads a alone, and says so. One ratio has no interval over datasets; parleml-fe's 0.5 and 1 over the raw
    # columns have a geometric mean of 0.707 (+29.29%) and resample to 0.5, 0.707 and 1, so its interval is 0 to 50.
    assert ("### LightGBM\n\n**parleml-fe against TabPrep FE, same LightGBM:** 2 wins, 0 ties, 0 losses over 2 "
            "datasets; lift over all datasets +33.33% over 1 of 2 datasets.\n\n**parleml-fe with Prep LightGBM "
            "settings against AutoGluon Prep LightGBM as shipped:** not run.\n\n2 datasets, fold 0.\n\n| Arm | "
            "Mean rank | Lift over raw columns | Lift over TabPrep FE | Lift over Prep LightGBM settings on raw "
            "columns | Lift over AutoGluon Prep LightGBM as shipped | Columns | Fit + predict (s) | Predict (s) | "
            "Feature engineering (s) |") in text
    # The columns the model reads (TabPrep's fit failed on b: the median of the one on a); the time from the training
    # rows to the test rows' predictions: the fit and the prediction (10 + 1; 20 + 1.5); then the prediction alone.
    assert ("| Raw columns | 2.25 | reference | -33.33% over 1 of 2 datasets (1 W / 0 T / 1 L) | – | – | 4 | 11.0 | "
            "1.00 | – |") in text
    assert ("| TabPrep FE, same LightGBM | 2.50 | +25.00% over 1 of 2 datasets (1 W / 0 T / 1 L) | reference | – | "
            "– | 200 | 11.0 | 1.00 | – |") in text
    assert ("| parleml-fe | 1.25 | +29.29% [+0.00, +50.00] (1 W / 1 T / 0 L) | +33.33% over 1 of 2 datasets "
            "(2 W / 0 T / 0 L) | – | – | 12 | 21.5 | 1.50 | 3.5 |") in text
    for title in ("Prep LightGBM settings on raw columns", "AutoGluon Prep LightGBM as shipped",
                  "parleml-fe with Prep LightGBM settings"):
        assert f"| {title} | not run | – | – | – | – | – | – | – | – |" in text
    # The rows in order: the stock model's three, then the three with the Prep LightGBM's settings.
    assert (text.index("| Raw columns |") < text.index("| TabPrep FE, same") < text.index("| parleml-fe |")
            < text.index("| Prep LightGBM settings on raw columns |") < text.index("| AutoGluon Prep LightGBM as")
            < text.index("| parleml-fe with Prep LightGBM settings |"))
    assert "rank among the arms run" in text
    # The caveat: the verdicts hold the fitted models fixed.
    assert "does not include the noise of refitting with another seed" in text and "can be chance" in text
    assert "- parleml-fe: seed 0" in text and "parleml-fe code fe1" in text           # what made the numbers
    # Each dataset's scores and each parleml-fe arm's lifts over the other arms of its model, so a reader sees which
    # datasets carry the mean.
    assert ("| Dataset | Task | Metric | Raw columns | TabPrep FE, same LightGBM | parleml-fe | Prep LightGBM settings "
            "on raw columns | AutoGluon Prep LightGBM as shipped | parleml-fe with Prep LightGBM settings | parleml-fe "
            "over raw columns | parleml-fe over TabPrep FE | parleml-fe with Prep LightGBM settings over Prep "
            "LightGBM settings on raw columns | parleml-fe with Prep LightGBM settings over AutoGluon Prep LightGBM "
            "as shipped |") in text
    assert ("| a | regression | rmse | 2.0000 | 1.5000 | 1.0000 | – | – | – | +50.00% [+50.00, +50.00] win | "
            "+33.33% [+33.33, +33.33] win | – | – |") in text
    assert ("| b | regression | rmse | 1.0000 | failed | 1.0000 | – | – | – | +0.00% [+0.00, +0.00] tie | "
            "TabPrep FE failed (win) | – | – |") in text
    # Scores, times and column counts only: no column of a dataset.
    assert "column" not in text.lower().replace("columns", "")


def test_the_lightgbm_table_shows_parleml_fe_against_tabprep_on_the_stock_and_the_prep_lightgbm_settings() -> None:
    """parleml-fe against TabPrep twice, each inside the identical LightGBM: the stock one, and the Prep LightGBM's
    settings, where TabPrep's arm is AutoGluon's Prep LightGBM as it ships; the raw columns at both settings."""
    records = [*_two_datasets(), _fe_record("autogluon-prep-lightgbm", "a", 1.25),
               _fe_record("autogluon-prep-lightgbm", "b", 0.5), _fe_record("autogluon-prep-lightgbm-raw", "a", 2.0),
               _fe_record("autogluon-prep-lightgbm-raw", "b", 1.0),
               _fe_record("parleml-fe-prep-lightgbm", "a", 1.0, fit_s=20.0),
               _fe_record("parleml-fe-prep-lightgbm", "b", 1.0, fit_s=20.0)]
    text = fe_report.comparison_markdown(records)
    # parleml-fe with those settings over the Prep LightGBM as shipped: error ratios 0.8 on a (a win) and 2 on b (a
    # loss), geometric mean 1.265; over the same settings on the raw columns: 0.5 and 1, as the stock parleml-fe's.
    assert ("**parleml-fe against TabPrep FE, same LightGBM:** 2 wins, 0 ties, 0 losses over 2 datasets; lift over all "
            "datasets +33.33% over 1 of 2 datasets.\n\n**parleml-fe with Prep LightGBM settings against AutoGluon "
            "Prep LightGBM as shipped:** 1 win, 0 ties, 1 loss over 2 datasets; lift over all datasets -26.49% "
            "[-100.00, +20.00].") in text
    # a: errors 2 / 1.5 / 1 / 2 / 1.25 / 1 rank 5.5 / 4 / 1.5 / 5.5 / 3 / 1.5; b: 1 / failed / 1 / 1 / 0.5 / 1 rank
    # 3.5 / 6 / 3.5 / 3.5 / 1 / 3.5: parleml-fe with the Prep LightGBM's settings has a mean rank of 2.5.
    assert ("| parleml-fe with Prep LightGBM settings | 2.50 | +29.29% [+0.00, +50.00] (1 W / 1 T / 0 L) | "
            "+33.33% over 1 of 2 datasets (2 W / 0 T / 0 L) | +29.29% [+0.00, +50.00] (1 W / 1 T / 0 L) | "
            "-26.49% [-100.00, +20.00] (1 W / 0 T / 1 L) | 14 | 21.5 | 1.50 | 3.5 |") in text
    assert ("| a | regression | rmse | 2.0000 | 1.5000 | 1.0000 | 2.0000 | 1.2500 | 1.0000 | +50.00% [+50.00, +50.00] "
            "win | +33.33% [+33.33, +33.33] win | +50.00% [+50.00, +50.00] win | +20.00% [+20.00, +20.00] win "
            "|") in text
    assert ("| b | regression | rmse | 1.0000 | failed | 1.0000 | 1.0000 | 0.5000 | 1.0000 | +0.00% [+0.00, +0.00] tie "
            "| TabPrep FE failed (win) | +0.00% [+0.00, +0.00] tie | -100.00% [-100.00, -100.00] loss |") in text
    # The other families have neither the row nor the column.
    xgboost = fe_report.comparison_markdown([*_two_datasets("xgboost")])
    assert "Prep LightGBM" not in xgboost.split(fe_report.NOTE)[0]
    assert "**parleml-fe against TabPrep FE, same XGBoost:**" in xgboost


def test_the_table_has_one_section_per_family_in_order_and_as_csv() -> None:
    records = [*_two_datasets("catboost"), *_two_datasets("lightgbm"), *_two_datasets("xgboost")]
    text = fe_report.comparison_markdown(records)
    assert text.index("### LightGBM") < text.index("### XGBoost") < text.index("### CatBoost")
    lines = list(csv.DictReader(io.StringIO(fe_report.comparison_csv(records))))
    assert len(lines) == 12 and tuple(lines[0]) == fe_report.CSV_FIELDS
    fe = next(x for x in lines if x["family"] == "xgboost" and x["arm"] == "parleml-fe")
    assert fe == {"family": "xgboost", "arm": "parleml-fe", "status": "measured", "datasets": "2", "mean_rank": "1.25",
                  "raw_lift_pct": "29.289322", "raw_lift_low_pct": "0.0", "raw_lift_high_pct": "50.0",
                  "raw_lifted": "2", "raw_wins": "1", "raw_ties": "1", "raw_losses": "0",
                  "tabprep_lift_pct": "33.333333", "tabprep_lift_low_pct": "", "tabprep_lift_high_pct": "",
                  "tabprep_lifted": "1", "tabprep_wins": "2", "tabprep_ties": "0", "tabprep_losses": "0",
                  **{f"{prefix}_{f}": "" for prefix in ("prep_lightgbm_raw", "prep_lightgbm")
                     for f in ("lift_pct", "lift_low_pct", "lift_high_pct", "lifted", "wins", "ties", "losses")},
                  "median_columns": "12.0", "median_fit_predict_s": "21.5", "median_predict_s": "1.5",
                  "median_feature_engineering_s": "3.5",
                  # the dataset-splits read, and the median of the datasets' lifts beside each mean
                  "fits": "2", "raw_lift_median_pct": "29.289322", "tabprep_lift_median_pct": "33.333333",
                  "prep_lightgbm_raw_lift_median_pct": "", "prep_lightgbm_lift_median_pct": ""}
    raw = next(x for x in lines if x["family"] == "lightgbm" and x["arm"] == "autogluon")
    assert raw["raw_lift_pct"] == raw["raw_wins"] == "" and raw["tabprep_losses"] == "1"
    for arm in compare_fe.PREP_SETTINGS_ARMS:
        (line,) = [x for x in lines if x["arm"] == arm]
        assert line["family"] == "lightgbm" and line["status"] == "not run"


def test_the_table_reads_the_datasets_and_folds_every_arm_ran_and_says_which_arm_did_not_run() -> None:
    records = _two_datasets()
    records += [_fe_record("autogluon", "c", 1.0)]                                    # only the raw columns ran c
    # Fold 1 of a: every arm failed, so it is left out; fold 2 of a: parleml-fe has no record, so it is not read.
    records += [_fe_record(arm, "a", None, fold=1) for arm in ("autogluon", "autogluon-prep", "parleml-fe")]
    records += [_fe_record(arm, "a", 9.0, fold=2) for arm in ("autogluon", "autogluon-prep")]
    text = fe_report.comparison_markdown(records)
    assert "2 datasets, fold 0. Left out, as not every arm ran on them: c." in text
    assert "| parleml-fe | 1.25 |" in text
    # Before parleml-fe runs, its row and the headline say so.
    waiting = fe_report.comparison_markdown([r for r in _two_datasets() if r["arm"] != "parleml-fe"])
    assert "**parleml-fe against TabPrep FE, same LightGBM:** not run." in waiting
    assert "| parleml-fe | not run | – | – | – | – | – | – | – | – |" in waiting
    assert "| a | regression | rmse | 2.0000 | 1.5000 | – | – | – | – | – | – | – | – |" in waiting
    # Splits of another repeat are named by it.
    other = [{**r, "repeat": 1} for r in _two_datasets()]
    assert "2 datasets, repeat 0 fold 0; repeat 1 fold 0." in fe_report.comparison_markdown([*_two_datasets(), *other])


def test_the_table_fills_a_documents_marked_place_and_keeps_its_line_endings(tmp_path: Path) -> None:
    doc = tmp_path / "README.md"
    doc.write_bytes(f"# fe\r\n\r\n{fe_report.BEGIN}\r\nTo be filled.\r\n{fe_report.END}\r\n\r\nAfter.\r\n".encode())
    fe_report.fill(doc, "### LightGBM\n\n| a |")
    filled = doc.read_bytes().decode()
    assert filled == (f"# fe\r\n\r\n{fe_report.BEGIN}\r\n\r\n### LightGBM\r\n\r\n| a |\r\n\r\n{fe_report.END}\r\n\r\n"
                      f"After.\r\n")
    fe_report.fill(doc, "### LightGBM\n\n| a |")
    assert doc.read_bytes().decode() == filled                                       # filling again changes nothing
    for broken in (f"{fe_report.BEGIN}\n", f"{fe_report.END}\n{fe_report.BEGIN}\n",
                   f"{fe_report.BEGIN}\n{fe_report.BEGIN}\n{fe_report.END}\n"):
        doc.write_text(broken, encoding="utf-8")
        with pytest.raises(SystemExit, match="the comparison's place is marked by one line"):
            fe_report.fill(doc, "x")


def test_a_comparison_run_reports_prints_writes_csv_and_fills_the_documents(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    out, _ = _fe_run(tmp_path, monkeypatch)
    capsys.readouterr()
    doc, table = tmp_path / "comparison.md", tmp_path / "comparison.csv"
    doc.write_text(f"# Compared\n\n{fe_report.BEGIN}\n{fe_report.END}\n", encoding="utf-8")
    assert fe_report.main([str(out), "--csv", str(table), "--fill", str(doc)]) == 0
    printed, filled = capsys.readouterr().out, doc.read_text(encoding="utf-8")
    assert filled.count("**parleml-fe against TabPrep FE, same ") == 7 and filled.endswith(f"{fe_report.END}\n")
    assert filled.count("**parleml-fe with Prep LightGBM settings against AutoGluon Prep LightGBM as shipped:**") == 1
    assert "Failed fits: toy fold 0 xgboost TabPrep FE (ValueError)." in printed and "Failed fits" not in filled
    assert table.read_text(encoding="utf-8").count("\n") == 1 + 6 + 6 * 3


def test_each_report_refuses_the_other_comparisons_results_and_mixed_environments() -> None:
    y = np.zeros(50)
    with pytest.raises(SystemExit, match=r"fe_report\.py reads compare_fe\.py's results; these hold the arm\(s\) "
                                         "parleml"):
        fe_report.comparison_records([{**_record("parleml", 0, y, y), "failed_attempts": 0}])
    with pytest.raises(SystemExit, match=r"the arm\(s\) parleml-fe \(the comparison of parleml-fe with TabPrep"):
        render(_two_datasets())
    raw = _fe_record("autogluon", "a", 1.0)
    other = _fe_record("parleml-fe", "a", 1.0, versions={**ENV["versions"], "numpy": "2.3.5"})
    with pytest.raises(SystemExit, match="the records differ in numpy, which the models of every arm train with"):
        fe_report.comparison_records([raw, other])
    # parleml-fe's code is its own arm's, not a difference of environment.
    assert len(fe_report.comparison_records([raw, {**raw, "arm": "parleml-fe", "parleml_fe_code": "fe2",
                                                   "fe_fit_s": 1.0, "fe_transform_s": 1.0}])) == 2


def test_the_autogluon_arms_fitted_without_parleml_combine_with_a_parleml_fe_arm_fitted_elsewhere() -> None:
    """The AutoGluon arms' records from an environment without ParleML (or before a parleml-fe upgrade) and the
    parleml-fe arm's from another: one table, as long as the libraries the stock models train with match."""
    shared = {"autogluon.tabular": "1.6.3", "lightgbm": "4.6.0", "xgboost": "3.1.0", "catboost": "1.2.8",
              "numpy": "2.3.4", "pandas": "2.3.3", "scikit-learn": "1.7.2"}
    shared["torch"] = "2.10.0"
    alone = {**shared, "parleml-ml4": None, "parleml-fe": None}
    beside = {**shared, "parleml-ml4": "0.8.2", "parleml-fe": "0.8.2"}
    records = [{**r, "versions": beside if r["arm"] == "parleml-fe" else alone,
                "machine": {**r["machine"], "image": "sha256:1" if r["arm"] == "parleml-fe" else None}}
               for r in _two_datasets()]
    text = fe_report.comparison_markdown(fe_report.comparison_records(records))
    assert "**parleml-fe against TabPrep FE, same LightGBM:** 2 wins" in text
    # Each arm's run names the ParleML packages it runs, and no other.
    raw_run = next(line for line in text.splitlines() if line.startswith("- Raw columns:"))
    fe_run = next(line for line in text.splitlines() if line.startswith("- parleml-fe:"))
    assert "parleml" not in raw_run and "parleml-fe 0.8.2" in fe_run and "parleml-ml4" not in fe_run
    # A library the stock models train with must match: another scikit-learn is refused.
    newer = [{**r, "versions": {**r["versions"], "scikit-learn": "1.8.0"}} if r["arm"] == "parleml-fe" else r
             for r in records]
    with pytest.raises(SystemExit, match=r"differ in scikit-learn, which the models of every arm train with: fit "
                                         r"every arm with the same autogluon\.tabular, lightgbm"):
        fe_report.comparison_records(newer)
    # PyTorch among the neural net's records alone, the one family that trains with it.
    without =[{**r, "versions": {**r["versions"], "torch": None}} if r["arm"] == "parleml-fe" else r for r in records]
    assert len(fe_report.comparison_records(without)) == len(without)
    neural = [{**r, "roster": "neural_net"} for r in without]
    with pytest.raises(SystemExit, match=r"differ in torch, which the models of every arm train with: fit every arm "
                                         r"with the same autogluon\.tabular, lightgbm, xgboost, catboost, torch"):
        fe_report.comparison_records(neural)


def test_the_lift_over_datasets_has_the_bootstrap_interval_of_the_datasets() -> None:
    values = [-0.1, -0.2, 0.05, -0.5]
    rng = np.random.default_rng(0)
    means = [np.mean(rng.choice(values, size=len(values))) for _ in range(reporting.DATASET_RESAMPLES)]
    lifts = 100 * (1 - np.exp(means))
    assert reporting.overall_interval(values) == pytest.approx(tuple(np.percentile(lifts, [2.5, 97.5])))
    assert reporting.overall_interval([0.1]) is None and reporting.overall_interval([]) is None
    lo, hi = reporting.overall_interval(values) or (0.0, 0.0)
    assert lo < (reporting.overall_lift(values) or 0.0) < hi


def _form(X: pd.DataFrame) -> pd.DataFrame:
    """A finished form of the rows of :func:`_autogluon_rows`, as parleml-fe gives the linear family: numbers only."""
    return pd.DataFrame({"x": X["x"].to_numpy(dtype=float), "member": X["member"].to_numpy(dtype=float),
                         "city=a": (X["city"].astype(str) == "a").to_numpy(dtype=float)}, index=X.index)


def test_the_formed_linear_model_fits_and_predicts_on_parleml_fes_output_as_it_is(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """In the parleml-fe arm the linear model's solver reads exactly what the stage made, at training and at
    prediction: AutoGluon hands the stage's output to the model's ``_preprocess``, which passes it on unchanged."""
    fe_stage = pytest.importorskip("fe_stage")
    matrices: list = []

    class Recorded(fe_stage.FormedLinearModel):
        def _preprocess(self, X: pd.DataFrame, is_train: bool = False, **kwargs: object) -> np.ndarray:
            out = super()._preprocess(X, is_train=is_train, **kwargs)
            matrices.append((is_train, out))
            return out

    rows, y, _, _ = _autogluon_rows(60)
    key_, _ = _fake_ahead(monkeypatch, fe_stage, rows, _form)      # the form of the rows as the test sees them
    fit, held = rows.index[15:], rows.index[:15]
    params = {arms.FEATURE_STAGE_KEY: fe_stage.stage("linear", key_)}
    model = Recorded(path=str(tmp_path), name="LR", problem_type="binary", hyperparameters=params)
    model.fit(X=rows.loc[fit], y=y.loc[fit])
    trained = [m for is_train, m in matrices if is_train]
    assert trained and np.array_equal(trained[-1], _form(rows.loc[fit]).to_numpy(dtype=np.float64))
    assert model.model.coef_.shape == (1, 3)
    assert np.array_equal(model.preprocess(rows.loc[held]), _form(rows.loc[held]).to_numpy(dtype=np.float64))
    assert model.predict_proba(rows.loc[held]).shape == (15,)
    # AutoGluon's stock linear model prepares the same rows again: it scales the 0/1 columns too.
    from autogluon.tabular.models import LinearModel

    stock = LinearModel(path=str(tmp_path), name="LRstock", problem_type="binary", hyperparameters=params)
    stock.fit(X=rows.loc[fit], y=y.loc[fit])
    restaged = stock.preprocess(rows.loc[held])
    assert restaged.shape == (15, 3) and not np.allclose(restaged, _form(rows.loc[held]).to_numpy(dtype=np.float64))


def test_the_formed_neural_net_passes_every_column_of_parleml_fes_output_through(tmp_path: Path) -> None:
    """The neural net puts every column in the group AutoGluon passes through untouched, so the network reads
    parleml-fe's form as it is; AutoGluon's stock neural net standardizes the numbers and one-hot codes the 0/1
    columns."""
    fe_stage = pytest.importorskip("fe_stage")
    from autogluon.common.features.feature_metadata import FeatureMetadata
    from autogluon.tabular.models import TabularNeuralNetTorchModel
    from autogluon.tabular.models.tabular_nn.utils.data_preprocessor import create_preprocessor

    rng = np.random.default_rng(0)
    form = pd.DataFrame({"x": rng.normal(size=50), "x_skewed": rng.exponential(size=50) ** 3,
                         "city=a": rng.integers(0, 2, 50).astype(float),
                         "x_missing": rng.integers(0, 2, 50).astype(float)})

    def grouped(cls: type) -> tuple[dict, np.ndarray]:
        net = cls(path=str(tmp_path), name=cls.__name__, problem_type="binary")
        net._feature_metadata = FeatureMetadata.from_df(form)
        net._features_internal = list(form.columns)
        groups, kept = net._get_types_of_features(form, skew_threshold=0.99, embed_min_categories=4,
                                                  use_ngram_features=False)
        processor = create_preprocessor(impute_strategy="median", max_category_levels=100, unique_category_str="!",
                                        continuous_features=groups["continuous"], skewed_features=groups["skewed"],
                                        onehot_features=groups["onehot"], embed_features=groups["embed"],
                                        bool_features=groups["bool"])
        return groups, np.asarray(processor.fit_transform(kept), dtype=np.float64)

    groups, matrix = grouped(fe_stage.FormedNeuralNet)
    assert groups["bool"] == list(form.columns) and not any(v for k, v in groups.items() if k != "bool")
    assert np.array_equal(matrix, form.to_numpy(dtype=np.float64))
    stock_groups, stock_matrix = grouped(TabularNeuralNetTorchModel)
    assert stock_groups["onehot"] == ["city=a", "x_missing"] and stock_matrix.shape[1] == 6
    # The list form AutoGluon builds for another caller is left as it is.
    net = fe_stage.FormedNeuralNet(path=str(tmp_path), name="NN", problem_type="binary")
    net._feature_metadata = FeatureMetadata.from_df(form)
    net._features_internal = list(form.columns)
    assert isinstance(net._get_types_of_features(form, needs_extra_types=False)[0], list)


def test_the_fe_comparison_imports_and_runs_where_parleml_ml4_is_absent(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A user who installs requirements-fe.txt has parleml-fe and AutoGluon, no ParleML engine: the comparison's
    modules import, check what they need, build every family's arms and run them (the fits faked), and record and
    report the results, without ever importing ``parleml_ml4`` or looking up ``parleml-ml4``'s metadata."""
    import importlib.abc
    import importlib.metadata as metadata

    pytest.importorskip("fe_stage")                     # imported before the block, so it is restored after it
    touched: list[str] = []

    class NoEngine(importlib.abc.MetaPathFinder):
        def find_spec(self, name: str, path: object = None, target: object = None) -> None:
            if name.split(".")[0] == "parleml_ml4":
                touched.append(f"import {name}")
                raise ModuleNotFoundError(f"No module named {name!r}")
            return None

    for name in [n for n in sys.modules if n.split(".")[0] == "parleml_ml4"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [NoEngine(), *sys.meta_path])
    installed = {"autogluon.tabular": AUTOGLUON_VERSION, "parleml-fe": "0.9.0", "torch": "2.10.0"}
    for lookup in ("version", "requires", "distribution", "metadata", "files"):
        real = getattr(metadata, lookup)

        def guarded(name: str, *args: object, _lookup: str = lookup, _real: object = real, **kwargs: object) -> object:
            if name.lower().replace("_", "-") == "parleml-ml4":
                touched.append(f"metadata.{_lookup}({name})")
                raise metadata.PackageNotFoundError(name)
            if _lookup == "version" and name in installed:
                return installed[name]
            return _real(name, *args, **kwargs)  # type: ignore[operator]

        monkeypatch.setattr(metadata, lookup, guarded)
    # The harness's modules imported afresh under the block (the originals come back after the test).
    for name in ("arms", "compare_fe", "fe_report", "recording", "reporting", "run", "scoring", "tabarena",
                 "fe_stage"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    fresh = importlib.import_module("compare_fe")
    fresh_report = importlib.import_module("fe_report")
    fresh_arms, fresh_recording = sys.modules["arms"], sys.modules["recording"]
    families = list(fresh.FAMILIES)
    fresh_arms.require(fresh.ARMS, [fresh_arms.ROSTERS[f] for f in families], "requirements-fe.txt")
    split = _mixed_split()
    for family in families:
        for arm in fresh.FAMILY_ARMS[family]:
            assert fresh.arm_models(arm, family, split, seed=0, ahead="k" if arm in fresh.FE_ARMS else None)
    # parleml-fe's fit ahead faked with the AutoGluon fits.
    monkeypatch.setattr(importlib.import_module("fe_stage"), "fit_ahead", lambda *args, **kwargs: "k")
    # A run of every family and arm, through the real checks, environment, records and constraints; the fits faked.
    monkeypatch.setattr(fresh_recording, "FITS", tmp_path / ".fits")
    monkeypatch.setattr(fresh, "load", lambda entry, fold, cache, repeat: _mixed_split())
    monkeypatch.setattr(fresh, "train_autogluon", lambda models, split_, frame, **kwargs: _Predictor(models, frame))
    monkeypatch.setattr(fresh, "model_columns", lambda predictor: {
        "WhicheverModel_BAG_L1": {"family": "GBM", "mean": 4.0, "min": 4, "max": 4}})
    monkeypatch.setattr(fresh, "_fe_times", lambda predictor, model, X: {"fe_fit_s": 1.0, "fe_transform_s": 0.5})
    suite = tmp_path / "mini.json"
    suite.write_text(json.dumps({"name": "mini", "datasets": [ENTRY]}), encoding="utf-8")
    out = tmp_path / "fe.jsonl"
    assert fresh.main(["--suite", str(suite), "--folds", "0", "--cache", str(tmp_path), "--out", str(out),
                       "--families", ",".join(families)]) == 0
    written = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(written) == 6 + 6 * 3 and not any("error" in r for r in written)
    assert all("parleml-ml4" not in r["versions"] and "parleml_code" not in r for r in written)
    found = fresh_report.comparison_records(sys.modules["reporting"].read([out]))
    text = fresh_report.comparison_markdown(found)
    assert all(f"### {title}" in text for title in ("LightGBM", "Random forest", "Linear model", "Neural net"))
    assert touched == []


def test_the_report_has_a_table_for_every_family_the_forests_the_linear_model_and_the_neural_net() -> None:
    records = [r for family in compare_fe.FAMILIES for r in _two_datasets(family)]
    text = fe_report.comparison_markdown(records)
    headings = ["### LightGBM", "### XGBoost", "### CatBoost", "### Random forest", "### Extra trees",
                "### Linear model", "### Neural net"]
    assert [text.index(h) for h in headings] == sorted(text.index(h) for h in headings)
    for family in ("random forest", "extra trees", "linear model", "neural net"):
        assert f"**parleml-fe against TabPrep FE, same {family}:** 2 wins" in text
        assert f"| TabPrep FE, same {family} | 2.50 |" in text
    # Only LightGBM has the Prep LightGBM's rows; the note says the linear model and neural net read parleml-fe's form.
    assert "Prep LightGBM" not in text.split("### XGBoost")[1].split(fe_report.NOTE)[0]
    assert "which AutoGluon's model reads as it is in the parleml-fe row" in fe_report.NOTE
    lines = list(csv.DictReader(io.StringIO(fe_report.comparison_csv(records))))
    assert len(lines) == 6 + 6 * 3 and {x["family"] for x in lines} == set(compare_fe.FAMILIES)
    assert next(x for x in lines if x["family"] == "linear" and x["arm"] == "parleml-fe")["mean_rank"] == "1.25"


def _results_file(path: Path, records: list[dict]) -> Path:
    path.write_text("".join(json.dumps({k: v for k, v in r.items() if k != "failed_attempts"}) + "\n"
                            for r in records), encoding="utf-8")
    return path


def test_a_family_of_a_newer_file_reports_with_an_older_file_without_it(tmp_path: Path) -> None:
    """The neural net fitted later, with PyTorch, into a file of its own, and the other families' older file from an
    environment without PyTorch: one report, each family its own table and CSV lines, PyTorch said once."""
    older = [{**r, "versions": {**r["versions"], "torch": None}} for r in _two_datasets("lightgbm")]
    newer = [{**r, "versions": {**r["versions"], "torch": "2.10.0"}} for r in _two_datasets("neural_net")]
    found = fe_report.comparison_records(read([_results_file(tmp_path / "older.jsonl", older),
                                               _results_file(tmp_path / "newer.jsonl", newer)]))
    text = fe_report.comparison_markdown(found)
    assert text.index("### LightGBM") < text.index("### Neural net")
    assert "**parleml-fe against TabPrep FE, same neural net:** 2 wins, 0 ties, 0 losses" in text
    raw_run = next(line for line in text.splitlines() if line.startswith("- Raw columns:"))
    assert "torch" not in raw_run and text.endswith("\n- Neural net: torch 2.10.0")
    lines = list(csv.DictReader(io.StringIO(fe_report.comparison_csv(found))))
    assert [x["family"] for x in lines] == ["lightgbm"] * 6 + ["neural_net"] * 3
    assert {x["family"] for x in csv.DictReader(io.StringIO(fe_report.datasets_csv(found)))} == {"lightgbm",
                                                                                                 "neural_net"}
    grouped = fe_report.grouped_markdown(found, [{"title": "All", "datasets": ["a", "b"]}])
    assert grouped.index("### LightGBM") < grouped.index("### Neural net")
    # One environment: PyTorch stays in each arm's line, as before.
    same = fe_report.comparison_markdown([{**r, "versions": {**r["versions"], "torch": "2.10.0"}} for r in older])
    assert "torch 2.10.0" in next(line for line in same.splitlines() if line.startswith("- Raw columns:"))
    # Among the neural net's records PyTorch must match.
    other = [*older, *newer[:-1], {**newer[-1], "versions": {**newer[-1]["versions"], "torch": "2.11.0"}}]
    with pytest.raises(SystemExit, match="differ in torch"):
        fe_report.comparison_records(other)


def test_the_tabpfn_reference_is_autogluons_own_model_at_its_defaults_on_the_raw_columns_when_named(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """TabPFN-3 through AutoGluon's own model of it, the newest TabPFN AutoGluon 1.6.3 ships: a reference with the raw
    columns alone, never among the default families, trained with AutoGluon's own GPU setting. Nothing is fitted."""
    from autogluon.tabular.registry import ag_model_registry

    (name, ref), = compare_fe.REFERENCE_MODELS.items()
    assert (name, ref.key, ref.title, ref.extra, ref.package) == ("tabpfn", "TABPFN-3", "TabPFN-3", "tabpfn", "tabpfn")
    assert ag_model_registry.key_to_cls("TABPFN-3").ag_name == "TabPFN-3"
    assert "tabpfn" not in compare_fe.DEFAULT_FAMILIES and "tabpfn" not in compare_fe.FAMILIES
    assert "tabpfn" not in ROSTERS                      # no roster of the comparison with ParleML
    assert compare_fe._arguments(["--families", "tabpfn,lightgbm"]).families == ["lightgbm", "tabpfn"]
    split = _mixed_split()
    assert compare_fe.arm_models("autogluon", "tabpfn", split, seed=3) == {"TABPFN-3": [{}]}
    for arm in ("autogluon-prep", "autogluon-prep-lightgbm", "parleml-fe-prep-lightgbm"):
        with pytest.raises(ValueError, match=f"no arm '{arm}' on tabpfn; its arms are autogluon, parleml-fe$"):
            compare_fe.arm_models(arm, "tabpfn", split, seed=0, ahead="k")
    seen: list = []
    _fake_autogluon(monkeypatch, seen)
    compare_fe.fit_and_predict("autogluon", "tabpfn", split, path=tmp_path, seed=3, cpus=2, time_limit=60)
    models, frame, kwargs = seen[-1]
    assert models == {"TABPFN-3": [{}]} and frame.equals(split.train)
    assert np.array_equal(kwargs.pop("folds"), bag_folds(split.train["y"], "binary", 3))
    assert kwargs == {"path": str(tmp_path), "seed": 3, "cpus": 2, "time_limit": 60, "gpus": "auto"}
    # AutoGluon's own GPU setting reaches its fit; every other fit trains with no GPU.
    assert arms.autogluon_settings(seed=0, cpus=1, time_limit=60, gpus="auto")[1]["num_gpus"] == "auto"
    assert arms.autogluon_settings(seed=0, cpus=1, time_limit=60)[1]["num_gpus"] == 0
    # The limits AutoGluon's model declares, read from it.
    assert compare_fe.model_limits("TABPFN-3") == {"max_rows": 500_000, "max_features": None, "max_classes": 160}


def test_a_table_beyond_the_references_limits_is_recorded_as_skipped_with_the_reason_and_not_fitted(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    limits: dict = {"max_rows": 10, "max_features": None, "max_classes": 160}
    monkeypatch.setattr(compare_fe, "model_limits", lambda key: limits)
    split = _mixed_split()                              # 40 training rows, 3 columns beside the target, 2 classes
    assert compare_fe.beyond_limits("tabpfn", split) == "40 training rows, over the 10 TabPFN-3 takes (ag.max_rows)"
    limits.update(max_rows=40, max_features=2, max_classes=1)
    assert compare_fe.beyond_limits("tabpfn", split) == ("3 columns, over the 2 TabPFN-3 takes (ag.max_features); "
                                                         "2 classes, over the 1 TabPFN-3 takes (ag.max_classes)")
    limits.update(max_features=None)
    assert compare_fe.beyond_limits("tabpfn", _split()) is None     # a regression target has no classes to count
    # In a run: the record says why, nothing is fitted, and a relaunch does not try again.
    limits.update(max_rows=5)
    monkeypatch.setattr(compare_fe, "require_references", lambda families: None)
    monkeypatch.setattr(compare_fe, "installed", {"tabpfn": "8.1.0"}.get)
    out, fits = _fe_run(tmp_path, monkeypatch, "--families", "tabpfn,linear")
    assert fits == ["linear autogluon", "linear autogluon-prep", "linear parleml-fe"]
    written = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    both = [r for r in written if r["roster"] == "tabpfn"]
    assert [r["arm"] for r in both] == ["autogluon", "parleml-fe"]              # both arms skipped, neither fitted
    for skipped in both:
        assert skipped["rows_train"] == 10
        assert skipped["skipped"] == "10 training rows, over the 5 TabPFN-3 takes (ag.max_rows)"
        assert "score" not in skipped and "error" not in skipped and skipped["model_versions"] == {"tabpfn": "8.1.0"}
    skipped = both[0]
    assert _fe_run(tmp_path, monkeypatch, "--families", "tabpfn,linear", "--retry-failed")[1] == []
    assert "skipped: 10 training rows" in recording.progress("toy", 0, "tabpfn", "autogluon", "rmse", skipped,
                                                             tmp_path / "x.log")


def test_the_tabpfn_reference_needs_its_extra_pytorch_and_a_gpu_before_any_fit(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    installed = {"tabpfn": "8.1.0", "torch": "2.10.0"}
    monkeypatch.setattr(compare_fe, "installed", installed.get)
    monkeypatch.setattr(compare_fe, "_gpus", lambda: 1)
    compare_fe.require_references(["lightgbm", "tabpfn"])
    monkeypatch.setattr(compare_fe, "_gpus", lambda: 0)
    compare_fe.require_references(list(compare_fe.DEFAULT_FAMILIES))     # no reference named: nothing to check
    with pytest.raises(SystemExit, match=r"AutoGluon's TabPFN-3 needs a GPU \(1 at least\), and PyTorch sees 0: run "
                                         "--families tabpfn on a machine with one"):
        compare_fe.require_references(["tabpfn"])
    del installed["tabpfn"]
    with pytest.raises(SystemExit, match=r"TabPFN-3 needs tabpfn and PyTorch, which AutoGluon's tabpfn extra installs: "
                                         r'pip install "autogluon\.tabular\[tabpfn\]==1\.6\.3"'):
        compare_fe.require_references(["tabpfn"])
    # A run that names it stops before anything is written.
    monkeypatch.setattr(compare_fe, "require", lambda *args: None)
    monkeypatch.setattr(compare_fe, "fit_and_predict", lambda *a, **k: pytest.fail("fitted"))
    suite = tmp_path / "mini.json"
    suite.write_text(json.dumps({"name": "mini", "datasets": [ENTRY]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="TabPFN-3 needs tabpfn"):
        compare_fe.main(["--suite", str(suite), "--families", "tabpfn", "--out", str(tmp_path / "out.jsonl")])
    assert not (tmp_path / "out.jsonl").exists()


def _reference_record(dataset: str, rmse: float | None, **extra: object) -> dict:
    """A record of the TabPFN reference, fitted on its own machine with its own PyTorch."""
    return {**_fe_record("autogluon", dataset, rmse, roster="tabpfn"),
            "machine": {"processor": "gpu-host", "ram_gb": 64, "image": None},
            "versions": {**ENV["versions"], "torch": "2.10.0+cu126"}, "model_versions": {"tabpfn": "8.1.0"}, **extra}


def test_the_tabpfn_reference_is_a_section_and_a_csv_line_of_its_own_with_no_rank_and_no_lift() -> None:
    measured = {"score", "test_pred", "test_y", "fit_s", "predict_s", "columns"}
    skipped = ({k: v for k, v in _reference_record("c", 1.0).items() if k not in measured}
               | {"skipped": "120 training rows, over the 100 TabPFN-3 takes (ag.max_rows)"})
    references = [_reference_record("a", 0.8, fit_s=4.0), _reference_record("b", 1.25, fit_s=6.0), skipped]
    found = fe_report.comparison_records([*_two_datasets(), *references])   # its machine and PyTorch checked apart
    text = fe_report.comparison_markdown(found)
    families, rest = text.split("### TabPFN-3 on raw columns (a reference)")
    reference, notes = rest.split(fe_report.NOTE)
    # The families' tables as without it.
    assert "TabPFN" not in families and families + fe_report.NOTE in fe_report.comparison_markdown(_two_datasets())
    assert "gpu-host" not in notes and "tabpfn" not in notes
    assert "not a family of the comparison" in reference and "no rank and no lift" in reference
    assert ("2 datasets, 2 dataset-splits. Skipped, beyond the limits of AutoGluon's model: c (120 training rows, "
            "over the 100 TabPFN-3 takes (ag.max_rows)).") in reference
    assert "| Model | Datasets | Skipped | Columns | Fit + predict (s) | Predict (s) |" in reference
    assert "| TabPFN-3 on raw columns | 2 | 1 | 4 | 6.0 | 1.00 |" in reference      # medians of 4 + 1 and 6 + 1
    for cells in ("| a | regression | rmse | 0.8000 |", "| b | regression | rmse | 1.2500 |",
                  "| c | regression | rmse | skipped |"):
        assert cells in reference
    assert "Lift over" not in reference and "W / T / L" not in reference and " over raw columns" not in reference
    assert "parleml-fe in front of" not in reference and "Neither TabPrep nor parleml-fe runs with it" in reference
    assert fe_report.foundation_tables(found) == []
    made = next(line for line in reference.splitlines() if line.startswith("- TabPFN-3 on raw columns:"))
    assert "gpu-host, 64 GB" in made and "tabpfn 8.1.0" in made and "torch 2.10.0+cu126" in made
    # One CSV line of its own after the families', with no rank and no lift.
    lines = list(csv.DictReader(io.StringIO(fe_report.comparison_csv(found))))
    assert [x["family"] for x in lines] == ["lightgbm"] * 6 + ["tabpfn"]
    assert {k: v for k, v in lines[-1].items() if v} == {
        "family": "tabpfn", "arm": "autogluon", "status": "reference", "datasets": "2", "median_columns": "4.0",
        "median_fit_predict_s": "6.0", "median_predict_s": "1.0", "fits": "2"}
    assert "tabpfn" not in fe_report.datasets_csv(found) + fe_report.splits_csv(found)
    assert "TabPFN" not in fe_report.grouped_markdown(found, [{"title": "All", "datasets": ["a", "b", "c"]}])
    # Its records alone report too; two runs of it in one report are refused.
    assert fe_report.comparison_markdown(fe_report.comparison_records(references)).startswith(
        "### TabPFN-3 on raw columns (a reference)")
    with pytest.raises(SystemExit, match="the records differ in machine"):
        fe_report.comparison_records([*references, _reference_record("c", 1.0, machine=ENV["machine"])])


def test_the_tabpfn_parleml_fe_arm_is_the_model_reading_parleml_fe_fitted_for_a_foundation_model(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """TabPFN-3's second arm: AutoGluon's model at its defaults reading parleml-fe fitted ahead for the foundation
    family, at parleml-fe's defaults, on the shared bag folds, with AutoGluon's own GPU setting. Nothing is fitted."""
    fe_stage = pytest.importorskip("fe_stage")
    assert compare_fe.FAMILY_ARMS["tabpfn"] == ("autogluon", "parleml-fe") == compare_fe.arms_of("tabpfn")
    assert compare_fe.fe_family("parleml-fe", "tabpfn") == "foundation" == compare_fe.FOUNDATION_FAMILY
    # Without --arms both arms run; --arms autogluon runs the reference alone, as before the second arm.
    assert compare_fe._arguments(["--families", "tabpfn"]).arms == list(compare_fe.ARMS)
    assert compare_fe._arguments(["--families", "tabpfn", "--arms", "autogluon"]).arms == ["autogluon"]
    seen: list = []
    ahead: list = []
    builds_nothing = compare_fe.builds_nothing
    _fake_autogluon(monkeypatch, seen)
    monkeypatch.setattr(compare_fe, "_fe_times", lambda predictor, model, X: {"fe_fit_s": 2.5, "fe_transform_s": 0.25})
    monkeypatch.setattr(compare_fe, "builds_nothing", lambda key_: False)

    def fit_ahead(family: str, split_: Split, folds_: np.ndarray, X_test: pd.DataFrame, **kwargs: object) -> str:
        ahead.append((family, folds_, X_test, kwargs))
        return "ahead-1"

    monkeypatch.setattr(fe_stage, "fit_ahead", fit_ahead)
    split = _mixed_split()
    _, times = compare_fe.fit_and_predict("parleml-fe", "tabpfn", split, path=tmp_path, seed=3, cpus=2, time_limit=60)
    family, folds, X_test, kwargs = ahead[-1]
    assert family == "foundation" and kwargs == {"seed": 3, "cpus": 2, "settings": None}
    assert np.array_equal(folds, bag_folds(split.train["y"], "binary", 3))
    assert X_test.index.tolist() == list(range(len(split.train), len(split.train) + len(split.test)))
    models, frame, fit_kwargs = seen[-1]
    assert models == {"TABPFN-3": [{arms.FEATURE_STAGE_KEY: fe_stage.stage("foundation", "ahead-1")}]}
    assert models == compare_fe.arm_models("parleml-fe", "tabpfn", split, seed=3, ahead="ahead-1")
    assert frame.equals(split.train) and np.array_equal(fit_kwargs["folds"], folds) and fit_kwargs["gpus"] == "auto"
    assert times["fe_fit_s"] == 2.5 and times["fit_s"] == round(times["model_fit_s"] + 2.5, 1)
    # On a table parleml-fe builds nothing on for a foundation model, no model is fitted.
    monkeypatch.setattr(compare_fe, "builds_nothing", lambda key_: True)
    with pytest.raises(compare_fe.NothingBuilt, match="builds no column for a foundation model"):
        compare_fe.fit_and_predict("parleml-fe", "tabpfn", split, path=tmp_path, seed=3, cpus=2, time_limit=60)
    assert len(seen) == 1
    # The check reads the attribute records of the parleml-fe fitted ahead: every one a declared column, or not.
    attributes = [types.SimpleNamespace(origin="declared"), types.SimpleNamespace(origin="basic")]
    engineer = types.SimpleNamespace(attributes_={"foundation": types.SimpleNamespace(attributes=attributes)})
    monkeypatch.setattr(fe_stage, "_AHEAD", {"k": fe_stage._Ahead(engineer, "foundation", pd.DataFrame(), 1.0)})
    assert not builds_nothing("k")
    attributes.pop()
    assert builds_nothing("k")


def test_the_tabpfn_parleml_fe_arm_is_recorded_as_skipped_where_parleml_fe_builds_nothing(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """In a run: the raw arm is fitted, the parleml-fe arm recorded as skipped with the reason, never as a failure,
    and a relaunch fits neither again."""
    suite = tmp_path / "mini.json"
    suite.write_text(json.dumps({"name": "mini", "datasets": [ENTRY]}), encoding="utf-8")
    fits: list[str] = []

    def fit_and_predict(arm: str, family: str, split: Split, **kwargs: object) -> tuple[np.ndarray, dict]:
        if arm == "parleml-fe":
            raise compare_fe.NothingBuilt(compare_fe.UNCHANGED)
        fits.append(f"{family} {arm}")
        return np.linspace(0, 1, len(split.test_idx)), {"fit_s": 2.0, "predict_s": 0.5,
                                                         "columns": {"mean": 1.0, "min": 1, "max": 1}}

    monkeypatch.setattr(compare_fe, "HERE", tmp_path)
    monkeypatch.setattr(recording, "FITS", tmp_path / ".fits")
    monkeypatch.setattr(compare_fe, "require", lambda *args: None)
    monkeypatch.setattr(compare_fe, "require_references", lambda families: None)
    monkeypatch.setattr(compare_fe, "require_foundation", lambda families, arms_: None)
    monkeypatch.setattr(compare_fe, "model_limits", lambda key_: {"max_rows": None, "max_features": None,
                                                                  "max_classes": None})
    monkeypatch.setattr(compare_fe, "installed", {"tabpfn": "8.1.0"}.get)
    monkeypatch.setattr(compare_fe, "fe_environment", lambda: FE_ENV)
    monkeypatch.setattr(compare_fe, "load", lambda entry, fold, cache, repeat: _split())
    monkeypatch.setattr(compare_fe, "fit_and_predict", fit_and_predict)
    argv = ["--suite", str(suite), "--folds", "0", "--cache", str(tmp_path), "--families", "tabpfn"]
    assert compare_fe.main(argv) == 0
    assert fits == ["tabpfn autogluon"]
    out = tmp_path / "results" / "mini-fe.jsonl"
    raw, skipped = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert raw["arm"] == "autogluon" and "score" in raw and "skipped" not in raw
    assert skipped["arm"] == "parleml-fe" and skipped["skipped"] == compare_fe.UNCHANGED
    assert "score" not in skipped and "error" not in skipped and skipped["model_versions"] == {"tabpfn": "8.1.0"}
    assert "skipped: parleml-fe builds no column" in recording.progress("toy", 0, "tabpfn", "parleml-fe", "rmse",
                                                                        skipped, tmp_path / "x.log")
    fits.clear()
    assert compare_fe.main([*argv, "--retry-failed"]) == 0 and fits == []


def test_the_tabpfn_parleml_fe_arm_needs_a_parleml_fe_with_the_foundation_family_before_any_fit(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pfe_families = pytest.importorskip("parleml_fe.families")
    compare_fe.require_foundation(["tabpfn"], ["autogluon", "parleml-fe"])          # this parleml-fe has it
    monkeypatch.setattr(pfe_families, "FAMILIES", tuple(f for f in pfe_families.FAMILIES if f.name != "foundation"))
    monkeypatch.setattr(compare_fe, "installed", {"parleml-fe": "0.9.1"}.get)
    with pytest.raises(SystemExit, match=r"parleml-fe 0\.9\.1 has no family 'foundation'.*needs parleml-fe 0\.9\.2 "
                                         r'or a later 0\.9 release: pip install -U "parleml-fe>=0\.9\.2,<0\.10"'):
        compare_fe.require_foundation(["lightgbm", "tabpfn"], list(compare_fe.ARMS))
    compare_fe.require_foundation(["tabpfn"], ["autogluon"])                         # the reference alone
    compare_fe.require_foundation(["lightgbm"], list(compare_fe.ARMS))               # no foundation model named
    # A run stops before anything is written.
    monkeypatch.setattr(compare_fe, "require", lambda *args: None)
    monkeypatch.setattr(compare_fe, "require_references", lambda families: None)
    monkeypatch.setattr(compare_fe, "fit_and_predict", lambda *a, **k: pytest.fail("fitted"))
    suite = tmp_path / "mini.json"
    suite.write_text(json.dumps({"name": "mini", "datasets": [ENTRY]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="has no family 'foundation'"):
        compare_fe.main(["--suite", str(suite), "--families", "tabpfn", "--out", str(tmp_path / "out.jsonl")])
    assert not (tmp_path / "out.jsonl").exists()


def _dated_split(dates: bool = True, n: int = 90) -> Split:
    """A small binary table of a number, a category and (``dates``) a date, two thirds of it training rows."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"x": rng.normal(size=n), "city": rng.choice(["a", "b", "c"], n).astype(object),
                          "joined": pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 900, n), unit="D"),
                          "y": rng.integers(0, 2, n)})
    frame["y"] = ((frame["x"] + rng.normal(scale=0.5, size=n)) > 0).astype(int)
    if not dates:
        frame = frame.drop(columns=["joined"])
    half = n * 2 // 3
    return Split("toy", frame, "y", "binary", "auc", np.arange(half), np.arange(half, n), ["x"], ["city"],
                 ["joined"] if dates else [])


def test_the_tabpfn_parleml_fe_arm_runs_end_to_end_with_a_stand_in_model_refitted_on_all_training_rows(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The arm's whole path on a few made-up rows, a small LightGBM in TabPFN-3's place (no GPU here) and refitted on
    all training rows after its 5 bag folds, as AutoGluon ships TabPFN-3 (its ``refit_folds``): parleml-fe fitted
    for a foundation model, the 5 fold models each on its own fold, the one model kept reading the training rows'
    attributes as parleml-fe's fit on all of them made them, parleml-fe's seconds and the columns read."""
    pytest.importorskip("parleml_fe")
    pytest.importorskip("fe_stage")
    stand_in = arms.Roster({"GBM": [{"num_boost_round": 10, "ag_args_ensemble": {"refit_folds": True}}]}, ())
    monkeypatch.setitem(compare_fe.MODELS, "tabpfn", stand_in)
    trained: list = []
    real = compare_fe.train_autogluon

    def train(*args: object, **kwargs: object) -> object:
        trained.append((real(*args, **kwargs), kwargs))
        return trained[-1][0]

    monkeypatch.setattr(compare_fe, "train_autogluon", train)
    split = _dated_split()
    pred, measured = compare_fe.fit_and_predict("parleml-fe", "tabpfn", split, path=tmp_path / "fit", seed=0, cpus=1,
                                                time_limit=120)
    assert pred.shape == (len(split.test_idx), 2) and np.isfinite(pred).all()
    # The number, the category and the date's parts (the date itself has left): what the model reads.
    assert measured["columns"]["mean"] > 3 and measured["fe_fit_s"] >= 0 and measured["fe_transform_s"] >= 0
    assert measured["fit_s"] == round(measured["model_fit_s"] + measured["fe_fit_s"], 1)
    (predictor, kwargs), = trained
    assert kwargs["gpus"] == "auto"
    (name,) = [m for m in predictor.model_names() if "WeightedEnsemble" not in m]
    (refit,) = arms.fold_models(predictor, name)                    # the bag refitted into one model
    stage = refit._model_specific_feature_generators
    assert (stage.family, stage.fold, stage.all_rows) == ("foundation", -1, True)
    # A table with nothing for a foundation model: parleml-fe is fitted, no model.
    with pytest.raises(compare_fe.NothingBuilt):
        compare_fe.fit_and_predict("parleml-fe", "tabpfn", _dated_split(dates=False), path=tmp_path / "fit2", seed=0,
                                   cpus=1, time_limit=120)
    assert len(trained) == 1


def _tabpfn_record(arm: str, dataset: str, rmse: float | None, **extra: object) -> dict:
    """A record of either TabPFN-3 arm, fitted on its own machine with its own PyTorch."""
    return {**_fe_record(arm, dataset, rmse, roster="tabpfn"),
            "machine": {"processor": "gpu-host", "ram_gb": 64, "image": None},
            "versions": {**ENV["versions"], "torch": "2.10.0+cu126"}, "model_versions": {"tabpfn": "8.1.0"}, **extra}


def test_the_tabpfn_parleml_fe_arm_is_reported_against_its_raw_columns_and_skipped_tables_in_no_average() -> None:
    measured = {"score", "test_pred", "test_y", "fit_s", "predict_s", "columns", "fe_fit_s", "fe_transform_s"}
    unchanged = ({k: v for k, v in _tabpfn_record("parleml-fe", "c", 1.0).items() if k not in measured}
                 | {"skipped": compare_fe.UNCHANGED})
    # On a parleml-fe halves the raw columns' error; on b both are 1.25; on c the arm was skipped.
    records = [_tabpfn_record("autogluon", "a", 0.8, fit_s=4.0), _tabpfn_record("parleml-fe", "a", 0.4),
               _tabpfn_record("autogluon", "b", 1.25, fit_s=6.0), _tabpfn_record("parleml-fe", "b", 1.25),
               _tabpfn_record("autogluon", "c", 1.0, fit_s=5.0), unchanged]
    found = fe_report.comparison_records([*_two_datasets(), *records])
    text = fe_report.comparison_markdown(found)
    families, rest = text.split("### TabPFN-3 on raw columns (a reference)")
    reference, _ = rest.split(fe_report.NOTE)
    assert families + fe_report.NOTE in fe_report.comparison_markdown(_two_datasets())
    # The reference's own row reads its raw columns alone, on every table it scored.
    assert "3 datasets, 3 dataset-splits." in reference and "| TabPFN-3 on raw columns | 3 | 0 | 4 |" in reference
    assert "set against it below" in reference and "Neither TabPrep nor parleml-fe" not in reference
    _, part = reference.split("#### parleml-fe in front of TabPFN-3")
    assert "There is no TabPrep row: TabPrep is built for tree models." in part
    assert ("**parleml-fe, same TabPFN-3 against TabPFN-3 on raw columns:** 1 win, 1 tie, 0 losses over 2 datasets; "
            "lift over all datasets +29.29%") in part
    assert "2 datasets, fold 0. Skipped, as parleml-fe builds no column for a foundation model there: c." in part
    assert ("| Arm | Lift over raw columns | Columns | Fit + predict (s) | Predict (s) | Feature engineering (s) |"
            in part)
    assert "| TabPFN-3 on raw columns | reference | 4 | 6.0 | 1.00 | – |" in part    # medians over a and b alone
    assert "| parleml-fe, same TabPFN-3 | +29.29% [" in part and "(1 W / 1 T / 0 L) | 12 | 11.5 | 1.50 | 3.5 |" in part
    assert "| a | regression | rmse | 0.8000 | 0.4000 | +50.00% [+50.00, +50.00] win |" in part
    assert "| c |" not in part
    made = part[part.index("Runs:"):]
    assert "- TabPFN-3 on raw columns: " in made and "- parleml-fe, same TabPFN-3: " in made
    assert "parleml-fe code fe1" in made and "gpu-host, 64 GB" in made
    # The CSVs: the arm's line in the families' shape after the reference's, and its datasets and splits.
    lines = list(csv.DictReader(io.StringIO(fe_report.comparison_csv(found))))
    assert [(x["family"], x["arm"], x["status"]) for x in lines[-2:]] == [
        ("tabpfn", "autogluon", "reference"), ("tabpfn", "parleml-fe", "measured")]
    assert lines[-2]["datasets"] == "3"
    fe = lines[-1]
    assert (fe["datasets"], fe["raw_lift_pct"], fe["raw_wins"], fe["raw_ties"], fe["raw_losses"], fe["fits"]) == (
        "2", "29.289322", "1", "1", "0", "2")
    assert fe["tabprep_lift_pct"] == "" and fe["median_feature_engineering_s"] == "3.5"
    datasets = [x for x in csv.DictReader(io.StringIO(fe_report.datasets_csv(found))) if x["family"] == "tabpfn"]
    assert [(x["dataset"], x["arm"], x["reference"], x["verdict"]) for x in datasets] == [
        ("a", "parleml-fe", "raw", "win"), ("b", "parleml-fe", "raw", "tie")]
    splits = [x for x in csv.DictReader(io.StringIO(fe_report.splits_csv(found))) if x["family"] == "tabpfn"]
    assert [(x["reference"], x["fold"], x["datasets"], x["lift_pct"]) for x in splits] == [
        ("raw", "0", "2", "29.289322")]
    assert "TabPFN" not in fe_report.grouped_markdown(found, [{"title": "All", "datasets": ["a", "b", "c"]}])
    # Its records alone report too.
    assert "#### parleml-fe in front of TabPFN-3" in fe_report.comparison_markdown(
        fe_report.comparison_records(records))


def test_the_spread_is_written_per_dataset_and_per_split() -> None:
    """Beside the lift over all datasets: each dataset's own lift with its verdict (a failed arm has a verdict and no
    lift), and the lift of each split alone, which says how far the average moves from one split to the next."""
    records = _two_datasets("xgboost")
    datasets = list(csv.DictReader(io.StringIO(fe_report.datasets_csv(records))))
    assert tuple(datasets[0]) == fe_report.DATASET_CSV_FIELDS
    assert [(x["dataset"], x["reference"], x["lift_pct"], x["verdict"], x["folds"]) for x in datasets] == [
        ("a", "raw", "50.0", "win", "1"), ("a", "tabprep", "33.333333", "win", "1"),
        ("b", "raw", "0.0", "tie", "1"), ("b", "tabprep", "", "win", ""),       # TabPrep failed on b
    ]
    assert {x["family"] for x in datasets} == {"xgboost"} and {x["arm"] for x in datasets} == {"parleml-fe"}
    splits = list(csv.DictReader(io.StringIO(fe_report.splits_csv(records))))
    assert tuple(splits[0]) == fe_report.SPLIT_CSV_FIELDS
    assert [(x["reference"], x["repeat"], x["fold"], x["datasets"], x["lift_pct"]) for x in splits] == [
        ("raw", "0", "0", "2", "29.289322"), ("tabprep", "0", "0", "1", "33.333333"),
    ]


def test_a_parleml_fe_fits_key_carries_its_code() -> None:
    y = np.zeros(5)
    for arm, differs in (("parleml-fe", True), ("parleml-fe-prep-lightgbm", True), ("autogluon", False),
                         ("autogluon-prep-lightgbm-raw", False)):
        old, new = (key(_record(arm, 0, y, y, parleml_fe_code=code)) for code in ("fe1", "fe2"))
        assert (old != new) == differs


def _requirement_lines(name: str) -> list[str]:
    return [line for line in (Path(__file__).parent / name).read_text(encoding="utf-8").splitlines()
            if line and not line.startswith("#")]


def test_the_requirements_install_parleml_fe_beside_parleml_and_autogluon() -> None:
    lines = _requirement_lines("requirements.txt")
    # Both ParleML packages of the same releases, from the first this harness runs (what `require` checks).
    assert [line for line in lines if line.startswith("parleml")] == [
        f"{package}>={arms.PARLEML_MIN_VERSION},<{arms.PARLEML_NEXT_RELEASE}"
        for package in ("parleml-ml4", "parleml-fe")]


def test_the_fe_comparisons_requirements_install_parleml_fe_and_autogluon_alone() -> None:
    """requirements-fe.txt: parleml-fe of the same releases and requirements.txt's other lines at the same versions,
    PyTorch for the neural net among them, without ParleML's engine; the TabPFN reference's extra is named, not
    installed."""
    fe, everything = _requirement_lines("requirements-fe.txt"), _requirement_lines("requirements.txt")
    assert fe == [line for line in everything if not line.startswith("parleml-ml4")]
    assert fe[0] == f"parleml-fe>={arms.PARLEML_MIN_VERSION},<{arms.PARLEML_NEXT_RELEASE}"
    for name in ("requirements.txt", "requirements-autogluon.txt", "requirements-fe.txt"):
        assert arms.TORCH_REQUIREMENT in _requirement_lines(name)
    text = (Path(__file__).parent / "requirements-fe.txt").read_text(encoding="utf-8")
    assert f'pip install "autogluon.tabular[tabpfn]=={AUTOGLUON_VERSION}"' in text
    assert recording.REQUIREMENTS_FE.name == "requirements-fe.txt" and recording.REQUIREMENTS_FE.exists()


def test_without_pytorch_autogluons_gpu_probe_message_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """Where PyTorch is not installed, the comparison leaves out the error AutoGluon's GPU probe logs on every fit,
    and only that message: AutoGluon's other messages, on that logger too, still reach the log."""
    import logging

    probe = logging.getLogger("autogluon.common.utils.resource_utils")
    monkeypatch.setattr(probe, "filters", [])
    monkeypatch.setattr(compare_fe.importlib.util, "find_spec", lambda name, *a: None)
    monkeypatch.setattr(compare_fe, "_arguments", lambda argv: (_ for _ in ()).throw(SystemExit(0)))
    with pytest.raises(SystemExit):
        compare_fe.main([])

    def record(message: str) -> logging.LogRecord:
        return logging.LogRecord(probe.name, 40, __file__, 1, message, None, None)

    assert not probe.filter(record("\tFailed to import torch or check CUDA availability!Please ensure ..."))
    assert probe.filter(record("Not enough memory to train the model"))


def _package(root: Path, name: str, code: str) -> None:
    (root / name).mkdir(exist_ok=True)
    (root / name / "__init__.py").write_text(code, encoding="utf-8")


def test_a_parleml_fits_code_digest_covers_its_engine_and_parleml_fe(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(tmp_path))
    _package(tmp_path, "fake_engine", "x = 1\n")
    _package(tmp_path, "fake_fe", "y = 1\n")
    importlib.invalidate_caches()
    both = recording.code_digest("fake_engine", "fake_fe")
    assert both is not None and both != recording.code_digest("fake_engine")
    _package(tmp_path, "fake_fe", "y = 2\n")                                         # parleml-fe's code changes
    assert recording.code_digest("fake_engine", "fake_fe") != both
    assert recording.code_digest("fake_engine", "not_installed") is None
    # The ParleML arm's fits are keyed and recorded by the digest of both packages.
    assert recording.PARLEML_PACKAGES == ("parleml_ml4", "parleml_fe")
    monkeypatch.setattr(recording, "code_digest", lambda *packages: "+".join(packages))
    assert recording.environment()["parleml_code"] == "parleml_ml4+parleml_fe"


def test_a_code_digest_reads_the_installed_files_whatever_the_imported_module_names(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A module whose import names another file than the one installed: the digest stays the installed files'.
    monkeypatch.syspath_prepend(str(tmp_path))
    _package(tmp_path, "fake_built", "x = 1\n")
    importlib.invalidate_caches()
    before = recording.code_digest("fake_built")
    module = importlib.import_module("fake_built")
    monkeypatch.setitem(sys.modules, "fake_built", module)
    module.__spec__ = importlib.util.spec_from_loader("fake_built", loader=None,
                                                      origin=str(tmp_path / "elsewhere" / "__init__.py"))
    assert recording.code_digest("fake_built") == before


class _Response(io.BytesIO):
    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def test_a_busy_mirror_is_tried_again_and_a_missing_file_stops_at_once(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    answers: list = []
    tried: list[str] = []

    def urlopen(url: str, timeout: float) -> _Response:
        tried.append(url)
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return _Response(answer)

    def busy(code: int) -> urllib.error.HTTPError:
        return urllib.error.HTTPError("u", code, "busy", {}, None)  # type: ignore[arg-type]

    monkeypatch.setattr(tabarena.urllib.request, "urlopen", urlopen)
    waits: list[float] = []
    monkeypatch.setattr(tabarena.time, "sleep", waits.append)
    part = tmp_path / "x.part"
    answers[:] = [busy(503), TimeoutError("slow"), b"rows"]
    tabarena._fetch("https://mirror/x", part)
    assert part.read_bytes() == b"rows" and waits == [10.0, 20.0] and len(tried) == 3
    answers[:] = [busy(404)]
    with pytest.raises(SystemExit, match="https://mirror/x: 404 busy; the suite names a file the mirror does not "):
        tabarena._fetch("https://mirror/x", part)
    answers[:] = [busy(429), busy(502), urllib.error.URLError("down")]
    with pytest.raises(tabarena.DownloadFailed, match=r"https://mirror/x: the download failed 3 times \(last: "
                                                      r".*down.*\); run the same command again to resume"):
        tabarena._fetch("https://mirror/x", part)


def test_a_record_stores_held_out_predictions_to_seven_significant_digits() -> None:
    from scoring import stored

    assert stored(np.array([0.123456789, 762.13494321, 1e-15])) == [0.1234568, 762.1349, 1e-15]
    assert stored(np.array([[0.333333333, 0.666666667]])) == [[0.3333333, 0.6666667]]


@pytest.mark.parametrize("model", ["LGB", "RF", "XT"])
def test_every_autogluon_model_trains_on_its_own_bag_folds_parleml_fe(model: str) -> None:
    """Inside a real AutoGluon model fit, the stage finds the fold model's own bag fold by its rows: AutoGluon's forests
    (and its neural net) never tell their feature generators they are training, so a stage that waited for that flag
    would hand them the parts fitted on all training rows, their own labels included. A column whose name holds a space
    reaches LightGBM's stage renamed (AutoGluon's LightGBM renames such columns ahead of its feature generators), so the
    test rows are timed through the model's own preprocessing first (:func:`fe_stage.fold_times`)."""
    fe_stage = pytest.importorskip("fe_stage")
    pfe = pytest.importorskip("parleml_fe")
    from autogluon.features.generators import AutoMLPipelineFeatureGenerator
    from autogluon.tabular.models import LGBModel, RFModel, XTModel

    rng = np.random.default_rng(0)
    raw = pd.DataFrame({"x": rng.normal(size=120), "z w": rng.normal(size=120)})
    y = pd.Series(rng.integers(0, 2, 120))
    rows = AutoMLPipelineFeatureGenerator(verbosity=0).fit_transform(raw)
    train = set(rows.index)
    calls: list = []

    class Part:
        def __init__(self, k: int) -> None:
            self.index = k

        def fit_output(self, X: pd.DataFrame, family: str | None = None) -> pd.DataFrame:
            calls.append(("fit_output", self.index))
            return X[["x", "z w"]]

        def transform(self, X: pd.DataFrame, family: str | None = None) -> pd.DataFrame:
            calls.append(("transform", self.index))
            return X[["x", "z w"]]

    def fold_for(index: pd.Index) -> Part:
        if set(index) != train:
            raise pfe.errors.FoldMismatchError("not a fold's training rows")
        return Part(0)

    fitted = types.SimpleNamespace(fold_for=fold_for, fold=Part,
                                   transform=lambda X, family=None: Part(-1).transform(X, family))
    fe_stage._AHEAD["k"] = fe_stage._Ahead(types.SimpleNamespace(fitted_=fitted), "lightgbm", raw, 1.0)
    cls, small = {"LGB": (LGBModel, {"num_boost_round": 5}), "RF": (RFModel, {"n_estimators": 5}),
                  "XT": (XTModel, {"n_estimators": 5})}[model]
    fitted_model = cls(problem_type="binary", name=model, path=None,
                       hyperparameters={**small, "ag.model_specific_feature_generator_kwargs":
                                        fe_stage.stage("lightgbm", "k")})
    fitted_model.fit(X=rows, y=y, num_cpus=1, num_gpus=0)
    stage = fitted_model._model_specific_feature_generators
    assert stage.fold == 0
    assert ("fit_output", 0) in calls
    # The rows as the stage reads them after the fit: through the model's preprocessing ahead of its generators.
    assert stage.transform(fitted_model.preprocess(rows, preprocess_stateful=False)).columns.tolist() == ["x", "z w"]
    if model == "LGB":                                  # the renamed column: the rows as AutoGluon made them miss it
        with pytest.raises(KeyError, match="z_w"):
            stage.transform(rows)


def test_the_set_of_all_suites_holds_each_table_once_and_reads_each_as_its_own_suite() -> None:
    import role_tables
    import suite_sets

    suites = recording.HERE / "suites"
    suite = suite_sets.read_suite(suites / "all36.json")
    names = [e["name"] for e in suite["datasets"]]
    assert suite["name"] == "all36" and len(names) == len(set(names)) == 37   # 36 tables, one read twice
    found = suite_sets.groups(suites / "all36.json")
    assert [len(g["datasets"]) for g in found] == [24, 6, 5, 5] and len({g["title"] for g in found}) == 4
    # The county employees, read twice, weigh once in a row over all tables.
    assert found[1]["again"] == suite_sets.second_readings(suites / "all36.json") == \
        {"employee_salaries_words": "employee_salaries"}
    assert {name for g in found for name in g["datasets"]} == set(names)
    by_name = {e["name"]: e for e in suite["datasets"]}
    own = {member: json.loads((suites / f"{member}.json").read_text(encoding="utf-8"))
           for member in ("tabarena24", "roles5", "text5", "coords5")}
    # Each table is its own suite's entry, read by its own suite's loader: a table of the mirror plainly, a table
    # with roles or files of its own by role_tables.
    for member, one in own.items():
        for entry in one["datasets"]:
            mine = by_name[entry["name"]]
            assert run.identity(mine) == run.identity(entry), entry["name"]
            if member != "coords5" or entry["name"] not in {e["name"] for e in own["tabarena24"]["datasets"]}:
                assert role_tables.declares_roles(suite, mine) is role_tables.declares_roles(one), entry["name"]
    # The three tables coords5 shares with tabarena24 are tabarena24's entries: one fit, read by both groups.
    shared = set(found[0]["datasets"]) & set(found[3]["datasets"])
    assert len(shared) == 3 and not any(role_tables.declares_roles(suite, by_name[name]) for name in shared)
    assert sum(role_tables.declares_roles(suite, e) for e in suite["datasets"]) == 13
    # A plain suite is read as it is, and is one group.
    plain = suite_sets.read_suite(suites / "coords5.json")
    assert plain == own["coords5"] and role_tables.declares_roles(plain, plain["datasets"][0])
    assert [g["title"] for g in suite_sets.groups(suites / "coords5.json")] == ["coords5"]
    assert [e["name"] for e in run.entries(suite, "houses,titanic")] == ["titanic", "houses"]


def test_a_set_refuses_one_name_for_two_tables_and_a_set_inside_a_set(tmp_path: Path) -> None:
    import suite_sets

    def write(name: str, content: dict) -> Path:
        path = tmp_path / name
        path.write_text(json.dumps(content), encoding="utf-8")
        return path

    write("one.json", {"name": "one", "datasets": [ENTRY]})
    write("same.json", {"name": "same", "loader": "roles", "datasets": [{**ENTRY, "source": "tabarena"}]})
    write("other.json", {"name": "other", "datasets": [{**ENTRY, "revision": "s" * 40}]})
    both = write("both.json", {"name": "both", "groups": [{"suite": "one.json", "title": "One"},
                                                           {"suite": "same.json", "title": "Same"}]})
    assert suite_sets.read_suite(both)["datasets"] == [{**ENTRY, "loader": None}]
    assert suite_sets.groups(both) == [{"title": "One", "datasets": ["toy"]}, {"title": "Same", "datasets": ["toy"]}]
    clash = write("clash.json", {"name": "clash", "groups": [{"suite": "one.json", "title": "One"},
                                                             {"suite": "other.json", "title": "Other"}]})
    with pytest.raises(SystemExit, match=re.escape("other.json gives the name 'toy' to another table")):
        suite_sets.read_suite(clash)
    nested = write("nested.json", {"name": "nested", "groups": [{"suite": "both.json", "title": "Both"}]})
    with pytest.raises(SystemExit, match=re.escape("both.json is itself a set of suites")):
        suite_sets.read_suite(nested)
    with pytest.raises(SystemExit, match="names its suites"):
        suite_sets.read_suite(write("mixed.json", {"name": "mixed", "groups": [], "datasets": [ENTRY]}))


def test_files_a_user_has_not_fetched_stop_the_run_before_any_fit_or_leave_their_tables_out(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import suite_sets

    mirror = dict(ENTRY)
    downloaded = {"name": "public", "source": "url", "files": [{"url": "https://example.org/p.csv", "sha256": "0"}]}
    mine = {"name": "kaggle", "source": "url", "files": [{"local": "k.csv", "from": "its page", "sha256": "0"}]}
    chosen = [mirror, downloaded, mine]
    with pytest.raises(SystemExit, match=r"not in the cache: kaggle \(k.csv\)\..*--skip-unfetched"):
        suite_sets.fetched(chosen, tmp_path, skip=False)
    assert suite_sets.fetched(chosen, tmp_path, skip=True) == [mirror, downloaded]
    assert "left out, their files not fetched: kaggle (k.csv)" in capsys.readouterr().out
    (tmp_path / "role_tables" / "kaggle").mkdir(parents=True)
    (tmp_path / "role_tables" / "kaggle" / "k.csv").write_text("x", encoding="utf-8")
    assert suite_sets.fetched(chosen, tmp_path, skip=False) == chosen
    # Both comparisons take the option.
    assert run._arguments(["--skip-unfetched"]).skip_unfetched and not run._arguments([]).skip_unfetched
    assert compare_fe._arguments(["--skip-unfetched"]).skip_unfetched


def test_the_fe_report_gives_each_familys_lifts_by_group_of_tables_and_over_all_tables_once() -> None:
    # a and b as _two_datasets; on c the raw columns and TabPrep score 1 and parleml-fe 0.5.
    records = [*_two_datasets(), _fe_record("autogluon", "c", 1.0), _fe_record("autogluon-prep", "c", 1.0),
               _fe_record("parleml-fe", "c", 0.5, fit_s=20.0)]
    found = [{"title": "First", "datasets": ["a", "b"]}, {"title": "Second", "datasets": ["a", "c", "d"]}]
    text = fe_report.grouped_markdown(records, found)
    assert text.startswith("## By group of tables\n\n### LightGBM\n\n")
    assert "| Tables | Measured | parleml-fe over raw columns | parleml-fe over TabPrep FE |" in text
    rows = {line.split(" | ")[0].lstrip("| "): line for line in text.splitlines() if line.startswith("| ")}
    # First: a (ratio 0.5 over the raw columns) and b (1): 1 - sqrt(0.5).
    assert rows["First"].startswith("| First | 2 of 2 | +29.29%") and "(1 W / 1 T / 0 L)" in rows["First"]
    # Second: a and c, both halved; d has no record, so 2 of its 3 tables are measured.
    assert rows["Second"].startswith("| Second | 2 of 3 | +50.00%") and "(2 W / 0 T / 0 L)" in rows["Second"]
    # All tables: a counts once, though both groups hold it: 1 - 0.25 ** (1/3), over the 4 tables of the groups.
    every = rows["All tables, each once"]
    assert every.startswith("| All tables, each once | 3 of 4 | +37.00%") and "(2 W / 1 T / 0 L)" in every
    whole = fe_report.summarize(records)[0]
    raw = next(r for r in whole.rows if r.arm == "parleml-fe").lifts["autogluon"]
    assert (raw.wins, raw.ties, raw.losses) == (2, 1, 0)
    # c is a second reading of a: it counts in its group's row, and the row over all tables reads a alone and b.
    found[1]["again"] = {"c": "a"}
    text = fe_report.grouped_markdown(records, found)
    rows = {line.split(" | ")[0].lstrip("| "): line for line in text.splitlines() if line.startswith("| ")}
    assert rows["Second"].startswith("| Second | 2 of 3 | +50.00%")
    assert rows["All tables, each once"].startswith("| All tables, each once | 2 of 3 | +29.29%")
    assert "c reads the rows of a with other roles declared, and counts in its group's row only" in text


def test_the_fe_report_once_leaves_a_second_reading_out_of_the_file_it_writes(tmp_path: Path) -> None:
    results, suite, out = tmp_path / "fe.jsonl", tmp_path / "suite.json", tmp_path / "fe.csv"
    results.write_text("".join(json.dumps(r) + "\n" for r in _two_datasets()), encoding="utf-8")
    suite.write_text(json.dumps({"name": "toy", "datasets": [{"name": "a"}, {"name": "b", "reading_of": "a"}]}),
                     encoding="utf-8")

    def datasets(*options: str) -> set[str]:
        assert fe_report.main([str(results), "--csv", str(out), *options]) == 0
        with out.open(newline="", encoding="utf-8") as handle:
            return {row["datasets"] for row in csv.DictReader(handle) if row["status"] == "measured"}

    assert datasets() == {"2"} and datasets("--once", str(suite)) == {"1"}


def test_the_report_gives_parlemls_lifts_by_group_of_tables_and_over_all_tables_once() -> None:
    y = np.linspace(0, 1, 50)
    records = [{**_record("autogluon", 0, y, y + 0.3), "failed_attempts": 0},
               {**_record("parleml", 0, y, y + 0.1), "failed_attempts": 0},
               {**_record("autogluon", 0, y, y + 0.1), "dataset": "toy2", "failed_attempts": 0},
               {**_record("parleml", 0, y, y + 0.3), "dataset": "toy2", "failed_attempts": 0}]
    found = [{"title": "First", "datasets": ["toy"]}, {"title": "Second", "datasets": ["toy", "toy2", "toy3"]}]
    text = render(records, found)
    assert "| Tables | Run | ParleML vs AutoGluon |" in text
    assert "| First | 1 of 1 | 1 dataset: 1 win, 0 ties, 0 losses; lift over all datasets +66.67%" in text
    assert "| Second | 2 of 3 | 2 datasets: 1 win, 0 ties, 1 loss; lift over all datasets +0.00%" in text
    assert "| All tables, each once | 2 of 3 | 2 datasets: 1 win, 0 ties, 1 loss;" in text
    # toy2 read again as toy: the last row holds toy alone.
    found[1]["again"] = {"toy2": "toy"}
    text = render(records, found)
    assert "| All tables, each once | 1 of 2 | 1 dataset: 1 win, 0 ties, 0 losses;" in text
    assert "toy2 reads the rows of toy with other roles declared" in text
    assert "| Tables | Run |" not in render(records)                   # without groups, the report as it was


def test_two_runs_that_want_the_same_file_at_once_download_it_once(tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib
    import threading

    fetched, both = [], threading.Barrier(2)

    def fetch(url: str, part: Path) -> None:
        fetched.append(url)
        time.sleep(0.3)                                 # the second run arrives while the first still downloads
        part.write_bytes(b"table")

    monkeypatch.setattr(tabarena, "_fetch", fetch)
    dest, got = tmp_path / "cache" / "dataset.parquet", []

    def run() -> None:
        both.wait(10)
        got.append(tabarena._download("https://x/dataset.parquet", dest, sha256=hashlib.sha256(b"table").hexdigest()))

    threads = [threading.Thread(target=run) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert got == [dest, dest] and len(fetched) == 1 and dest.read_bytes() == b"table"


def test_a_run_that_needs_a_later_release_says_so_before_any_work(monkeypatch: pytest.MonkeyPatch) -> None:
    """The parleml-mli runs read their release from requirements-mli.txt and stop on an earlier or missing one."""
    monkeypatch.setattr(recording, "installed", {"parleml-mli": "0.9.1"}.get)
    with pytest.raises(SystemExit, match=r"explain_models\.py needs parleml-mli.*0\.9\.2.*parleml-mli 0\.9\.1 is "
                                         r"installed: pip install -U -r requirements-mli\.txt"):
        recording.require_release("parleml-mli", "requirements-mli.txt", "explain_models.py")
    monkeypatch.setattr(recording, "installed", {}.get)
    with pytest.raises(SystemExit, match="parleml-mli is not installed"):
        recording.require_release("parleml-mli", "requirements-mli.txt", "rules_tables.py")
    monkeypatch.setattr(recording, "installed", {"parleml-mli": "0.9.4"}.get)
    recording.require_release("parleml-mli", "requirements-mli.txt", "archetype_tables.py")
    with pytest.raises(ValueError, match="names no parleml-ml4"):
        recording.require_release("parleml-ml4", "requirements-mli.txt", "explain_models.py")
