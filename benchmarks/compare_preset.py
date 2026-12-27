# SPDX-License-Identifier: MIT
"""ParleML's feature engineering in front of an AutoGluon preset, against the preset run alone.

    python compare_preset.py --datasets maternal_health_risk,qsar-biodeg
    python preset_report.py results/tabarena24-preset-best_quality.jsonl

Two fits of each split, on the same training rows, scored on the same held-out rows:

``autogluon``
    AutoGluon's preset as a user runs it: ``TabularPredictor.fit(presets=...)`` under the time limit.
``parleml``
    ParleML's AutoGluon template (``presets.autogluon(...)``) on the same preset: AutoGluon's list of model
    configurations and its rules for combining them, with ParleML's feature engineering in front of the model
    families ParleML has feature engineering for.

Unlike :mod:`run`, nothing of the systems is held equal beyond the data, the metric, the seed, the CPUs and no GPU:
each arm is the system as it ships, bagging, stacking and refit as the preset sets them. The time limit is the time
AutoGluon gives the preset's own models. ParleML's template plans its feature engineering before that time starts
and gives AutoGluon's training more of it, since a model with feature engineering trains slower than AutoGluon's own
model of the same configuration; so its fit is the longer one, and every record says how long: the seconds
AutoGluon's training had (``training_s``), the seconds of the planning before it (``planning_s``, ParleML's arm) and
the seconds of the whole fit (``fit_s``).

Each fit appends one record to ``--out`` (default ``results/<suite>-preset-<preset>.jsonl``), as :mod:`run` does:
the dataset, the split, the arm, its score on the held-out rows, the held-out labels and predictions (so
``preset_report.py`` can resample rows for both arms together), the model it shipped, how many models it trained
(``models_trained``), the share of the shipped blend's weight that tree models carry (``tree_weight``,
:func:`tree_weight`), the times above, the time its predictions on the held-out rows take with its models in memory
(``predict_s``, :func:`predict_seconds`), and the versions and machine that made it. A relaunch skips the fits
already recorded; a fit that fails is recorded with its exception's type. The preset's models need AutoGluon with all
its extras (``requirements-preset.txt``), and the first record writes the packages those requirements reach beside
the results file.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
import time
import warnings
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from arms import METRIC_NAMES, TASKS, predictions, require
from recording import (
    HARNESS_VERSION,
    HERE,
    append,
    check_same_run,
    environment,
    exclusive,
    fit_name,
    keep_or_remove,
    key,
    progress,
    record_fit,
    recorded,
    results_file,
    timed,
    work_folder,
)
from run import DEFAULT_SUITE, entries, identity, parse_folds, use
from scoring import held_out, scores, stored
from tabarena import DEFAULT_CACHE, Split, describe, load

if TYPE_CHECKING:
    from autogluon.tabular import TabularPredictor

__all__ = ["ARMS", "DEFAULT_PRESET", "REQUIREMENTS_PRESET", "TREES", "PresetFit", "blend_weights", "fit", "main",
           "predict_seconds", "run_one", "tree_weight"]

#: The arms, in the order a run fits them on each split.
ARMS = ("autogluon", "parleml")
#: The preset both arms train, the one ParleML's AutoGluon template starts on.
DEFAULT_PRESET = "best_quality"
#: The published comparison's fold, seed and time limit: fold 0 of a table, and the hour AutoGluon gives its presets.
DEFAULT_FOLDS = (0,)
DEFAULT_SEED = 0
DEFAULT_TIME_LIMIT = 3600
#: CPUs each fit may use: all of the machine's.
DEFAULT_CPUS = os.cpu_count() or 1
#: What this comparison installs: ParleML's engine and AutoGluon with every model of its presets.
REQUIREMENTS_PRESET = HERE / "requirements-preset.txt"
#: The start of the AutoGluon name of every tree model, whichever arm trained it and on whichever stack layer.
TREES = ("LightGBM", "CatBoost", "XGBoost", "RandomForest", "ExtraTrees")
#: The calls :func:`predict_seconds` times after a first one that loads nothing more.
PREDICT_CALLS = 3


@dataclass
class PresetFit:
    """A fitted arm: what predicts (AutoGluon's ``TabularPredictor``, or ParleML's fitted pipeline), AutoGluon's
    predictor inside it, the seconds AutoGluon's training had, and the seconds of the planning before it (ParleML's
    arm)."""

    model: Any
    predictor: TabularPredictor
    training_s: float
    planning_s: float | None = None


def main(argv: Sequence[str] | None = None) -> int:
    warnings.filterwarnings("ignore")
    args = _arguments(argv)
    suite = json.loads(Path(args.suite).read_text(encoding="utf-8"))
    arms = args.arms.split(",") if args.arms else list(ARMS)
    if set(arms) - set(ARMS):
        raise SystemExit(f"the arms are {', '.join(ARMS)}")
    chosen = entries(suite, args.datasets)              # every argument checked before anything is written
    require(arms, requirements=REQUIREMENTS_PRESET.name)
    out = Path(args.out) if args.out else results_file(HERE / "results", suite["name"], f"preset-{args.preset}",
                                                       args.repeat)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = environment()
    with exclusive(out):
        check_same_run(out, arms, vars(args), env, REQUIREMENTS_PRESET)
        work = work_folder(out)
        done = recorded(out, retry_failed=args.retry_failed)
        for entry in chosen:
            for fold in args.folds:
                todo = [arm for arm in arms if key(header(entry, fold, arm, args, env)) not in done]
                if not todo:
                    continue
                split = load(entry, fold, Path(args.cache), repeat=args.repeat)
                for arm in todo:
                    record = run_one(arm, args, split, header(entry, fold, arm, args, env), work)
                    append(out, record, REQUIREMENTS_PRESET)
                    log = work / f"{fit_name(split.name, args.repeat, fold, args.preset, arm)}.log"
                    print(progress(split.name, fold, args.preset, arm, split.metric, record, log), flush=True)
    return 0


def header(entry: Mapping[str, Any], fold: int, arm: str, args: argparse.Namespace,
           env: Mapping[str, Any]) -> dict[str, Any]:
    """What a fit is, before it runs, in the fields of :func:`run.header`: the preset stands where the roster does."""
    revision, digest = identity(entry)
    return {"harness": HARNESS_VERSION, "dataset": entry["name"], "revision": revision,
            "table_sha256": digest, "repeat": args.repeat, "fold": fold, "roster": args.preset,
            "arm": arm, "seed": args.seed, "cpus": args.cpus, "time_limit": args.time_limit, **env, **use(entry)}


def fit(arm: str, preset: str, split: Split, *, path: str, seed: int, cpus: int, time_limit: int) -> PresetFit:
    """``arm`` fitted on the training rows of ``split``."""
    fitters: dict[str, Callable[..., PresetFit]] = {"autogluon": _fit_autogluon, "parleml": _fit_parleml}
    return fitters[arm](preset, split, path=path, seed=seed, cpus=cpus, time_limit=time_limit)


def _fit_autogluon(preset: str, split: Split, *, path: str, seed: int, cpus: int, time_limit: int) -> PresetFit:
    from autogluon.tabular import TabularPredictor

    predictor = TabularPredictor(label=split.target, problem_type=split.task,
                                 eval_metric=METRIC_NAMES[split.metric][0], path=path, verbosity=0,
                                 learner_kwargs={"random_state": seed})
    predictor.fit(split.train, presets=preset, num_cpus=cpus, num_gpus=0, time_limit=time_limit)
    return PresetFit(predictor, predictor, float(time_limit))


def _fit_parleml(preset: str, split: Split, *, path: str, seed: int, cpus: int, time_limit: int) -> PresetFit:
    import parleml_ml4
    from parleml_ml4 import Tasks
    from parleml_ml4.config import presets
    from parleml_ml4.contracts.autogluon_presets import preset_training_seconds
    from parleml_ml4.contracts.metrics import EvalMetric

    cfg = presets.autogluon(preset)                      # the AutoGluon template, as a user starts from it
    cfg.ml_task = Tasks[TASKS[split.task]]
    cfg.eval_metric = EvalMetric[METRIC_NAMES[split.metric][1]]
    cfg.data.target_column = split.target
    cfg.data.num_features = list(split.numeric)
    cfg.data.cat_features = list(split.categorical)
    cfg.data.time_domain = list(split.dates)
    cfg.execution.seed, cfg.execution.n_jobs, cfg.execution.device = seed, cpus, "cpu"
    cfg.engine.time_limit, cfg.engine.verbosity = time_limit, 0
    pipeline = parleml_ml4.AutoSupervised(cfg).fit(split.train, path=path)
    costs = pipeline.planning_costs
    return PresetFit(pipeline, pipeline.predictor,
                     float(preset_training_seconds(time_limit, feature_engineering=True)),
                     None if costs is None else round(float(costs.seconds), 1))


def blend_weights(predictor: TabularPredictor, name: str) -> dict[str, float]:
    """The weight the model ``name`` gives each model it blends: for AutoGluon's weighted ensemble the mean of its
    fold blends' weights (AutoGluon's public ``model_info``), for any other model itself at 1."""
    if "WeightedEnsemble" not in name:
        return {name: 1.0}
    blends = list(predictor.model_info(name)["children_info"].values())
    weights: dict[str, float] = defaultdict(float)
    for blend in blends:
        for member, weight in blend["model_weights"].items():
            weights[str(member)] += float(weight) / len(blends)
    return dict(weights)


def tree_weight(weights: Mapping[str, float]) -> float:
    """The share of a blend's weight on tree models (:data:`TREES`), between 0 and 1."""
    return sum(w for name, w in weights.items() if name.startswith(TREES)) / sum(weights.values())


def predict_seconds(fitted: PresetFit, X: pd.DataFrame, split: Split) -> float:
    """The seconds the fitted arm takes to predict ``X`` with its models in memory: the median of
    :data:`PREDICT_CALLS` calls after a first one, feature engineering and every bag fold model included."""
    fitted.predictor.persist()
    try:
        predictions(fitted.model, X, split)
        seconds = []
        for _ in range(PREDICT_CALLS):
            started = time.perf_counter()
            predictions(fitted.model, X, split)
            seconds.append(time.perf_counter() - started)
    finally:
        fitted.predictor.unpersist()
    return round(statistics.median(seconds), 2)


def run_one(arm: str, args: argparse.Namespace, split: Split, record: Mapping[str, Any],
            work: Path) -> dict[str, Any]:
    """One fit of ``arm`` on one split, as a record (``record`` says what the fit is), trained in ``work``. A fit
    that fails is recorded with its error, never raised (:func:`recording.record_fit`)."""
    name = fit_name(split.name, args.repeat, record["fold"], args.preset, arm)
    path = work / name
    shutil.rmtree(path, ignore_errors=True)
    X, y = split.test.drop(columns=[split.target]), split.test[split.target].to_numpy()

    def fit_and_score(times: dict[str, Any]) -> dict[str, Any]:
        fitted = timed(times, "fit_s", 1, lambda: fit(arm, args.preset, split, path=str(path), seed=args.seed,
                                                       cpus=args.cpus, time_limit=args.time_limit))
        pred = predictions(fitted.model, X, split)
        shipped = str(fitted.predictor.model_best)
        result = {**scores(split.task, split.metric, y, pred), "test_y": y.tolist(),
                  "test_pred": stored(held_out(split.task, pred)), "shipped": shipped,
                  "models_trained": len(fitted.predictor.model_names()),
                  "tree_weight": round(tree_weight(blend_weights(fitted.predictor, shipped)), 4),
                  "training_s": fitted.training_s, "predict_s": predict_seconds(fitted, X, split)}
        if fitted.planning_s is not None:
            result["planning_s"] = fitted.planning_s
        return result

    try:
        return record_fit({**record, **describe(split)}, work / f"{name}.log", fit_and_score)
    finally:
        keep_or_remove(path, args.keep_models, name)


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--suite", default=str(DEFAULT_SUITE),
                        help=f"a suite file in suites/ (default: {DEFAULT_SUITE.relative_to(HERE).as_posix()})")
    parser.add_argument("--preset", default=DEFAULT_PRESET,
                        help="the AutoGluon preset both arms train (default: %(default)s)")
    parser.add_argument("--arms", help=f"comma-separated arms (default: {','.join(ARMS)})")
    parser.add_argument("--datasets", help="comma-separated dataset names (default: the whole suite)")
    parser.add_argument("--repeat", type=int, default=0, help="TabArena's repeat of the splits (default: %(default)s)")
    parser.add_argument("--folds", type=parse_folds, default=list(DEFAULT_FOLDS),
                        help=f"TabArena folds (default: {','.join(map(str, DEFAULT_FOLDS))})")
    parser.add_argument("--out", help="the results file (default: results/<suite>-preset-<preset>.jsonl, with -r<k> "
                                      "for a repeat other than 0)")
    parser.add_argument("--cpus", type=int, default=DEFAULT_CPUS, help="CPUs each fit may use (default: all)")
    parser.add_argument("--time-limit", type=int, default=DEFAULT_TIME_LIMIT,
                        help="seconds AutoGluon gives the preset's own models (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="(default: %(default)s)")
    parser.add_argument("--retry-failed", action="store_true", help="fit again the fits recorded as failed")
    parser.add_argument("--cache", default=str(DEFAULT_CACHE), help="where the datasets are downloaded")
    parser.add_argument("--keep-models", help="keep each fit's models under this folder, as "
                                              "<dataset>-fold<k>-<preset>-<arm> (default: removed once scored)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    sys.exit(main())
