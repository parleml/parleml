# SPDX-License-Identifier: MIT
"""Compare parleml-fe with AutoGluon's TabPrep, each feeding the same stock model, and both with that model on the
raw columns; on LightGBM, the same three again with the settings of AutoGluon's Prep LightGBM.

    pip install -r requirements-fe.txt
    python compare_fe.py
    python fe_report.py results/tabarena24-fe.jsonl

The comparison needs parleml-fe, AutoGluon and a few small packages (``requirements-fe.txt``), nothing else of
ParleML: nothing on its path imports ParleML's engine (``parleml-ml4``) or looks it up. AutoGluon's neural net needs
PyTorch besides (``pip install "torch>=2.10,<2.14"``), so it runs only when asked for (``--families neural_net``).

For every split of the suite and every model family (AutoGluon's LightGBM, XGBoost, CatBoost, random forest, extra
trees and linear model, and on request its neural net: :data:`FAMILIES`), three fits, each scored on the same
held-out rows. These three train the stock model at AutoGluon's default hyperparameters; they differ only by what the
model reads:

1. ``autogluon``: the stock model on the dataset's own columns, the reference.
2. ``autogluon-prep``: the same model with AutoGluon's TabPrep feature generators inside it
   (:func:`arms.with_tabprep`): TabPrep's feature engineering on the same model as the other arms. TabPrep
   contributes its feature generators only, with the draws of AutoGluon's Prep LightGBM, not that model's tuned
   settings.
3. ``parleml-fe``: the same model reading ``parleml_fe.FeatureEngineer``'s attributes for the family, fitted once
   ahead of AutoGluon (:mod:`fe_stage`). For the linear model and the neural net parleml-fe's output is a finished form
   (numbers filled and scaled, categories one-hot coded), which the model reads as it is, as ParleML's own engine
   reads it: AutoGluon's model with its own input preparation left out (:data:`fe_stage.FORMED`). The first two fits
   train the stock models as AutoGluon ships them.

TabPrep runs inside the model, in its own feature generators (:data:`arms.FEATURE_STAGE_KEY`), which AutoGluon fits
again in each of the 5 bag fold models on that fold model's training rows and applies to its held-out fold (the rows
its early stopping reads) and to the test rows. parleml-fe comes before the model, as a user runs it: fitted once on
the training rows ahead of AutoGluon, its folds the 5 bag folds, it plans once and fits a part of every fold on that
fold's training rows; each bag fold model reads its own fold's attributes (its training rows' as the fit made them,
every other row transformed by the fold's part: :class:`fe_stage.FeatureEngineerStage`). So neither TabPrep nor
parleml-fe gives a fold model's validation a value fitted on its own labels. parleml-fe keeps its default settings
and is told the model the arm trains, by its family name (:func:`fe_family`): ``"lightgbm_extra_trees"`` for the Prep
LightGBM's settings, the family itself for AutoGluon's stock models, every one at fixed settings (``hpo=False``).

On LightGBM three more fits hold the settings of AutoGluon's Prep LightGBM, read from AutoGluon's portfolio (few
leaves, a small learning rate, extra trees, L1 and L2 penalties: :func:`arms.prep_lightgbm_settings`), and again
differ only by what the model reads:

4. ``autogluon-prep-lightgbm-raw``: those settings on the dataset's own columns.
5. ``autogluon-prep-lightgbm``: AutoGluon's Prep LightGBM as AutoGluon ships it, TabPrep's generators with those
   settings (:func:`arms.prep_lightgbm`), the strongest LightGBM AutoGluon ships.
6. ``parleml-fe-prep-lightgbm``: those settings reading parleml-fe's attributes instead of TabPrep's.

So on LightGBM parleml-fe meets TabPrep twice on the identical model, the stock one (3 against 2) and the tuned one
TabPrep ships with (6 against 5), and the raw fits (1 and 4) tell the settings apart from the columns.

Everything else is held equal (:func:`arms.autogluon_settings`): the training rows, the same 5 bag folds for every arm
(:func:`arms.bag_folds`, one split drawn with the seed), no stack layer, no refit, no calibration, the CPUs and the
time budget. Every arm's fit time (``fit_s``) is from the training rows to the trained model: the model's training
(``model_fit_s``, TabPrep's fits in every fold model included), and for parleml-fe its one fit ahead besides; its
prediction time (``predict_s``) the whole path from the test rows to their predictions, inside which each fold model
transforms the rows. The parleml-fe fits also record parleml-fe's own seconds (:func:`fe_stage.fold_times`): its one
fit (``fe_fit_s``) and a fold model's transform of the test rows, the mean over the 5 (``fe_transform_s``). Every fit
records how many columns its model reads (``columns``): what the model trains on
after its own feature generators (TabPrep's, parleml-fe's), the mean, min and max over the bag fold models
(:func:`arms.model_columns`).

Each fit appends one JSON line to the results file (default ``results/<suite>-fe.jsonl``, ``-r<k>`` added for a
repeat other than 0): its scores, the held-out labels and predictions (so the report can resample rows), its times
and memory, and the versions and machine that made it. A relaunch skips the fits already recorded, and one with other
settings, versions or another machine into the same file is refused before any fit; a failed fit is recorded with its
error and stays a loss unless ``--retry-failed`` fits it again. ``--arms autogluon,autogluon-prep`` runs AutoGluon
arms alone (those named ``autogluon...``), where no ParleML is installed; ``fe_report.py`` reports their results file
with the parleml-fe arms'.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import shutil
import sys
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import role_tables
from arms import (
    FEATURE_STAGE_KEY,
    ROSTERS,
    Hyperparameters,
    bag_folds,
    hyperparameters,
    model_columns,
    predictions,
    prep_lightgbm,
    prep_lightgbm_settings,
    require,
    train_autogluon,
    with_tabprep,
)
from recording import (
    HERE,
    REQUIREMENTS_FE,
    append,
    check_same_run,
    exclusive,
    fe_environment,
    fit_name,
    keep_or_remove,
    key,
    progress,
    record_fit,
    recorded,
    results_file,
    work_folder,
)
from run import common_arguments, entries, header
from scoring import held_out, scores
from tabarena import Split, describe, load

__all__ = ["ARMS", "DEFAULT_FAMILIES", "FAMILIES", "FAMILY_ARMS", "FE_ARMS", "PREP_SETTINGS_ARMS", "arm_models",
           "fe_family", "fit_and_predict", "fit_one", "main"]

#: The fits of each split, in the order they run: the stock model's three, then on LightGBM the three with the Prep
#: LightGBM's settings (:data:`PREP_SETTINGS_ARMS`, :data:`FAMILY_ARMS`).
ARMS = ("autogluon", "autogluon-prep", "parleml-fe", "autogluon-prep-lightgbm-raw", "autogluon-prep-lightgbm",
        "parleml-fe-prep-lightgbm")
#: The arms with the Prep LightGBM's own settings (on the raw columns, with TabPrep as AutoGluon ships it, with
#: parleml-fe): LightGBM's alone.
PREP_SETTINGS_ARMS = ("autogluon-prep-lightgbm-raw", "autogluon-prep-lightgbm", "parleml-fe-prep-lightgbm")
#: The arms reading parleml-fe fitted ahead of AutoGluon (:mod:`fe_stage`), which record its own seconds.
FE_ARMS = ("parleml-fe", "parleml-fe-prep-lightgbm")
#: The model families: AutoGluon's LightGBM, XGBoost, CatBoost, random forest, extra trees, linear model and neural net
#: (the one-family rosters of :data:`arms.ROSTERS`, whose names are also the names parleml-fe gives these families).
FAMILIES = ("lightgbm", "xgboost", "catboost", "random_forest", "extra_trees", "linear", "neural_net")
#: The families a run fits unless told others: all but the neural net, which needs PyTorch (not in
#: ``requirements-fe.txt``) and runs only when named (``--families neural_net``).
DEFAULT_FAMILIES = tuple(family for family in FAMILIES if family != "neural_net")
#: The arms each family runs.
FAMILY_ARMS: dict[str, tuple[str, ...]] = {
    family: tuple(a for a in ARMS if a not in PREP_SETTINGS_ARMS or family == "lightgbm") for family in FAMILIES}


class _NoTorchProbe(logging.Filter):
    """AutoGluon's GPU probe logs an error on every fit where PyTorch is not installed ("Failed to import torch or
    check CUDA availability"). Without PyTorch, which ``requirements-fe.txt`` leaves out, there is no GPU to find and
    the comparison uses none, so the message is left out; AutoGluon's other messages are not touched."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "Failed to import torch" not in record.getMessage()


def main(argv: Sequence[str] | None = None) -> int:
    warnings.filterwarnings("ignore")
    if importlib.util.find_spec("torch") is None:
        logging.getLogger("autogluon.common.utils.resource_utils").addFilter(_NoTorchProbe())
    args = _arguments(argv)
    suite = json.loads(Path(args.suite).read_text(encoding="utf-8"))
    chosen = entries(suite, args.datasets)              # every argument checked before anything is written
    # AutoGluon at its pinned version, TabPrep, parleml-fe, and PyTorch for the neural net.
    require(args.arms, [ROSTERS[family] for family in args.families], REQUIREMENTS_FE.name)
    out = Path(args.out) if args.out else results_file(HERE / "results", suite["name"], "fe", args.repeat)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = fe_environment()                              # the versions, parleml-fe's code and the machine
    with exclusive(out):
        check_same_run(out, args.arms, vars(args), env, REQUIREMENTS_FE)
        work = work_folder(out)
        done = recorded(out, retry_failed=args.retry_failed)
        for entry in chosen:
            for fold in args.folds:
                todo = [(family, arm) for family in args.families for arm in args.arms if arm in FAMILY_ARMS[family]
                        and key(header(entry, fold, family, arm, args, env)) not in done]
                if not todo:
                    continue
                split = load_split(suite, entry, fold, Path(args.cache), args.repeat)
                for family, arm in todo:
                    record = fit_one(arm, family, split, header(entry, fold, family, arm, args, env), args=args,
                                     work=work)
                    append(out, record, REQUIREMENTS_FE)
                    log = work / f"{fit_name(split.name, args.repeat, fold, family, arm)}.log"
                    print(progress(split.name, fold, family, arm, split.metric, record, log), flush=True)
    return 0


def load_split(suite: Mapping[str, Any], entry: Mapping[str, Any], fold: int, cache: Path, repeat: int) -> Split:
    """Fold ``fold`` of ``entry``, by the suite's loader. A table of a suite with roles (:mod:`role_tables`) carries
    them: parleml-fe is told what its text, token, code and messy columns are, as a user of the library declares
    them, while the AutoGluon arms read the same columns raw and apply AutoGluon's own type inference."""
    if not role_tables.declares_roles(suite):
        return load(entry, fold, cache, repeat=repeat)
    return role_tables.library_split(role_tables.load(entry, fold, cache, repeat=repeat))


def fe_family(arm: str, family: str) -> str:
    """parleml-fe's name of the model ``arm`` trains on ``family``: ``"lightgbm_extra_trees"`` for the Prep LightGBM's
    settings (a regularized LightGBM: few leaves, extra trees, L1 and L2), else ``family`` (AutoGluon's stock model)."""
    return "lightgbm_extra_trees" if arm == "parleml-fe-prep-lightgbm" else family


def arm_models(arm: str, family: str, split: Split, *, seed: int, ahead: str | None = None) -> Hyperparameters:
    """The models ``arm`` trains on ``family``, as AutoGluon's ``hyperparameters``: the stock model at AutoGluon's
    defaults or with the Prep LightGBM's settings, on the raw columns, with TabPrep's feature generators inside it, or
    reading the parleml-fe fitted ahead (``ahead``, the key :func:`fe_stage.fit_ahead` returned) through its own
    feature generator (:func:`fe_stage.stage`, none of TabPrep's generators). With parleml-fe, the linear model and the
    neural net are AutoGluon's own reading parleml-fe's form as it is (:data:`fe_stage.FORMED`, the model's class in
    place of its key)."""
    if arm not in FAMILY_ARMS.get(family, ()):
        raise ValueError(f"no arm {arm!r} on {family}; its arms are {', '.join(FAMILY_ARMS.get(family, ARMS))}")
    roster = ROSTERS[family]
    if arm == "autogluon":
        # 1. The stock model on the raw columns.
        return hyperparameters("autogluon", roster, seed)
    if arm == "autogluon-prep":
        # 2. The same stock model with AutoGluon's TabPrep feature generators inside it.
        return with_tabprep(roster, seed)
    if arm == "autogluon-prep-lightgbm-raw":
        # 4. The Prep LightGBM's settings on the raw columns.
        return {"GBM": [prep_lightgbm_settings(seed)]}
    if arm == "autogluon-prep-lightgbm":
        # 5. AutoGluon's Prep LightGBM as it ships: TabPrep's generators and that model's own settings.
        return {"GBM": [prep_lightgbm(seed)]}
    # 3 and 6. The stock model, or the Prep LightGBM's settings in place of TabPrep, reading the parleml-fe fitted
    # ahead; the linear model and the neural net read its form as it is.
    from fe_stage import FORMED, stage

    if ahead is None:
        raise ValueError(f"the arm {arm!r} reads parleml-fe fitted ahead of AutoGluon (fe_stage.fit_ahead): none given")
    inside = stage(fe_family(arm, family), ahead)
    models = ({"GBM": [prep_lightgbm_settings(seed)]} if arm == "parleml-fe-prep-lightgbm"
              else hyperparameters("autogluon", roster, seed))
    return {FORMED.get(key, key): [{**model, FEATURE_STAGE_KEY: inside} for model in each]
            for key, each in models.items()}


def fit_and_predict(arm: str, family: str, split: Split, *, path: Path, seed: int, cpus: int,
                    time_limit: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit ``arm`` with ``family``'s model on the split's training rows; its predictions on the test rows (values,
    or class probabilities in class-code order), the seconds each step took, for a parleml-fe arm parleml-fe's own
    per fold model (:func:`fe_stage.fold_times`), and the columns the model reads (``columns``: the mean, min and max
    over its bag fold models, :func:`arms.model_columns`)."""
    if arm not in FAMILY_ARMS.get(family, ()):
        raise ValueError(f"no arm {arm!r} on {family}; its arms are {', '.join(FAMILY_ARMS.get(family, ARMS))}")
    X_test = split.test.drop(columns=[split.target])
    # One split of the training rows into 5 folds, the same for every arm: AutoGluon bags on it, TabPrep's feature
    # generators fit in each fold model on its four training folds, and parleml-fe is fitted on these folds ahead.
    folds = bag_folds(split.train[split.target], split.task, seed)
    times: dict[str, Any] = {}
    ahead = None
    if arm in FE_ARMS:
        from fe_stage import fit_ahead

        # parleml-fe before the model, once: its stage finds a row by its label, so the test rows follow the
        # training rows' labels (the predictions keep the test rows' order).
        X_test = X_test.set_axis(pd.RangeIndex(len(split.train), len(split.train) + len(X_test)))
        ahead = fit_ahead(fe_family(arm, family), split, folds, X_test, seed=seed, cpus=cpus)
    models = arm_models(arm, family, split, seed=seed, ahead=ahead)
    started = time.perf_counter()
    predictor = train_autogluon(models, split, split.train, path=str(path), seed=seed, cpus=cpus,
                                time_limit=time_limit, folds=folds)
    times["model_fit_s"] = round(time.perf_counter() - started, 1)
    times["fit_s"] = times["model_fit_s"]           # TabPrep's feature generators fit inside the model's training
    started = time.perf_counter()
    pred = predictions(predictor, X_test, split)
    times["model_predict_s"] = round(time.perf_counter() - started, 3)
    # The whole path from the test rows to their predictions, the same span for every arm: each fold model's own
    # feature generators (TabPrep's, parleml-fe's fold part) transform the rows inside the model's predictions.
    times["predict_s"] = times["model_predict_s"]
    # After the timings: the columns the model reads after its own feature generators, and parleml-fe's seconds.
    ((name, model),) = model_columns(predictor).items()             # the arm's one model, the ensemble aside
    if arm in FE_ARMS:
        times.update(_fe_times(predictor, name, X_test))
        times["fit_s"] = round(times["model_fit_s"] + times["fe_fit_s"], 1)     # parleml-fe's fit, then the model's
    return pred, {**times, "columns": {k: v for k, v in model.items() if k != "family"}}


def _fe_times(predictor: Any, model: str, X_test: Any) -> dict[str, float]:
    """parleml-fe's own seconds (:func:`fe_stage.fold_times`), imported only where a parleml-fe arm runs."""
    from fe_stage import fold_times

    return fold_times(predictor, model, X_test)


def fit_one(arm: str, family: str, split: Split, record: dict[str, Any], *, args: argparse.Namespace,
            work: Path) -> dict[str, Any]:
    """One fit as a record (``record`` says what the fit is), trained in ``work``. A fit that fails is recorded with
    its error, never raised (:func:`recording.record_fit`)."""
    name = fit_name(split.name, args.repeat, record["fold"], family, arm)
    path = work / name
    shutil.rmtree(path, ignore_errors=True)

    def fit_and_score(_: dict[str, Any]) -> dict[str, Any]:
        pred, measured = fit_and_predict(arm, family, split, path=path, seed=args.seed, cpus=args.cpus,
                                         time_limit=args.time_limit)
        y = split.test[split.target].to_numpy()
        return {**scores(split.task, split.metric, y, pred), **measured, "test_y": y.tolist(),
                "test_pred": held_out(split.task, pred).tolist()}

    try:
        # What parleml-fe was told of a table with roles, as run.py records it for ParleML's arm.
        roles = {"roles": {role: list(columns) for role, columns in split.roles.items()}} if split.roles else {}
        return record_fit({**record, **describe(split), **roles}, work / f"{name}.log", fit_and_score)
    finally:
        keep_or_remove(path, args.keep_models, name)


def _names(allowed: Sequence[str], what: str) -> Callable[[str], list[str]]:
    """A parser of comma-separated names out of ``allowed`` (each once, in ``allowed``'s order)."""
    def parse(text: str) -> list[str]:
        names = set(text.split(","))
        if names - set(allowed):
            raise argparse.ArgumentTypeError(f"no {what} {', '.join(sorted(names - set(allowed)))}; the {what}s are "
                                             f"{', '.join(allowed)}")
        return [name for name in allowed if name in names]

    return parse


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--families", type=_names(FAMILIES, "family"), default=list(DEFAULT_FAMILIES),
                        help=f"comma-separated model families of {','.join(FAMILIES)} (default: "
                             f"{','.join(DEFAULT_FAMILIES)}; neural_net needs PyTorch)")
    parser.add_argument("--arms", type=_names(ARMS, "arm"), default=list(ARMS),
                        help=f"comma-separated arms (default: {','.join(ARMS)}; {', '.join(PREP_SETTINGS_ARMS)} on "
                             "LightGBM only); the autogluon... arms need no ParleML")
    common_arguments(parser, time_limit_help="seconds for each model's training (default: %(default)s)",
                     out_help="the results file (default: results/<suite>-fe.jsonl, with -r<k> for a repeat other "
                              "than 0)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    sys.exit(main())
