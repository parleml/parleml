# SPDX-License-Identifier: MIT
"""Compare parleml-fe with AutoGluon's TabPrep, each feeding the same stock model, and both with that model on the
raw columns; on LightGBM, the same three again with the settings of AutoGluon's Prep LightGBM.

    pip install -r requirements-fe.txt
    python compare_fe.py
    python fe_report.py results/tabarena24-fe.jsonl

The comparison needs parleml-fe, AutoGluon, PyTorch (for AutoGluon's neural net) and a few small packages
(``requirements-fe.txt``), nothing else of ParleML: nothing on its path imports ParleML's engine (``parleml-ml4``) or
looks it up.

For every split of the suite and every model family (AutoGluon's LightGBM, XGBoost, CatBoost, random forest, extra
trees, linear model and neural net: :data:`FAMILIES`), three fits, each scored on the same held-out rows. These three
train the stock model at AutoGluon's default hyperparameters; they differ only by what the model reads (and, for
the linear model and the neural net, by who prepares those columns for the model, as said below):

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
LightGBM's settings, the family itself for AutoGluon's stock models, every one at fixed settings.

On LightGBM three more fits hold the settings of AutoGluon's Prep LightGBM, read from AutoGluon's portfolio (few
leaves, a small learning rate, extra trees, L1 and L2 penalties: :func:`arms.prep_lightgbm_settings`), and again
differ only by what the model reads:

4. ``autogluon-prep-lightgbm-raw``: those settings on the dataset's own columns.
5. ``autogluon-prep-lightgbm``: AutoGluon's Prep LightGBM as AutoGluon ships it, TabPrep's generators with those
   settings (:func:`arms.prep_lightgbm`), the strongest LightGBM AutoGluon ships.
6. ``parleml-fe-prep-lightgbm``: those settings reading parleml-fe's attributes instead of TabPrep's.

So on LightGBM parleml-fe meets TabPrep twice on the identical model, the stock one (3 against 2) and the tuned one
TabPrep ships with (6 against 5), and the raw fits (1 and 4) tell the settings apart from the columns.

Beside the families, a reference model is fitted when named in ``--families``, never by default
(:data:`REFERENCE_MODELS`): ``tabpfn``, TabPFN-3, a tabular foundation model, through AutoGluon's own model of it
(``TABPFN-3``) at AutoGluon's defaults. Its arms (:data:`FAMILY_ARMS`) are two:

- ``autogluon``: the model on the dataset's own columns, a reference for perspective beside the families.
- ``parleml-fe``: the same model reading ``parleml_fe.FeatureEngineer``'s attributes for a foundation model
  (``family="foundation"``: the declared columns as they are, with the content of the text, date, code, domain and
  messy columns), fitted ahead of AutoGluon on the bag folds as for the families, at parleml-fe's defaults. It needs a
  parleml-fe with that family (:data:`FOUNDATION_RELEASE` or later), checked before any fit
  (:func:`require_foundation`). On a table where parleml-fe builds no column for a foundation model its output is the
  table's own columns, which the ``autogluon`` arm reads: the arm is recorded as skipped, with the reason
  (:data:`UNCHANGED`), and no model is fitted for it.

There is no TabPrep arm for a foundation model: TabPrep is built for tree models. ``--arms autogluon`` fits the
reference alone, as before this harness had its ``parleml-fe`` arm. The model needs a GPU and AutoGluon's ``tabpfn``
extra, both checked before any fit (:func:`require_references`), and it trains with AutoGluon's own GPU setting in
place of no GPU. As AutoGluon ships it, its bag fits the 5 bag folds and then one model on all training rows (the
model's own ``refit_folds``), which in the ``parleml-fe`` arm reads the training rows' attributes as parleml-fe's fit
made them (:mod:`fe_stage`). A table beyond the limits AutoGluon's model declares (its rows, columns or classes) is
recorded as skipped in both arms, with the reason, and not fitted (:func:`beyond_limits`).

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
error and stays a loss unless ``--retry-failed`` fits it again. A second run into a file a run is writing is refused
too, unless a driver runs them as parts of one run (``--part``), each on fits of its own.
``--arms autogluon,autogluon-prep`` runs AutoGluon arms alone (those named ``autogluon...``), where no ParleML is
installed; ``fe_report.py`` reports their results file with the parleml-fe arms'.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import re
import shutil
import sys
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import role_tables
from arms import (
    AUTOGLUON_VERSION,
    FEATURE_STAGE_KEY,
    ROSTERS,
    Hyperparameters,
    Roster,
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
    installed,
    keep_or_remove,
    key,
    progress,
    record_fit,
    recorded,
    results_file,
    work_folder,
)
from run import common_arguments, entries, header
from scoring import held_out, scores, stored
from suite_sets import fetched, read_suite
from tabarena import Split, describe, load

__all__ = ["ARMS", "DEFAULT_FAMILIES", "FAMILIES", "FAMILY_ARMS", "FE_ARMS", "FOUNDATION_FAMILY", "FOUNDATION_RELEASE",
           "MODELS", "PREP_SETTINGS_ARMS", "REFERENCE_MODELS", "UNCHANGED", "VARIANT_ARM", "NothingBuilt", "Reference",
           "arm_models", "arms_of", "beyond_limits", "builds_nothing", "fe_family", "fit_and_predict", "fit_one",
           "main", "model_limits", "read_variant", "require_foundation", "require_references"]

#: The fits of each split, in the order they run: the stock model's three, then on LightGBM the three with the Prep
#: LightGBM's settings (:data:`PREP_SETTINGS_ARMS`, :data:`FAMILY_ARMS`).
ARMS = ("autogluon", "autogluon-prep", "parleml-fe", "autogluon-prep-lightgbm-raw", "autogluon-prep-lightgbm",
        "parleml-fe-prep-lightgbm")
#: The arms with the Prep LightGBM's own settings (on the raw columns, with TabPrep as AutoGluon ships it, with
#: parleml-fe): LightGBM's alone.
PREP_SETTINGS_ARMS = ("autogluon-prep-lightgbm-raw", "autogluon-prep-lightgbm", "parleml-fe-prep-lightgbm")
#: The arm of a variant (``--variant-file``, ``--variant``): the stock model reading parleml-fe with some of its
#: settings changed, fitted into a results file of its own and compared with the ``parleml-fe`` arm (its defaults)
#: and the raw columns of the main file (``fe_report.py``). Never part of a run without ``--variant``.
VARIANT_ARM = "parleml-fe-variant"
#: The arms reading parleml-fe fitted ahead of AutoGluon (:mod:`fe_stage`), which record its own seconds.
FE_ARMS = ("parleml-fe", "parleml-fe-prep-lightgbm", VARIANT_ARM)
#: The model families: AutoGluon's LightGBM, XGBoost, CatBoost, random forest, extra trees, linear model and neural net
#: (the one-family rosters of :data:`arms.ROSTERS`, whose names are also the names parleml-fe gives these families).
FAMILIES = ("lightgbm", "xgboost", "catboost", "random_forest", "extra_trees", "linear", "neural_net")
#: The families a run fits unless told others: every one. A reference model (:data:`REFERENCE_MODELS`) runs only when
#: named.
DEFAULT_FAMILIES = FAMILIES


@dataclass(frozen=True)
class Reference:
    """A tabular foundation model shown beside the families: AutoGluon's own model of it (its ``hyperparameters`` key
    and its name), fitted at AutoGluon's defaults on the raw columns and reading parleml-fe's attributes for a
    foundation model, and the AutoGluon extra and the package it needs."""

    key: str
    title: str
    extra: str
    package: str


#: The reference models, by their names in ``--families``: TabPFN-3, the newest TabPFN AutoGluon 1.6.3 ships a model
#: of (``TABPFN-3``, ``autogluon.tabular[tabpfn]``).
REFERENCE_MODELS: dict[str, Reference] = {"tabpfn": Reference("TABPFN-3", "TabPFN-3", "tabpfn", "tabpfn")}
#: Each family's and each reference's model, as AutoGluon's ``hyperparameters``: a reference's at AutoGluon's defaults.
MODELS: dict[str, Roster] = {**{family: ROSTERS[family] for family in FAMILIES},
                             **{name: Roster({ref.key: [{}]}, ()) for name, ref in REFERENCE_MODELS.items()}}
#: The arms each family runs; a reference runs the raw columns and parleml-fe's attributes for a foundation model, no
#: TabPrep (it is built for tree models).
FAMILY_ARMS: dict[str, tuple[str, ...]] = {
    **{family: tuple(a for a in ARMS if a not in PREP_SETTINGS_ARMS or family == "lightgbm") for family in FAMILIES},
    **dict.fromkeys(REFERENCE_MODELS, ("autogluon", "parleml-fe"))}
#: parleml-fe's family for a tabular foundation model, the one a reference's ``parleml-fe`` arm is fitted for, and the
#: first parleml-fe release that has it.
FOUNDATION_FAMILY = "foundation"
FOUNDATION_RELEASE = "0.9.2"
#: Why a reference's ``parleml-fe`` arm is not fitted on a table where parleml-fe builds no column for a foundation
#: model (:func:`builds_nothing`).
UNCHANGED = ("parleml-fe builds no column for a foundation model on this table (no text, date, code, domain or messy "
             "column to read): its output is the table's own columns, which the autogluon arm reads")


class NothingBuilt(Exception):
    """parleml-fe, fitted for a foundation model, built no column on the table (:func:`builds_nothing`): the arm is
    recorded as skipped (:data:`UNCHANGED`), never as a failure."""


def arms_of(family: str) -> tuple[str, ...]:
    """The arms that can run on ``family``: its arms (:data:`FAMILY_ARMS`), and a variant's on a model family."""
    return (*FAMILY_ARMS.get(family, ()), *((VARIANT_ARM,) if family in FAMILIES else ()))


def read_variant(path: str | Path, name: str) -> dict[str, Any]:
    """The variant ``name`` of the variant file ``path`` (``{"variants": {name: {"section.setting": value}}}``) as
    its fits record it: its name, its settings and their digest, which keys its fits (:func:`recording.key`)."""
    variants = json.loads(Path(path).read_text(encoding="utf-8")).get("variants") or {}
    if name not in variants:
        raise SystemExit(f"{Path(path).name} has no variant {name!r}; its variants: {', '.join(variants) or 'none'}")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name) or not variants[name]:
        raise SystemExit(f"{Path(path).name}: a variant is named in lower-case letters, digits and dashes, and "
                         "changes at least one setting")
    settings = dict(variants[name])
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]
    return {"variant": name, "fe_settings": settings, "fe_settings_sha256": digest}


class _NoTorchProbe(logging.Filter):
    """AutoGluon's GPU probe logs an error on every fit where PyTorch is not installed ("Failed to import torch or
    check CUDA availability"). Without PyTorch (a run of the families but the neural net, where it is not installed)
    there is no GPU to find and the comparison uses none, so the message is left out; AutoGluon's other messages are
    not touched."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "Failed to import torch" not in record.getMessage()


def main(argv: Sequence[str] | None = None) -> int:
    warnings.filterwarnings("ignore")
    if importlib.util.find_spec("torch") is None:
        logging.getLogger("autogluon.common.utils.resource_utils").addFilter(_NoTorchProbe())
    args = _arguments(argv)
    variant = read_variant(args.variant_file, args.variant) if args.variant else {}
    if variant:
        from fe_stage import fe_config

        fe_config(variant["fe_settings"])               # a setting this parleml-fe has not stops the run here
        args.arms = [VARIANT_ARM]
    suite = read_suite(Path(args.suite))
    # Every argument checked before anything is written.
    chosen = fetched(entries(suite, args.datasets), Path(args.cache), skip=args.skip_unfetched)
    # AutoGluon at its pinned version, TabPrep, parleml-fe, PyTorch for the neural net, and what a reference needs.
    require(args.arms, [MODELS[family] for family in args.families], REQUIREMENTS_FE.name)
    require_references(args.families)
    require_foundation(args.families, args.arms)
    name = f"fe-{variant['variant']}" if variant else "fe"
    out = Path(args.out) if args.out else results_file(HERE / "results", suite["name"], name, args.repeat)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = fe_environment()                              # the versions, parleml-fe's code and the machine
    with exclusive(out, args.part):
        check_same_run(out, args.arms, {**vars(args), **variant}, env, REQUIREMENTS_FE)
        work = work_folder(out, args.part)
        done = recorded(out, retry_failed=args.retry_failed)
        for entry in chosen:
            for fold in args.folds:
                todo = [(family, arm) for family in args.families for arm in args.arms if arm in arms_of(family)
                        and key({**header(entry, fold, family, arm, args, env), **variant}) not in done]
                if not todo:
                    continue
                split = load_split(suite, entry, fold, Path(args.cache), args.repeat)
                for family, arm in todo:
                    record = fit_one(arm, family, split, {**header(entry, fold, family, arm, args, env), **variant},
                                     args=args, work=work)
                    append(out, record, REQUIREMENTS_FE)
                    log = work / f"{fit_name(split.name, args.repeat, fold, family, arm)}.log"
                    print(progress(split.name, fold, family, arm, split.metric, record, log), flush=True)
    return 0


def load_split(suite: Mapping[str, Any], entry: Mapping[str, Any], fold: int, cache: Path, repeat: int) -> Split:
    """Fold ``fold`` of ``entry``, by the suite's loader. A table of a suite with roles (:mod:`role_tables`) carries
    them: parleml-fe is told what its text, token, code and messy columns and its domains are, as a user of the
    library declares them, while the AutoGluon arms read the same columns raw and apply AutoGluon's own type
    inference."""
    if not role_tables.declares_roles(suite, entry):
        return load(entry, fold, cache, repeat=repeat)
    return role_tables.library_split(role_tables.load(entry, fold, cache, repeat=repeat))


def fe_family(arm: str, family: str) -> str:
    """parleml-fe's name of the model ``arm`` trains on ``family``: ``"lightgbm_extra_trees"`` for the Prep LightGBM's
    settings (a regularized LightGBM: few leaves, extra trees, L1 and L2), ``"foundation"`` for a reference model (a
    tabular foundation model, :data:`FOUNDATION_FAMILY`), else ``family`` (AutoGluon's stock model)."""
    if family in REFERENCE_MODELS:
        return FOUNDATION_FAMILY
    return "lightgbm_extra_trees" if arm == "parleml-fe-prep-lightgbm" else family


def builds_nothing(ahead: str) -> bool:
    """Whether the parleml-fe fitted ahead (the key :func:`fe_stage.fit_ahead` returned) built no column: every
    attribute it made for its family is a declared column, as it is (``FeatureEngineer.attributes_``)."""
    from fe_stage import _ahead

    run = _ahead(ahead)
    return all(a.origin == "declared" for a in run.engineer.attributes_[run.family].attributes)


def arm_models(arm: str, family: str, split: Split, *, seed: int, ahead: str | None = None) -> Hyperparameters:
    """The models ``arm`` trains on ``family``, as AutoGluon's ``hyperparameters``: the stock model at AutoGluon's
    defaults or with the Prep LightGBM's settings, on the raw columns, with TabPrep's feature generators inside it, or
    reading the parleml-fe fitted ahead (``ahead``, the key :func:`fe_stage.fit_ahead` returned) through its own
    feature generator (:func:`fe_stage.stage`, none of TabPrep's generators). With parleml-fe, the linear model and the
    neural net are AutoGluon's own reading parleml-fe's form as it is (:data:`fe_stage.FORMED`, the model's class in
    place of its key). A reference model's ``parleml-fe`` arm is its model at AutoGluon's defaults reading parleml-fe
    fitted for a foundation model (:func:`fe_family`)."""
    if arm not in arms_of(family):
        raise ValueError(f"no arm {arm!r} on {family}; its arms are {', '.join(arms_of(family))}")
    roster = MODELS[family]
    if arm == "autogluon":
        # 1. The stock model on the raw columns (a reference's model too, at AutoGluon's defaults).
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
                    time_limit: int, settings: Mapping[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit ``arm`` with ``family``'s model on the split's training rows; its predictions on the test rows (values,
    or class probabilities in class-code order), the seconds each step took, for a parleml-fe arm parleml-fe's own
    per fold model (:func:`fe_stage.fold_times`), and the columns the model reads (``columns``: the mean, min and max
    over its bag fold models, :func:`arms.model_columns`). A variant's arm fits parleml-fe with its ``settings``. A
    reference's ``parleml-fe`` arm on a table where parleml-fe builds no column for a foundation model raises
    :class:`NothingBuilt` before any model is fitted."""
    if arm not in arms_of(family):
        raise ValueError(f"no arm {arm!r} on {family}; its arms are {', '.join(arms_of(family))}")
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
        ahead = fit_ahead(fe_family(arm, family), split, folds, X_test, seed=seed, cpus=cpus,
                          settings=settings if arm == VARIANT_ARM else None)
        if family in REFERENCE_MODELS and builds_nothing(ahead):
            raise NothingBuilt(UNCHANGED)               # the model would read the raw columns again: not fitted
    models = arm_models(arm, family, split, seed=seed, ahead=ahead)
    # A reference model that needs a GPU trains with AutoGluon's own GPU setting; every other fit with none.
    gpus = {"gpus": "auto"} if family in REFERENCE_MODELS else {}
    started = time.perf_counter()
    predictor = train_autogluon(models, split, split.train, path=str(path), seed=seed, cpus=cpus,
                                time_limit=time_limit, folds=folds, **gpus)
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
    its error, never raised (:func:`recording.record_fit`). A reference's record names its package's version
    (``model_versions``); on a table beyond the limits its AutoGluon model declares, it is recorded as skipped, with
    the reason (``skipped``, :func:`beyond_limits`), and nothing is fitted. Its ``parleml-fe`` arm on a table where
    parleml-fe builds no column for a foundation model is recorded as skipped too (:data:`UNCHANGED`): parleml-fe is
    fitted, no model."""
    name = fit_name(split.name, args.repeat, record["fold"], family, arm)
    path = work / name
    if family in REFERENCE_MODELS:
        package = REFERENCE_MODELS[family].package
        record = {**record, "model_versions": {package: installed(package)}}
        reason = beyond_limits(family, split)
        if reason is not None:
            return {**record, **describe(split), "skipped": reason}
    shutil.rmtree(path, ignore_errors=True)

    def fit_and_score(_: dict[str, Any]) -> dict[str, Any]:
        try:
            pred, measured = fit_and_predict(arm, family, split, path=path, seed=args.seed, cpus=args.cpus,
                                             time_limit=args.time_limit, settings=record.get("fe_settings"))
        except NothingBuilt as nothing:
            return {"skipped": str(nothing)}
        y = split.test[split.target].to_numpy()
        return {**scores(split.task, split.metric, y, pred), **measured, "test_y": y.tolist(),
                "test_pred": stored(held_out(split.task, pred))}

    try:
        # What parleml-fe was told of a table with roles, as run.py records it for ParleML's arm.
        # A declared domain the installed parleml-fe has no role for reached it as a category: the record says which.
        roles = {"roles": {role: list(columns) for role, columns in split.roles.items()}} if split.roles else {}
        if split.as_categories:
            roles["domains_as_categories"] = {kind: list(columns) for kind, columns in split.as_categories.items()}
        return record_fit({**record, **describe(split), **roles}, work / f"{name}.log", fit_and_score)
    finally:
        keep_or_remove(path, args.keep_models, name)


def model_limits(key: str) -> dict[str, int | None]:
    """The limits AutoGluon's model ``key`` declares, each ``None`` when it sets none: the training rows
    (``ag.max_rows``), the columns (``ag.max_features``) and the classes (``ag.max_classes``) it fits on, as its own
    defaults hold them. AutoGluon checks the same limits when the model's fit starts and drops the model when one is
    exceeded.

    Reads an AutoGluon internal: the model's merged defaults (``_get_default_auxiliary_params``), which AutoGluon
    1.6.3's public API does not expose; the method reads only the model's class."""
    from autogluon.tabular.registry import ag_model_registry

    model = ag_model_registry.key_to_cls(key)
    defaults = model._get_default_auxiliary_params(object.__new__(model))
    return {name: defaults.get(name) for name in ("max_rows", "max_features", "max_classes")}


def beyond_limits(family: str, split: Split) -> str | None:
    """Why the reference model ``family`` is not fitted on ``split``: each limit of its AutoGluon model
    (:func:`model_limits`) the table exceeds, its count against the limit; ``None`` within them all. The counts are
    those AutoGluon checks: the training rows, the table's columns beside the target and, on a classification
    target, its classes."""
    ref = REFERENCE_MODELS[family]
    limits = model_limits(ref.key)
    counts = {"max_rows": ("training rows", len(split.train_idx)),
              "max_features": ("columns", split.frame.shape[1] - 1),
              "max_classes": ("classes", None if split.task == "regression" else split.n_classes)}
    over = [f"{count:,} {what}, over the {limit:,} {ref.title} takes (ag.{name})"
            for name, (what, count) in counts.items()
            if (limit := limits[name]) is not None and count is not None and count > limit]
    return "; ".join(over) or None


def require_references(families: Sequence[str]) -> None:
    """Stop before any fit when a reference model among ``families`` cannot run here: AutoGluon ships no model of it,
    its package (AutoGluon's extra for it) or PyTorch is not installed, or PyTorch sees no GPU, which AutoGluon's
    model of it needs (its ``minimum_num_gpus``)."""
    chosen = [name for name in families if name in REFERENCE_MODELS]
    if not chosen:
        return
    from autogluon.tabular.registry import ag_model_registry

    for name in chosen:
        ref = REFERENCE_MODELS[name]
        if ref.key not in ag_model_registry.keys:
            raise SystemExit(f"AutoGluon {installed('autogluon.tabular')} ships no model {ref.key} ({ref.title})")
        if installed(ref.package) is None or installed("torch") is None:
            raise SystemExit(f"{ref.title} needs {ref.package} and PyTorch, which AutoGluon's {ref.extra} extra "
                             f'installs: pip install "autogluon.tabular[{ref.extra}]=={AUTOGLUON_VERSION}"')
        needs = getattr(ag_model_registry.key_to_cls(ref.key), "minimum_num_gpus", 0)
        if needs and _gpus() < needs:
            raise SystemExit(f"AutoGluon's {ref.title} needs a GPU ({needs} at least), and PyTorch sees {_gpus()}: "
                             f"run --families {name} on a machine with one")


def require_foundation(families: Sequence[str], arms: Sequence[str]) -> None:
    """Stop before any fit when a reference model among ``families`` is to read parleml-fe (the ``parleml-fe`` arm
    among ``arms``) and the installed parleml-fe has no family for a foundation model (:data:`FOUNDATION_FAMILY`, from
    release :data:`FOUNDATION_RELEASE`)."""
    if "parleml-fe" not in arms or not any(name in REFERENCE_MODELS for name in families):
        return
    from parleml_fe import families as known

    if FOUNDATION_FAMILY not in {family.name for family in known.FAMILIES}:
        raise SystemExit(f"parleml-fe {installed('parleml-fe')} has no family {FOUNDATION_FAMILY!r}, which the "
                         f"parleml-fe arm of a foundation model reads: it needs parleml-fe {FOUNDATION_RELEASE} or a "
                         f'later 0.9 release: pip install -U "parleml-fe>={FOUNDATION_RELEASE},<0.10" (or run '
                         "--arms autogluon for the reference alone)")


def _gpus() -> int:
    """The GPUs PyTorch sees."""
    import torch

    return int(torch.cuda.device_count())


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
    parser.add_argument("--families", type=_names((*FAMILIES, *REFERENCE_MODELS), "family"),
                        default=list(DEFAULT_FAMILIES),
                        help=f"comma-separated model families of {','.join(FAMILIES)}, or the reference "
                             f"{','.join(REFERENCE_MODELS)} (default: {','.join(DEFAULT_FAMILIES)}; a reference runs "
                             "only when named, on its raw columns (autogluon) and reading parleml-fe's attributes "
                             "for a foundation model (parleml-fe), and needs a GPU)")
    parser.add_argument("--arms", type=_names(ARMS, "arm"), default=list(ARMS),
                        help=f"comma-separated arms (default: {','.join(ARMS)}; {', '.join(PREP_SETTINGS_ARMS)} on "
                             "LightGBM only); the autogluon... arms need no ParleML")
    parser.add_argument("--variant-file", help="a file of variants of parleml-fe's settings, "
                                               '{"variants": {"<name>": {"<section>.<setting>": <value>}}}')
    parser.add_argument("--variant",
                        help=f"fit only the arm {VARIANT_ARM}: parleml-fe with this variant's settings (of "
                             "--variant-file), on the stock model of each family, into "
                             "results/<suite>-fe-<variant>.jsonl")
    parser.add_argument("--part", help="a name for this run as one of several that a driver runs on --out at once, "
                                       "each on fits of its own (other tables or families): the parts append to "
                                       "one file, and two runs of one part stop each other")
    common_arguments(parser, time_limit_help="seconds for each model's training (default: %(default)s)",
                     out_help="the results file (default: results/<suite>-fe.jsonl, with -r<k> for a repeat other "
                              "than 0)")
    args = parser.parse_args(argv)
    if bool(args.variant) != bool(args.variant_file):
        parser.error("--variant and --variant-file go together")
    return args


if __name__ == "__main__":
    sys.exit(main())
