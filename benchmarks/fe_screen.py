# SPDX-License-Identifier: MIT
"""The foundation-model screen: does a tabular foundation model gain from parleml-fe's columns, and from which kind
of them.

    python fe_screen.py --suite suites/all36.json --folds 0 --cpus 4
    python fe_screen.py --suite suites/all36.json --folds 0 --cpus 4 --arms screen-raw,screen-family
    python fe_screen_table.py results/all36-screen.jsonl --arm screen-content --out table.csv

The published evidence on feature engineering in front of a foundation model is mixed. The screen asks the question
on a suite's tables, with TabPFN-3 through AutoGluon's own model of it (the TabPFN reference,
:data:`compare_fe.REFERENCE_MODELS`). Its ``screen-content`` arm is the table of the foundation model on
parleml.com/fe, and the screen led to parleml-fe's family for such a model (below).

For each table and fold parleml-fe is fitted once, for the ``lightgbm`` family (:data:`FE_FAMILY`: numbers as they
are, categories as categories, the form a foundation model takes), with two settings changed
(:data:`SCREEN_SETTINGS`): every declared column is kept, and the final gate is off, so the output is the declared
columns with every column parleml-fe chose, never the raw table handed back. The columns it chose are the ones it
chose for LightGBM: the screen says whether they help the foundation model, not what a selection made for that model
would keep.

The model is then fitted once per arm (:data:`SCREEN_ARMS`). The first reads the table as it is; in every other each
bag fold model reads its own fold's columns through the stage of the comparison (:mod:`fe_stage`), cut to the arm's
columns (:class:`KindStage`):

* ``screen-raw``: the table's own columns, at AutoGluon's defaults, no parleml-fe. The arm every other is compared
  with.
* ``screen-declared``: the declared columns alone, in parleml-fe's form (a text column, a date, a domain column and
  a wide category have left it: their content is in the built columns). It says what the form alone does.
* ``screen-content``: with the columns built from content a model cannot read in a cell (:func:`kind_of`): the parts
  of dates and of domains (an e-mail's domain, a postal code's region), and the text attributes.
* ``screen-statistics``: with the statistics of the whole table: target encodings and counts, a number against its
  group, neighbour averages.
* ``screen-arithmetic``: with the same information put another way: arithmetic of numbers, the linear score, row
  statistics, combined categories.
* ``screen-all``: with every column parleml-fe chose.

An arm whose kind has no column on a table is recorded as skipped, with the reason, and nothing is fitted; so is
every arm of a table beyond the limits AutoGluon's model declares. Each parleml-fe arm's record counts the columns of
each kind (``screen_columns``).

The family's check (``--arms screen-raw,screen-family``) is the comparison the screen
led to: parleml-fe has a family for a foundation model (``foundation``: the declared columns as they are, with the
content of the text, date, code, domain and messy columns, and nothing else), and ``screen-family`` fits parleml-fe for
that family at its defaults, the model reading its whole output, against ``screen-raw``. On a table where the family
builds nothing the arm is recorded as skipped: its output is the table's own columns, which ``screen-raw`` reads. The
check then fits nothing on that table: its ``screen-raw`` is recorded as skipped too (:data:`NOT_NEEDED`), a record
the screen by kind does not take for a fit made (:func:`recorded`).

The model is TabPFN-3 (:data:`SCREEN_MODEL`) or TabICL (:data:`TABICL`, AutoGluon's ``TABICL``, the foundation model
the ParleML app trains), each through AutoGluon's own model of it (:data:`SCREEN_MODELS`). For a rehearsal on a machine
without a GPU the model can be a family of the comparison instead (``--families lightgbm``): the same code path, a
model that says nothing of a foundation model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
import time
import warnings
from collections import Counter
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd

from arms import (
    FEATURE_STAGE_KEY,
    Roster,
    bag_folds,
    hyperparameters,
    model_columns,
    predictions,
    require,
    train_autogluon,
)
from compare_fe import FAMILIES, MODELS, REFERENCE_MODELS, Reference, beyond_limits, load_split, require_references
from fe_stage import FeatureEngineerStage, _ahead, fe_config, fit_ahead
from recording import (
    HARNESS_VERSION,
    HERE,
    PARLEML_RUN_BY,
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
    records,
    results_file,
    work_folder,
)
from run import common_arguments, entries, header
from scoring import held_out, scores, stored
from suite_sets import fetched, read_suite
from tabarena import Split, describe

__all__ = ["ALL_ARMS", "DECLARED_ARM", "FAMILY_ARM", "FAMILY_CHECK_ARMS", "FE_FAMILY", "FOUNDATION_FAMILY", "KINDS",
           "RAW_ARM", "SCREEN_ARMS", "SCREEN_MODEL", "SCREEN_MODELS", "SCREEN_SETTINGS", "TABICL", "KindStage",
           "arm_columns", "kind_of", "main", "screen_settings"]

#: The model the screen is for, by its name in the comparison: the TabPFN reference.
SCREEN_MODEL = "tabpfn"
#: The second foundation model of the screen: TabICL, the one the ParleML app trains, through AutoGluon's own model of
#: it (``TABICL``, ``autogluon.tabular[tabicl]``). Known to the screen alone, so it is added to the harness's reference
#: models here, where it is used, not in ``compare_fe``.
TABICL = "tabicl"
REFERENCE_MODELS.setdefault(TABICL, Reference("TABICL", "TabICL", "tabicl", "tabicl"))
MODELS.setdefault(TABICL, Roster({REFERENCE_MODELS[TABICL].key: [{}]}, ()))
#: The foundation models the screen fits.
SCREEN_MODELS = (SCREEN_MODEL, TABICL)
#: The family parleml-fe is fitted for (module docstring).
FE_FAMILY = "lightgbm"
#: The settings of parleml-fe the screen changes from its defaults (module docstring).
SCREEN_SETTINGS: dict[str, Any] = {"candidates.gate": False, "candidates.keep_original_columns": True}
#: The kinds of built columns, in the order the report shows them (:func:`kind_of`).
KINDS = ("content", "statistics", "arithmetic")
#: The arm every other is compared with: the table's own columns, no parleml-fe.
RAW_ARM = "screen-raw"
#: The declared columns alone, in parleml-fe's form.
DECLARED_ARM = "screen-declared"
#: The screen's arms, in the order they run.
SCREEN_ARMS = (RAW_ARM, DECLARED_ARM, *(f"screen-{kind}" for kind in KINDS), "screen-all")
#: parleml-fe's family for a foundation model, and the arm that reads its output whole, parleml-fe at its defaults.
FOUNDATION_FAMILY = "foundation"
FAMILY_ARM = "screen-family"
#: The family's check: the model on the table's own columns and on the family's.
FAMILY_CHECK_ARMS = (RAW_ARM, FAMILY_ARM)
#: Every arm a results file of the screen can hold.
ALL_ARMS = (*SCREEN_ARMS, FAMILY_ARM)
#: Why the family's arm is not fitted on a table the family builds nothing on.
UNCHANGED = ("parleml-fe builds no column for a foundation model on this table: the model reads the table's own "
             "columns, as screen-raw does")
#: Why the family's check does not fit the raw columns on such a table.
NOT_NEEDED = "not fitted for the family's check: the foundation family builds no column on this table"

# The harness reads which package an arm runs from this table (a run's identity, :func:`recording.run_of`): the
# screen's arms that fit parleml-fe are added here, where they are defined, not in the harness's own table.
PARLEML_RUN_BY.update({arm: ("parleml-fe",) for arm in ALL_ARMS if arm != RAW_ARM})

#: The outermost steps (parleml-fe's catalogue kinds, ``Attribute.kind``) whose columns are statistics of the whole
#: table: target encodings and counts (of a category, of combined categories, of random subsets of columns), a number
#: against its group, and neighbour averages.
_STATISTICS = frozenset({"TE", "CAND_TE", "CN", "CAND_COUNT", "CVCATNUM", "CAND_SUBSET", "NEIGHBOURS"})
#: Those whose columns put the row's own values another way: arithmetic of numbers, the linear score, combined
#: categories; and the row statistics (``ROW_...``) and the bins (``..._BIN``), found by their names.
_ARITHMETIC = frozenset({"ARITH", "TGI_NUM", "LIN", "TGI_CONCAT", "CAND_CROSS"})


def kind_of(attribute: Any) -> str:
    """The screen's kind of one attribute of a fitted engineer (``FeatureEngineer.attributes_``): ``"declared"``;
    ``"content"`` (parleml-fe's basic attributes, the parts of dates and domains, and its text attributes);
    ``"statistics"`` or ``"arithmetic"`` by its outermost step (:data:`_STATISTICS`, :data:`_ARITHMETIC`); or
    ``"other"`` for a built column of a step the screen does not know, which only ``screen-all`` reads and every
    record counts."""
    if attribute.origin == "declared":
        return "declared"
    if attribute.origin in ("basic", "text"):
        return "content"
    kind = str(attribute.kind)
    if kind in _STATISTICS:
        return "statistics"
    if kind in _ARITHMETIC or kind.startswith("ROW_") or kind.endswith("BIN"):
        return "arithmetic"
    return "other"


def arm_columns(arm: str, kinds: Mapping[str, str]) -> list[str] | None:
    """The columns a parleml-fe arm reads, of the output columns ``kinds`` names with their kinds (in the output's
    order): the declared ones and the arm's kind (every built one for ``screen-all``); ``None`` when that adds no
    column to the declared ones, so the arm would repeat ``screen-declared``."""
    if arm not in SCREEN_ARMS or arm == RAW_ARM:
        raise ValueError(f"no parleml-fe arm {arm!r} in the screen")
    wanted = arm.removeprefix("screen-")
    keep = [name for name, kind in kinds.items() if kind == "declared" or wanted == "all" or kind == wanted]
    declared = sum(kind == "declared" for kind in kinds.values())
    return None if arm != DECLARED_ARM and len(keep) == declared else keep


def fitted_for(arm: str) -> tuple[str, dict[str, Any]]:
    """The family parleml-fe is fitted for in ``arm`` and the settings changed from its defaults: the foundation
    family at its defaults for the family's arm, LightGBM with the screen's settings for the arms by kind."""
    return (FOUNDATION_FAMILY, {}) if arm == FAMILY_ARM else (FE_FAMILY, dict(SCREEN_SETTINGS))


def screen_settings(arm: str = "screen-all") -> dict[str, Any]:
    """What a parleml-fe arm's record says of parleml-fe's settings: the family it is fitted for, the settings changed
    and their digest."""
    family, settings = fitted_for(arm)
    digest = hashlib.sha256(json.dumps([family, settings], sort_keys=True).encode()).hexdigest()[:12]
    return {"fe_family": family, "fe_settings": settings, "fe_settings_sha256": digest}


def fit_key(r: Mapping[str, Any]) -> tuple[Any, ...]:
    """What makes two screen fits the same: the harness's key (:func:`recording.key`) and, for an arm that fits
    parleml-fe, its code and the screen's settings, which the harness's key holds only for its own arms."""
    return (*key(r), r.get("parleml_fe_code"), r.get("fe_settings_sha256")) if r["arm"] != RAW_ARM else key(r)


def recorded(out: Path, *, retry_failed: bool = False, family_check: bool = False) -> set[tuple[Any, ...]]:
    """The screen fits ``out`` already holds (:func:`fit_key`): every one, or, with ``retry_failed``, the ones that
    did not fail. A raw fit the family's check left out (:data:`NOT_NEEDED`) is held for that check alone
    (``family_check``): the screen by kind still fits it."""
    if not out.exists():
        return set()
    return {fit_key(r) for r in records(out)
            if r.get("harness") == HARNESS_VERSION and not (retry_failed and "error" in r)
            and (family_check or r.get("skipped") != NOT_NEEDED)}


def unchanged_tables(out: Path) -> set[tuple[Any, ...]]:
    """The (table, repeat, fold, model) of ``out`` where the family's arm found nothing to build (:data:`UNCHANGED`)."""
    if not out.exists():
        return set()
    return {(r["dataset"], r["repeat"], r["fold"], r["roster"]) for r in records(out)
            if r.get("harness") == HARNESS_VERSION and r.get("arm") == FAMILY_ARM and r.get("skipped") == UNCHANGED}


class KindStage(FeatureEngineerStage):
    """The bag fold model's view of the parleml-fe fitted ahead (:class:`fe_stage.FeatureEngineerStage`), cut to the
    columns of one screen arm.

    The columns are found by their place, never by their name: a fold's output names a column its own way where the
    declared name has a space or a bracket (``Runtime (Minutes)`` is ``Runtime_(Minutes)`` there), and it has one
    column per attribute record, in the records' order.

    Args:
        family: The family parleml-fe made its attributes for.
        ahead: The key of the parleml-fe fitted ahead.
        keep: The places of the output columns the arm reads, in order.
        width: How many columns the output has (its attribute records).
        **kwargs: AutoGluon's own generator settings.
    """

    def __init__(self, *, family: str, ahead: str, keep: Sequence[int], width: int, **kwargs: Any) -> None:
        super().__init__(family=family, ahead=ahead, **kwargs)
        self.keep = list(keep)
        self.width = width

    def _cut(self, out: pd.DataFrame) -> pd.DataFrame:
        if out.shape[1] != self.width:
            raise ValueError(f"parleml-fe's output has {out.shape[1]} columns and its attribute records {self.width}: "
                             "the arm's columns cannot be found by their place")
        return out.iloc[:, self.keep]

    def _fit_transform(self, X: pd.DataFrame, y: pd.Series | None, **kwargs: Any) -> tuple[pd.DataFrame, dict]:
        out, types = super()._fit_transform(X, y, **kwargs)
        return self._cut(out), types

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._cut(super()._transform(X))


#: The parleml-fe fitted ahead for the split this process is on: what it was fitted on, and its key
#: (:func:`fe_stage.fit_ahead` keeps one fit at a time).
_FITTED: dict[tuple[Any, ...], str] = {}


def _fit_once(split: Split, fold: int, folds: Any, X_test: pd.DataFrame, *, arm: str, seed: int, cpus: int) -> str:
    """parleml-fe fitted ahead on ``split`` (TabArena's ``fold`` of its table) as ``arm`` reads it
    (:func:`fitted_for`), once for all the arms of the split in this process that read the same fit."""
    family, settings = fitted_for(arm)
    token = (split.name, fold, len(split.train), seed, cpus, family)
    held = _FITTED.get(token)
    if held is not None:
        try:
            _ahead(held)
            return held
        except RuntimeError:
            pass                                        # another fit replaced it: fitted again
    _FITTED.clear()
    _FITTED[token] = fit_ahead(family, split, folds, X_test, seed=seed, cpus=cpus, settings=settings or None)
    return _FITTED[token]


def models_of(model: str, seed: int, inside: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """``model`` at AutoGluon's defaults, as AutoGluon's ``hyperparameters``; with ``inside``, its own feature
    generators (:func:`stage`)."""
    models = hyperparameters("autogluon", MODELS[model], seed)
    if inside is None:
        return models
    return {name: [{**each, FEATURE_STAGE_KEY: dict(inside)} for each in listed] for name, listed in models.items()}


def stage(ahead: str, keep: Sequence[int], width: int, family: str = FE_FAMILY) -> dict[str, Any]:
    """A parleml-fe arm's feature generators: the fold model's view of the parleml-fe fitted ahead for ``family``, cut
    to the output columns at the places ``keep``, of ``width`` columns."""
    return {"feature_generators": [(KindStage, {"family": family, "ahead": ahead, "keep": list(keep),
                                                "width": width})]}


def fit_and_predict(arm: str, model: str, split: Split, fold: int, *, path: Path, seed: int, cpus: int,
                    time_limit: int) -> tuple[Any, dict[str, Any]] | dict[str, Any]:
    """Fit ``arm`` with ``model`` on the split's training rows: its predictions on the test rows and what was
    measured (the seconds, the columns the model reads, for a parleml-fe arm the columns of each kind); for an arm
    whose kind has no column on the table, only the counts and why nothing was fitted (``skipped``)."""
    X_test = split.test.drop(columns=[split.target])
    folds = bag_folds(split.train[split.target], split.task, seed)
    measured: dict[str, Any] = {}
    inside = None
    if arm != RAW_ARM:
        # The stage finds a row by its label, so the test rows follow the training rows' labels.
        X_test = X_test.set_axis(pd.RangeIndex(len(split.train), len(split.train) + len(X_test)))
        family, _ = fitted_for(arm)
        ahead = _fit_once(split, fold, folds, X_test, arm=arm, seed=seed, cpus=cpus)
        run = _ahead(ahead)
        attributes = run.engineer.attributes_[family].attributes
        kinds = {a.name: kind_of(a) for a in attributes}
        if len(kinds) != len(attributes):
            raise RuntimeError("two of parleml-fe's attribute records have one name: the columns cannot be told apart")
        measured["screen_columns"] = dict(Counter(kinds.values()))
        if arm == FAMILY_ARM:
            if set(kinds.values()) == {"declared"}:
                return {**measured, "skipped": UNCHANGED}
            keep = list(kinds)
        else:
            kept = arm_columns(arm, kinds)
            if kept is None:
                kind = arm.removeprefix("screen-")
                return {**measured, "skipped": "parleml-fe chose no " + (
                    "column beyond the declared ones" if kind == "all" else f"{kind} column") + " on this table"}
            keep = kept
        measured["fe_fit_s"] = round(run.fit_s, 1)
        chosen = set(keep)
        inside = stage(ahead, [place for place, name in enumerate(kinds) if name in chosen], len(kinds), family)
    gpus = {"gpus": "auto"} if model in REFERENCE_MODELS else {}
    started = time.perf_counter()
    predictor = train_autogluon(models_of(model, seed, inside), split, split.train, path=str(path), seed=seed,
                                cpus=cpus, time_limit=time_limit, folds=folds, **gpus)
    measured["model_fit_s"] = round(time.perf_counter() - started, 1)
    measured["fit_s"] = round(measured["model_fit_s"] + measured.get("fe_fit_s", 0.0), 1)
    started = time.perf_counter()
    pred = predictions(predictor, X_test, split)
    measured["predict_s"] = round(time.perf_counter() - started, 3)
    ((_, columns),) = model_columns(predictor).items()
    return pred, {**measured, "columns": {k: v for k, v in columns.items() if k != "family"}}


def fit_one(arm: str, model: str, split: Split, record: dict[str, Any], *, args: argparse.Namespace,
            work: Path) -> dict[str, Any]:
    """One screen fit as a record (``record`` says what the fit is), trained in ``work``. A table beyond the limits
    AutoGluon's model declares, and an arm whose kind has no column on the table, are recorded as skipped with the
    reason; a fit that fails is recorded with its error, never raised (:func:`recording.record_fit`)."""
    name = fit_name(split.name, args.repeat, record["fold"], model, arm)
    path = work / name
    record = {**record, **describe(split)}
    if model in REFERENCE_MODELS:
        package = REFERENCE_MODELS[model].package
        record["model_versions"] = {package: metadata.version(package)}
        reason = beyond_limits(model, split)
        if reason is not None:
            return {**record, "skipped": reason}
    if arm != RAW_ARM and split.roles:
        record["roles"] = {role: list(columns) for role, columns in split.roles.items()}
    shutil.rmtree(path, ignore_errors=True)

    def fit_and_score(_: dict[str, Any]) -> dict[str, Any]:
        fitted = fit_and_predict(arm, model, split, record["fold"], path=path, seed=args.seed, cpus=args.cpus,
                                 time_limit=args.time_limit)
        if isinstance(fitted, dict):
            return fitted
        pred, measured = fitted
        y = split.test[split.target].to_numpy()
        return {**scores(split.task, split.metric, y, pred), **measured, "test_y": y.tolist(),
                "test_pred": stored(held_out(split.task, pred))}

    try:
        return record_fit(record, work / f"{name}.log", fit_and_score)
    finally:
        keep_or_remove(path, args.keep_models, name)


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    def names(allowed: Sequence[str], what: str) -> Any:
        def parse(text: str) -> list[str]:
            given = set(text.split(","))
            if given - set(allowed):
                raise argparse.ArgumentTypeError(f"no {what} {', '.join(sorted(given - set(allowed)))}; the {what}s "
                                                 f"are {', '.join(allowed)}")
            return [name for name in allowed if name in given]
        return parse

    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--families", type=names((*SCREEN_MODELS, *FAMILIES), "model"), default=[SCREEN_MODEL],
                        help=f"the model the screen fits, of {', '.join(SCREEN_MODELS)} (default: {SCREEN_MODEL}, "
                             "which needs a GPU; a family of the comparison stands in for a rehearsal)")
    parser.add_argument("--arms", type=names(ALL_ARMS, "arm"), default=list(SCREEN_ARMS),
                        help=f"comma-separated arms (default: {','.join(SCREEN_ARMS)}; the family's check is "
                             f"{','.join(FAMILY_CHECK_ARMS)})")
    parser.add_argument("--part", help="a name for this run as one of several a driver runs on --out at once")
    common_arguments(parser, time_limit_help="seconds for each model's training (default: %(default)s)",
                     out_help="the results file (default: results/<suite>-screen.jsonl)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    warnings.filterwarnings("ignore")
    logging.getLogger("autogluon").setLevel(logging.ERROR)
    args = _arguments(argv)
    if set(args.arms) - {RAW_ARM, FAMILY_ARM}:
        fe_config(SCREEN_SETTINGS)                      # a setting this parleml-fe has not stops the run here
    if FAMILY_ARM in args.arms:
        from parleml_fe import families as known

        if FOUNDATION_FAMILY not in {family.name for family in known.FAMILIES}:
            raise SystemExit(f"this parleml-fe has no family {FOUNDATION_FAMILY!r}: {FAMILY_ARM} needs a parleml-fe "
                             "that has it")
    suite = read_suite(Path(args.suite))
    chosen = fetched(entries(suite, args.datasets), Path(args.cache), skip=args.skip_unfetched)
    require(["parleml-fe"], [MODELS[model] for model in args.families], REQUIREMENTS_FE.name)
    require_references(args.families)
    out = Path(args.out) if args.out else results_file(HERE / "results", suite["name"], "screen", args.repeat)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = fe_environment()

    def what(entry: Mapping[str, Any], fold: int, model: str, arm: str) -> dict[str, Any]:
        return {**header(entry, fold, model, arm, args, env), **(screen_settings(arm) if arm != RAW_ARM else {})}

    with exclusive(out, args.part):
        check_same_run(out, args.arms, vars(args), env, REQUIREMENTS_FE)
        work = work_folder(out, args.part)
        family_check = set(args.arms) == set(FAMILY_CHECK_ARMS)
        done = recorded(out, retry_failed=args.retry_failed, family_check=family_check)
        unchanged = unchanged_tables(out)
        for entry in chosen:
            for fold in args.folds:
                todo = [(model, arm) for model in args.families for arm in args.arms
                        if fit_key(what(entry, fold, model, arm)) not in done]
                if not todo:
                    continue
                if family_check:                        # the family's arm first: it says whether the raw fit is needed
                    todo.sort(key=lambda pair: pair[1] != FAMILY_ARM)
                split = load_split(suite, entry, fold, Path(args.cache), args.repeat)
                for model, arm in todo:
                    record = what(entry, fold, model, arm)
                    table = (record["dataset"], record["repeat"], record["fold"], model)
                    if family_check and arm == RAW_ARM and table in unchanged:
                        record = {**record, **describe(split), "skipped": NOT_NEEDED}
                    else:
                        record = fit_one(arm, model, split, record, args=args, work=work)
                    if record.get("skipped") == UNCHANGED:
                        unchanged.add(table)
                    append(out, record, REQUIREMENTS_FE)
                    log = work / f"{fit_name(split.name, args.repeat, fold, model, arm)}.log"
                    print(progress(split.name, fold, model, arm, split.metric, record, log), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
