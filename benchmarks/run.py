# SPDX-License-Identifier: MIT
"""Run the benchmark: every arm on every fold of every dataset of a suite, one JSON line per fit.

    python run.py --suite suites/tabarena24.json --roster ensemble
    python run.py --suite suites/tabarena24.json --roster catboost --folds 0 --datasets airfoil_self_noise,heloc
    python run.py --suite suites/roles5.json --roster lightgbm        # tables with text, tokens, codes, messy strings

Every arm runs on every roster named (``--roster lightgbm,catboost``). Each fit appends one record to ``--out``
(default ``results/<suite>-<roster>.jsonl``, ``-r<k>`` added for a repeat other than 0): the dataset, the roster, the
arm, its score on the held-out rows, the held-out labels and predictions (so ``report.py`` can resample rows for both
arms together), what the arm shipped, each trained model's held-out score (``models``), the model that stands for each
family (``family_models``, :func:`arms.family_models`) and its held-out predictions (``model_test_pred``, for the
report's per-family tables), the models that failed to train, the time and memory the fit took, the time its
predictions on the held-out rows took
(``predict_s``: one call of the fitted arm on those rows, its feature engineering and every bag fold model included),
the columns each trained model reads after its feature engineering (``columns``: the mean, min and max over its bag
fold models, :func:`arms.model_columns`), and the versions and machine that made it. The first record
also writes the packages the requirements reach beside the results file (``<out>.constraints.txt``, for ``pip install
-c``). A relaunch skips the fits already recorded, so a long suite can be stopped and resumed; a relaunch with other
settings, versions or another machine into the same file is refused before any fit. A fit that fails is recorded with
its exception's type and stays a loss for its arm; its full trace stays in a local log (``.fits/``), never in the
results. ``--retry-failed`` fits it again, and the report says so.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import role_tables
from arms import ARMS, ROSTERS, fit, require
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
from scoring import held_out, metric, scores, stored
from suite_sets import fetched, read_suite
from tabarena import DEFAULT_CACHE, Split, describe, load

#: The default comparison's suite, roster, folds, seed and time budget per fit, the defaults of every option.
DEFAULT_SUITE = HERE / "suites" / "tabarena24.json"
DEFAULT_ROSTER = "ensemble"
DEFAULT_FOLDS = (0, 1, 2)
DEFAULT_SEED = 0
DEFAULT_TIME_LIMIT = 14400
#: CPUs each fit may use: all of the machine's.
DEFAULT_CPUS = os.cpu_count() or 1


def main(argv: Sequence[str] | None = None) -> int:
    warnings.filterwarnings("ignore")
    args = _arguments(argv)
    suite = read_suite(Path(args.suite))
    rosters, arms = matrix(args)
    # Every argument checked before anything is written.
    chosen = fetched(entries(suite, args.datasets), Path(args.cache), skip=args.skip_unfetched)
    require(arms, [ROSTERS[r] for r in rosters])
    name = "-".join(rosters)
    out = Path(args.out) if args.out else results_file(HERE / "results", suite["name"], name, args.repeat)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = environment()
    with exclusive(out):
        check_same_run(out, arms, vars(args), env)
        work = work_folder(out)
        done = recorded(out, retry_failed=args.retry_failed)
        for entry in chosen:
            for fold in args.folds:
                todo = [(roster, arm) for roster in rosters for arm in arms
                        if key(header(entry, fold, roster, arm, args, env)) not in done]
                if not todo:
                    continue
                fold_of = load_fold(suite, entry, fold, Path(args.cache), args.repeat)
                for roster, arm in todo:
                    split = fold_of.parleml if arm == "parleml" else fold_of.autogluon
                    record = run_one(arm, roster, args, split, header(entry, fold, roster, arm, args, env), work,
                                     settings=fold_of.settings if arm == "parleml" else None, roles=fold_of.roles)
                    append(out, record)
                    log = work / f"{fit_name(split.name, args.repeat, fold, roster, arm)}.log"
                    print(progress(split.name, fold, roster, arm, split.metric, record, log), flush=True)
    return 0


@dataclass(frozen=True)
class Fold:
    """One fold of one table as the arms read it: ParleML's split, AutoGluon's (the same rows and columns), the
    ParleML settings that declare the table's column roles, and the roles by name for the record (both empty for a
    suite without roles)."""

    parleml: Split
    autogluon: Split
    settings: dict[str, Any] = field(default_factory=dict)
    roles: dict[str, list[str]] = field(default_factory=dict)


def load_fold(suite: Mapping[str, Any], entry: Mapping[str, Any], fold: int, cache: Path, repeat: int) -> Fold:
    """Fold ``fold`` of ``entry``, by the suite's loader. A table of a suite with roles (:mod:`role_tables`) hands
    ParleML its declared roles as settings; a table with a group or time structure is refused, since the arms
    share their bag folds and a declared structure would give ParleML others."""
    if not role_tables.declares_roles(suite, entry):
        split = load(entry, fold, cache, repeat=repeat)
        return Fold(split, split)
    loaded = role_tables.load(entry, fold, cache, repeat=repeat)
    if loaded.structure:
        raise SystemExit(f"{entry['name']}: a table with a group or time structure is not part of this comparison")
    return Fold(loaded.split, loaded.for_autogluon(), loaded.settings(), dict(loaded.notes["roles"]))


def identity(entry: Mapping[str, Any]) -> tuple[str, str]:
    """What pins an entry's data, for a record: the mirror's revision and the table's digest, or for a table read
    from its own files, ``"files"`` and one digest of their digests, or for a table the harness generates,
    ``"synthetic"`` and the generated table's digest."""
    if "revision" in entry:
        return entry["revision"], entry["sha256"]["table"]
    if entry.get("source") == "synthetic":
        return "synthetic", entry["sha256"]
    return "files", hashlib.sha256("".join(f.get("sha256") or "" for f in entry["files"]).encode()).hexdigest()


def header(entry: Mapping[str, Any], fold: int, roster: str, arm: str, args: argparse.Namespace,
           env: Mapping[str, Any]) -> dict[str, Any]:
    """What a fit is, before it runs: the data (the dataset, the suite's revision of it, its table's digest), the
    split, the roster, the arm, the settings, and the versions and machine (:func:`recording.key` reads it), and the
    use the table's licence restricts it to, if any."""
    revision, digest = identity(entry)
    return {"harness": HARNESS_VERSION, "dataset": entry["name"], "revision": revision,
            "table_sha256": digest, "repeat": args.repeat, "fold": fold, "roster": roster,
            "arm": arm, "seed": args.seed, "cpus": args.cpus, "time_limit": args.time_limit, **env, **use(entry)}


def use(entry: Mapping[str, Any]) -> dict[str, str]:
    """The use a table's licence restricts it to (``"use"`` of its suite entry), as its fits' records carry it: a
    report gives every headline with and without such tables (:func:`reporting.restricted`)."""
    return {"use": entry["use"]} if entry.get("use") else {}


def matrix(args: argparse.Namespace) -> tuple[list[str], list[str]]:
    """The rosters and the arms a run fits, every arm on every roster: those named, else the ensemble and every arm."""
    rosters = args.roster or [DEFAULT_ROSTER]
    arms = args.arms.split(",") if args.arms else list(ARMS)
    if set(arms) - set(ARMS):
        raise SystemExit(f"the arms are {', '.join(ARMS)}")
    return rosters, arms


def run_one(arm: str, roster: str, args: argparse.Namespace, split: Split, record: Mapping[str, Any],
            work: Path, *, settings: Mapping[str, Any] | None = None,
            roles: Mapping[str, list[str]] | None = None) -> dict[str, Any]:
    """One fit of ``arm`` on ``roster`` on one split, as a record (``record`` says what the fit is), trained in
    ``work``. A fit that fails is recorded with its error, never raised (:func:`recording.record_fit`). ``settings``
    are the ParleML settings that declare the table's column roles (ParleML's arm only), ``roles`` the roles by
    name, which every arm's record of such a table carries."""
    name = fit_name(split.name, args.repeat, record["fold"], roster, arm)
    path = work / name
    shutil.rmtree(path, ignore_errors=True)
    X, y = split.test.drop(columns=[split.target]), split.test[split.target].to_numpy()

    def fit_and_score(times: dict[str, Any]) -> dict[str, Any]:
        fitted = timed(times, "fit_s", 1, lambda: fit(arm, ROSTERS[roster], split, path=str(path), seed=args.seed,
                                                       cpus=args.cpus, time_limit=args.time_limit,
                                                       settings=settings))
        # The same held-out rows for every arm, in one call: AutoGluon's TabPrep runs inside each model's predictions,
        # ParleML's feature engineering inside its fitted pipeline's, so the span is the whole path from the rows to the
        # predictions.
        pred = timed(times, "predict_s", 3, lambda: fitted.predict(X))
        result = {**scores(split.task, split.metric, y, pred), **fitted.details, "test_y": y.tolist(),
                  "test_pred": stored(held_out(split.task, pred))}
        # Each trained model's held-out score, and the predictions of the model that stands for each family, which
        # the report's per-family tables resample as it resamples test_pred.
        per_model = {model: held_out(split.task, p) for model, p in fitted.per_model(X).items()}
        result["models"] = {model: metric(split.metric, y, p) for model, p in per_model.items()}
        result["model_test_pred"] = {model: stored(per_model[model])
                                     for model in fitted.details["family_models"].values()}
        if fitted.columns is not None:                  # read after the timings, so neither counts loading them
            result["columns"] = fitted.columns()
        return result

    try:
        described = {**describe(split), **({"roles": dict(roles)} if roles else {})}
        return record_fit({**record, **described}, work / f"{name}.log", fit_and_score)
    finally:
        keep_or_remove(path, args.keep_models, name)


def entries(suite: Mapping[str, Any], names: str | None) -> list[dict[str, Any]]:
    """The suite's datasets named in ``names`` (comma-separated; all of them without), smallest first."""
    wanted = set(names.split(",")) if names else None
    chosen = [e for e in suite["datasets"] if wanted is None or e["name"] in wanted]
    if wanted and len(chosen) < len(wanted):
        raise SystemExit(f"not in the suite: {', '.join(sorted(wanted - {e['name'] for e in chosen}))}")
    return sorted(chosen, key=lambda e: e["rows"])


def parse_folds(text: str) -> list[int]:
    try:
        return [int(f) for f in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"folds are comma-separated numbers, not {text!r}") from None


def _rosters(text: str) -> list[str]:
    names = list(dict.fromkeys(text.split(",")))
    unknown = [name for name in names if name not in ROSTERS]
    if unknown:
        raise argparse.ArgumentTypeError(f"no roster {', '.join(unknown)}; the rosters are "
                                         f"{', '.join(sorted(ROSTERS))}")
    return names


def common_arguments(parser: argparse.ArgumentParser, *, time_limit_help: str, out_help: str) -> None:
    """The options both comparisons take, with the same names and defaults."""
    parser.add_argument("--suite", default=str(DEFAULT_SUITE),
                        help=f"a suite file in suites/, or a set of suites read as one, each table once "
                             f"(suites/all36.json) (default: {DEFAULT_SUITE.relative_to(HERE).as_posix()})")
    parser.add_argument("--repeat", type=int, default=0,
                        help="TabArena's repeat of the splits: 10 for the smaller tables, 3 for the rest; each repeat "
                             "goes into its own results file by default (default: %(default)s)")
    parser.add_argument("--folds", type=parse_folds, default=list(DEFAULT_FOLDS),
                        help=f"TabArena folds (default: {','.join(map(str, DEFAULT_FOLDS))})")
    parser.add_argument("--datasets", help="comma-separated dataset names (default: the whole suite)")
    parser.add_argument("--skip-unfetched", action="store_true",
                        help="run without the tables whose files you fetch yourself and have not (default: stop "
                             "before any fit and name them)")
    parser.add_argument("--out", help=out_help)
    parser.add_argument("--cpus", type=int, default=DEFAULT_CPUS, help="CPUs each fit may use (default: all)")
    parser.add_argument("--time-limit", type=int, default=DEFAULT_TIME_LIMIT, help=time_limit_help)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="(default: %(default)s)")
    parser.add_argument("--retry-failed", action="store_true", help="fit again the fits recorded as failed")
    parser.add_argument("--cache", default=str(DEFAULT_CACHE), help="where the datasets are downloaded")
    parser.add_argument("--keep-models", help="keep each fit's models under this folder, as "
                                              "<dataset>-fold<k>-<roster>-<arm>, -repeat<r> after the dataset off "
                                              "repeat 0 (default: removed once scored)")


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--roster", type=_rosters,
                        help=f"the models: comma-separated rosters of {','.join(sorted(ROSTERS))}, each fitted with "
                             f"every arm (default: {DEFAULT_ROSTER})")
    parser.add_argument("--arms", help=f"comma-separated arms (default: {','.join(ARMS)})")
    common_arguments(parser, time_limit_help="seconds per fit (default: %(default)s)",
                     out_help="the results file (default: results/<suite>-<roster>.jsonl, the rosters joined by "
                              "'-', with -r<k> for a repeat other than 0)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    sys.exit(main())
