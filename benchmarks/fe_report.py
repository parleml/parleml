# SPDX-License-Identifier: MIT
"""The table of the comparison of parleml-fe with TabPrep (:mod:`compare_fe`): one table per model family, one row
per arm (the stock model on the raw columns, with TabPrep's feature engineering inside it, reading parleml-fe's;
on LightGBM the same three with the Prep LightGBM's settings, the TabPrep one being AutoGluon's Prep LightGBM as
shipped), then each dataset's scores and parleml-fe's lifts over the arms of its own model.

    python fe_report.py results/tabarena24-fe.jsonl
    python fe_report.py results/tabarena24-fe.jsonl --csv results/tabarena24-fe.csv --fill docs/comparison.md
    python fe_report.py results/tabarena24-fe.jsonl --csv-datasets by-dataset.csv --csv-splits by-split.csv
    python fe_report.py results/tabarena24-fe-autogluon.jsonl results/tabarena24-fe-parleml.jsonl
    python fe_report.py results/all36-fe.jsonl --groups suites/all36.json
    python fe_report.py results/all36-fe.jsonl results/all36-fe-fewer-crosses.jsonl

With ``--groups`` the report opens with each family's table by group of tables (:func:`grouped_markdown`): the suites
of a set (:mod:`suite_sets`), each as one row with parleml-fe's lift over the other arms of its model on that group's
tables alone, and a last row over all tables, each counted once. The tables that follow read all tables together.

With ``--once`` the entries that read a table of the set a second time (``"reading_of"`` in the suite,
:func:`suite_sets.second_readings`) are left out of every table and file written, so each table weighs once.

The records may come from two environments, the AutoGluon arms fitted where no ParleML is installed and the
parleml-fe arm elsewhere or later: they must share what drives the stock models' training
(:data:`reporting.SHARED_LIBRARIES`, the settings and the machine; PyTorch among the neural net's records alone, the
one family that trains with it, so a file of the other families from an environment without PyTorch reports with
the neural net's), never ParleML's versions (:func:`comparison_records`). A family absent from a file is absent from
its records only: each family's table reads the records it has.

A reference model's records (:data:`compare_fe.REFERENCE_MODELS`, fitted on another machine, with a GPU) follow the
families' tables as a reference for perspective (:func:`reference_markdown`): its scores on the raw columns, its
times and the tables it skipped as beyond its model's limits, with no rank and no lift. When its ``parleml-fe`` arm
ran (the same model reading parleml-fe's attributes for a foundation model), a part of the section sets that arm
against the raw columns (:func:`foundation_markdown`): the headline, lift, interval and wins, ties and losses as the
families' tables give them, the columns and the seconds, each dataset's row, and the tables where the arm was skipped
because parleml-fe builds no column for a foundation model there, which are in no average. TabPrep runs with no
foundation model. Its records must be one run of their own; they are no part of the families' checks.

Each family's table reads the datasets every arm ran, on the splits (TabArena's repeats and folds) every arm ran
there, and opens with the headline: parleml-fe against TabPrep's feature engineering on the identical model (the stock
model; on LightGBM also the Prep LightGBM's settings, where TabPrep's arm is AutoGluon's Prep LightGBM as shipped), its
wins, ties and losses over the datasets and its lift over all datasets (:mod:`reporting`: ``1 -`` the geometric mean
of the datasets' error ratios, in percent) with its 95% interval from resampling the datasets. Each row then gives:

- the **mean rank** among the arms run (1 the best; tied errors share their mean rank; a failed fit ranks last);
- its **lift** over each reference arm over all datasets, with that interval, and how many datasets its
  row-resampled interval puts above, across and below zero (and how many datasets the lift reads, when a failed fit
  leaves one without a ratio);
- the median, over its fits, of the **columns** its model reads: what AutoGluon's model trains on after its own
  feature generators (TabPrep's, parleml-fe's), the mean over its bag fold models (:func:`arms.model_columns`);
- the median, over its fits, of the time from the training rows to the test rows' predictions, the same span for
  every arm (parleml-fe's one fit ahead of the model in its rows, the model's training, inside which each fold model
  fits its own feature generators, and its predictions, inside which they transform the test rows), of the
  prediction alone (from the test rows to their predictions, the same span for every arm: :mod:`compare_fe`'s
  ``predict_s``) and, apart, of parleml-fe's own time (its one fit and one fold model's transform of the test rows,
  the mean over the 5 fold models).

Under it, one row per dataset: each arm's score (the mean over the splits read) and each parleml-fe arm's lift over
the other arms of its model (:data:`PAIRS`), with its interval and verdict, so a reader sees which datasets carry the
headline.

Scores, times and column counts only. The error is ``1 - AUC`` for AUC and the loss itself for log-loss and RMSE.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd

from compare_fe import ARMS, FAMILIES, FAMILY_ARMS, FE_ARMS, REFERENCE_MODELS, VARIANT_ARM
from recording import split_label
from reporting import (
    LOW_MEMORY_MB,
    SHARED_LIBRARIES,
    Fits,
    Record,
    SplitId,
    as_lift,
    by_dataset,
    compare,
    lift_span,
    markdown,
    mean_score,
    overall_interval,
    overall_lift,
    read,
    restricted,
    runs,
    same_libraries,
    shared_splits,
    tally,
    unrated,
    verdict,
)
from scoring import error
from suite_sets import groups, second_readings

__all__ = ["BEGIN", "CSV_FIELDS", "DATASET_CSV_FIELDS", "END", "HEADLINES", "PAIRS", "REFERENCES",
           "SPLIT_CSV_FIELDS", "TITLES",
           "ArmRow", "DatasetRow", "FamilyTable", "FoundationTable", "Lift", "ReferenceRow", "comparison_csv",
           "comparison_markdown", "comparison_records", "datasets_csv", "fill", "foundation_markdown",
           "foundation_tables", "headline", "main", "reference_markdown", "references", "row_title", "splits_csv",
           "summarize"]

RAW, TABPREP, FE, PREP_RAW, PREP_LIGHTGBM, FE_PREP = ARMS
#: The arms each lift is measured against, in order: the stock model on the raw columns and with TabPrep's feature
#: engineering, then on LightGBM the Prep LightGBM's settings on the raw columns and AutoGluon's Prep LightGBM as
#: shipped (those settings with TabPrep).
REFERENCES = (RAW, TABPREP, PREP_RAW, PREP_LIGHTGBM)
#: Each parleml-fe arm and the arms it is measured against on its own model, the lifts of each dataset's row: the
#: stock model's raw columns and TabPrep, then the Prep LightGBM settings' raw columns and TabPrep (as shipped).
PAIRS = ((FE, RAW), (FE, TABPREP), (FE_PREP, PREP_RAW), (FE_PREP, PREP_LIGHTGBM))
#: The headline of each family's table: parleml-fe against TabPrep, each feeding the identical model.
HEADLINES = ((FE, TABPREP), (FE_PREP, PREP_LIGHTGBM))
#: Each arm's short title: the lifts' columns, the runs and the notes (:func:`row_title` names the rows).
TITLES: dict[str, str] = {RAW: "Raw columns", TABPREP: "TabPrep FE", FE: "parleml-fe",
                          PREP_RAW: "Prep LightGBM settings on raw columns",
                          PREP_LIGHTGBM: "AutoGluon Prep LightGBM as shipped",
                          FE_PREP: "parleml-fe with Prep LightGBM settings"}
#: Each family's title, as a row names its model (``TabPrep FE, same random forest``); a table's heading starts it with
#: a capital.
FAMILY_TITLES: dict[str, str] = {"lightgbm": "LightGBM", "xgboost": "XGBoost", "catboost": "CatBoost",
                                 "random_forest": "random forest", "extra_trees": "extra trees",
                                 "linear": "linear model", "neural_net": "neural net"}
#: The family whose AutoGluon model trains with PyTorch: only its records must name the same PyTorch, so the other
#: families' records may come from an environment without it.
TORCH_FAMILY = "neural_net"
#: The lines around the generated tables in a document (``--fill``): everything between them is replaced, so a
#: published table is never written by hand.
BEGIN = "<!-- BEGIN feature-engineering comparison: written by the benchmark harness (fe_report.py --fill) -->"
END = "<!-- END feature-engineering comparison -->"
#: Each reference's prefix in the CSV's columns.
CSV_PREFIXES = {RAW: "raw", TABPREP: "tabprep", PREP_RAW: "prep_lightgbm_raw", PREP_LIGHTGBM: "prep_lightgbm"}
#: The columns of the CSV (``--csv``), one line per family and arm: per reference, the lift over all datasets, its
#: interval, how many datasets it reads, and the wins, ties and losses.
CSV_FIELDS = ("family", "arm", "status", "datasets", "mean_rank",
              *(f"{p}_{field}" for p in CSV_PREFIXES.values()
                for field in ("lift_pct", "lift_low_pct", "lift_high_pct", "lifted", "wins", "ties", "losses")),
              "median_columns", "median_fit_predict_s", "median_predict_s", "median_feature_engineering_s",
              "fits", *(f"{p}_lift_median_pct" for p in CSV_PREFIXES.values()))
#: The columns of the datasets' CSV (``--csv-datasets``): one line per family, dataset and pair of arms, with the
#: parleml-fe arm's lift over the reference on that dataset, its interval, its verdict and the splits it covers.
DATASET_CSV_FIELDS = ("family", "dataset", "task", "metric", "arm", "reference", "lift_pct", "lift_low_pct",
                      "lift_high_pct", "verdict", "folds")
#: The columns of the splits' CSV (``--csv-splits``): one line per family, pair of arms and split, with the lift
#: over the datasets read on that split alone.
SPLIT_CSV_FIELDS = ("family", "arm", "reference", "repeat", "fold", "datasets", "lift_pct")
Status = Literal["measured", "not run", "reference"]
#: What the columns mean, under the tables.
NOTE = ("The mean rank is the arm's rank among the arms run on each dataset (1 the best), averaged. On each dataset "
        "an arm's error ratio is its error divided by the other arm's (the geometric mean over the splits read). A "
        "lift is 1 minus the geometric mean of those ratios over the datasets, in percent: +10% means a 10% lower "
        "error. A halved error and a doubled one cancel, and each dataset counts by its relative change. The "
        "bracket after it is its 95% interval, from resampling the datasets. W / T / L count the datasets where the "
        "arm's lift has a 95% interval (from resampling the held-out rows) above, across and below zero: a dataset "
        "is a tie unless that interval excludes zero. That interval holds the fitted models fixed: it does not "
        "include the noise of refitting with another seed, so one dataset's verdict can turn on a refit, and over "
        "many datasets a few wins or losses can be chance. A failed fit ranks last and is a loss; it has no ratio, "
        "so a lift that reads fewer datasets than W / T / L count says over how many. The error is 1 - AUC for AUC "
        "and the loss itself for log-loss and RMSE. TabPrep FE and parleml-fe each feed the same stock model, at "
        "AutoGluon's default settings. TabPrep runs as the model's own feature generators: AutoGluon fits them again "
        "in each of the 5 bag fold models on that fold model's training rows, and applies them to its held-out fold "
        "and to the test rows. parleml-fe is fitted once ahead of the model, its folds the same 5 bag folds: it plans "
        "once and fits a part of every fold on that fold's training rows, and each bag fold model reads its own "
        "fold's attributes. On the linear model and the neural net parleml-fe's output is a finished form "
        "(numbers filled and scaled, categories one-hot coded), which AutoGluon's model reads as it is in the "
        "parleml-fe row, its own input preparation left out, as ParleML's engine reads it; the other rows keep "
        "AutoGluon's model as it ships. "
        "On LightGBM the three are repeated with the Prep LightGBM's own tuned settings: on the raw "
        "columns, with TabPrep (AutoGluon Prep LightGBM as shipped), and with parleml-fe. Columns is the median over "
        "the fits of how many columns the model reads: what AutoGluon's model trains on after its own feature "
        "generators (TabPrep's, parleml-fe's), the mean over its 5 bag fold models. The times are medians over the "
        "fits, in seconds: from the training rows to the test rows' predictions, the same span for every arm "
        "(parleml-fe's one fit, the model's training, inside which each fold model fits its feature generators, and "
        "its predictions, inside which they transform the test rows), then the prediction alone, then parleml-fe's "
        "own time: its one fit and one fold model's transform of the test rows (the mean over the 5). TabPrep's "
        "generators run inside the model's time budget. The table "
        "of each family's datasets gives each arm's score, the mean over the splits read, and each parleml-fe arm's "
        "lift over the other arms of its model on that dataset, with its 95% interval from resampling the held-out "
        "rows.")


@dataclass(frozen=True)
class Lift:
    """An arm's lift over another arm over all datasets: ``1 -`` the geometric mean of the error ratios of the
    datasets with one (``lifted`` of them: a dataset where an arm failed has none), its 95% interval from resampling
    the datasets (none under two), the datasets won, tied and lost, and the median of the datasets' lifts (a mean
    that a few large wins carry sits well above its median)."""

    lift: float | None
    lifted: int
    wins: int
    ties: int
    losses: int
    interval: tuple[float, float] | None = None
    median: float | None = None
    #: How many of the ties have no error ratio (either arm's error is zero): :func:`reporting.unrated`.
    unrated: int = 0

    @property
    def measured(self) -> int:
        return self.wins + self.ties + self.losses


@dataclass(frozen=True)
class ArmRow:
    """One arm on one family."""

    family: str
    arm: str
    status: Status
    datasets: int = 0
    #: The dataset-splits read (a dataset counts once per split every arm ran on it).
    fits: int = 0
    mean_rank: float | None = None
    #: Its lift over each reference arm of the family (none over itself).
    lifts: Mapping[str, Lift] | None = None
    median_columns: float | None = None
    median_fit_predict_s: float | None = None
    median_predict_s: float | None = None
    median_fe_s: float | None = None


@dataclass(frozen=True)
class DatasetRow:
    """One dataset of a family's table: each arm's score (its mean over the splits read, "failed" when it failed on
    one, "–" for an arm not run) and each parleml-fe arm's lift over the other arms of its model, by the pair
    ``(parleml-fe arm, reference)`` of :data:`PAIRS` (:func:`reporting.compare`; none when not measured)."""

    dataset: str
    task: str
    metric: str
    scores: Mapping[str, str]
    lifts: Mapping[tuple[str, str], Mapping[str, Any] | None]


@dataclass(frozen=True)
class FamilyTable:
    """One family's table: its arms, its rows, the datasets and splits read, the datasets left out because an arm had
    no record there, and each dataset's row."""

    family: str
    rows: tuple[ArmRow, ...]
    datasets: tuple[str, ...]
    splits: tuple[SplitId, ...]
    left_out: tuple[str, ...]
    per_dataset: tuple[DatasetRow, ...] = ()

    @property
    def arms(self) -> tuple[str, ...]:
        return FAMILY_ARMS[self.family]

    @property
    def references(self) -> tuple[str, ...]:
        return tuple(r for r in REFERENCES if r in self.arms)

    @property
    def pairs(self) -> tuple[tuple[str, str], ...]:
        return tuple(p for p in PAIRS if set(p) <= set(self.arms))


@dataclass(frozen=True)
class ReferenceRow:
    """A reference model on the raw columns (:data:`compare_fe.REFERENCE_MODELS`): the datasets it scored on every
    split it ran, those it skipped as beyond its model's limits (with the reason) and those where a fit failed, the
    dataset-splits scored, the medians of its columns and times, and each dataset's score: its mean over the splits,
    ``"failed"`` or ``"skipped"``."""

    family: str
    datasets: tuple[str, ...]
    skipped: Mapping[str, str]
    failed: tuple[str, ...]
    fits: int
    median_columns: float | None
    median_fit_predict_s: float | None
    median_predict_s: float | None
    per_dataset: tuple[tuple[str, str, str, str], ...]

    @property
    def title(self) -> str:
        return f"{REFERENCE_MODELS[self.family].title} on raw columns"


@dataclass(frozen=True)
class FoundationTable:
    """A reference model's ``parleml-fe`` arm (the model reading parleml-fe's attributes for a foundation model)
    against its raw columns: the two arms' table in the families' shape (:class:`FamilyTable`), over the datasets where
    both were fitted, and the datasets where the ``parleml-fe`` arm was skipped (parleml-fe builds no column for a
    foundation model there), with the reason: they are in no average."""

    table: FamilyTable
    unchanged: Mapping[str, str]

    @property
    def family(self) -> str:
        return self.table.family

    @property
    def titles(self) -> dict[str, str]:
        """Each arm's row title: ``TabPFN-3 on raw columns``, ``parleml-fe, same TabPFN-3``."""
        title = REFERENCE_MODELS[self.family].title
        return {RAW: f"{title} on raw columns", FE: f"parleml-fe, same {title}"}


def row_title(arm: str, family: str) -> str:
    """An arm's row in a family's table: TabPrep's row names the model it runs inside (``TabPrep FE, same
    LightGBM``)."""
    return f"{TITLES[TABPREP]}, same {FAMILY_TITLES[family]}" if arm == TABPREP else TITLES[arm]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("results", nargs="+", help="results files written by compare_fe.py")
    parser.add_argument("--csv", help="also write the tables to this file as CSV, one line per family and arm")
    parser.add_argument("--csv-datasets", metavar="FILE",
                        help="also write each dataset's lifts to this file as CSV, one line per family, dataset and "
                             "pair of arms")
    parser.add_argument("--csv-splits", metavar="FILE",
                        help="also write each split's lift over its datasets to this file as CSV, one line per "
                             "family, pair of arms and split")
    parser.add_argument("--fill", action="append", default=[], metavar="DOCUMENT",
                        help="write the tables into this Markdown document, between its marked lines (repeatable)")
    parser.add_argument("--several-machines", action="store_true",
                        help="take records fitted on more than one machine (a fit made again elsewhere): with the "
                             "same libraries, settings and seed their scores compare; the seconds of fits made on "
                             "different machines do not")
    parser.add_argument("--groups", metavar="SUITE",
                        help="open with each family's lifts by group of tables: the suites of this set of suites "
                             "(suites/all36.json)")
    parser.add_argument("--once", metavar="SUITE",
                        help="count each table once: leave out the entries of this suite or set of suites that read "
                             "a table another entry already reads (suites/all36.json)")
    args = parser.parse_args(argv)
    again = second_readings(Path(args.once)) if args.once else {}
    every = comparison_records([r for r in read(Path(p) for p in args.results) if r["dataset"] not in again],
                               args.several_machines)
    found = [r for r in every if r["arm"] != VARIANT_ARM]
    tables = "\n\n".join(filter(None, [comparison_markdown(found, several_machines=args.several_machines),
                                       variants_markdown(found, every)]))
    grouped = [grouped_markdown(found, groups(Path(args.groups)))] if args.groups else []
    cast(io.TextIOWrapper, sys.stdout).reconfigure(encoding="utf-8")   # the table's dashes, on any console
    print("\n\n".join([*grouped, tables, *_fits_to_read_with_care(found)]))
    for path, text in ((args.csv, comparison_csv), (args.csv_datasets, datasets_csv), (args.csv_splits, splits_csv)):
        if path:
            Path(path).write_text(text(found), encoding="utf-8", newline="")
    for document in args.fill:
        fill(Path(document), tables)
    return 0


def comparison_records(records: Sequence[Record], several_machines: bool = False) -> list[Record]:
    """The comparison's records, refused when there are none or the families' records differ in what drives the stock
    models' training (:func:`reporting.same_libraries`; PyTorch among the neural net's records alone). ParleML's
    versions and code are no part of it: the AutoGluon arms may be fitted where no ParleML is installed, and keep
    their records when parleml-fe changes; each arm's own records are one run (:func:`reporting.runs`). A reference
    model's records are checked apart: one environment of their own. With ``several_machines`` (``--several-machines``)
    the families' records may come from more than one machine."""
    others = sorted({r["arm"] for r in records} - {*ARMS, VARIANT_ARM})
    if others:
        raise SystemExit(f"fe_report.py reads compare_fe.py's results; these hold the arm(s) {', '.join(others)}")
    if not records:
        raise SystemExit("no record of the comparison to report")
    compared = [r for r in records if r["roster"] not in REFERENCE_MODELS]
    if compared:
        same_libraries(compared, [name for name in SHARED_LIBRARIES if name != "torch"], several_machines)
        torch = [r for r in compared if r["roster"] == TORCH_FAMILY]
        if torch:
            same_libraries(torch, several_machines=several_machines)
    for family in REFERENCE_MODELS:
        mine = [r for r in records if r["roster"] == family]
        if mine:
            same_libraries(mine)
    return list(records)


def summarize(records: Sequence[Record]) -> list[FamilyTable]:
    """Each family's table, for every family with a record, in the comparison's order."""
    found = {r["roster"] for r in records}
    return [_family(f, [r for r in records if r["roster"] == f]) for f in FAMILIES if f in found]


def _family(family: str, records: Sequence[Record]) -> FamilyTable:
    arms = FAMILY_ARMS[family]
    present = [a for a in arms if any(r["arm"] == a for r in records)]
    references = [r for r in REFERENCES if r in present]
    fits_of: dict[str, Fits] = {}
    left_out = []
    for dataset, fits in by_dataset(records).items():
        # The splits every arm ran, but those where every arm failed.
        splits = [s for s in shared_splits(fits, present) if not all("error" in fits[(s, a)] for a in present)]
        if splits:
            fits_of[dataset] = {k: r for k, r in fits.items() if k[0] in splits}
        else:
            left_out.append(dataset)
    ranks = [pd.Series({a: _error(fits, a) for a in present}).rank(method="average") for fits in fits_of.values()]
    # Each arm's lift over each reference on each dataset, measured once for the rows and for the datasets' table.
    lifts = {(arm, reference): {dataset: _dataset_lift(fits, arm, reference) for dataset, fits in fits_of.items()}
             for arm in present for reference in references if reference != arm}
    rows = []
    for arm in arms:
        if arm not in present:
            rows.append(ArmRow(family, arm, "not run"))
            continue
        ran = [r for fits in fits_of.values() for (_, a), r in fits.items() if a == arm and "error" not in r]
        rows.append(ArmRow(
            family, arm, "measured", datasets=len(fits_of),
            fits=sum(len({s for s, _ in fits}) for fits in fits_of.values()),
            mean_rank=float(np.mean([r[arm] for r in ranks])) if ranks else None,
            lifts={reference: _lift(list(lifts[(arm, reference)].values()), arm) for reference in references
                   if (arm, reference) in lifts},
            median_columns=float(np.median([r["columns"]["mean"] for r in ran])) if ran else None,
            median_fit_predict_s=float(np.median([_fit_predict_seconds(r) for r in ran])) if ran else None,
            median_predict_s=float(np.median([r["predict_s"] for r in ran])) if ran else None,
            median_fe_s=float(np.median([r["fe_fit_s"] + r["fe_transform_s"] for r in ran]))
            if ran and arm in FE_ARMS else None))
    per_dataset = tuple(
        DatasetRow(dataset, str(next(iter(fits.values()))["task"]), _metric(fits),
                   {arm: mean_score(fits, arm, sorted({s for s, _ in fits})) for arm in arms},
                   {pair: lifts.get(pair, {}).get(dataset) for pair in PAIRS if set(pair) <= set(arms)})
        for dataset, fits in fits_of.items())
    splits = sorted({s for fits in fits_of.values() for s, _ in fits})
    return FamilyTable(family, tuple(rows), tuple(fits_of), tuple(splits), tuple(left_out), per_dataset)


def _dataset_lift(fits: Fits, arm: str, reference: str) -> dict[str, Any] | None:
    """``arm``'s lift over ``reference`` on one dataset (:func:`reporting.compare`); none where both failed, or each
    failed on a split the other ran, so the dataset is not counted."""
    x = compare(fits, reference, _metric(fits), ours=arm)
    return None if x is not None and x.get("failed") in ("both", "each") else x


def _lift(lifts: Sequence[Mapping[str, Any] | None], arm: str) -> Lift:
    """``arm``'s lift over a reference over all datasets, from its lift on each (:func:`_dataset_lift`)."""
    _, count, log_ratios = tally(lifts, arm)
    return Lift(overall_lift(log_ratios), len(log_ratios), count["win"], count["tie"], count["loss"],
                interval=overall_interval(log_ratios),
                median=float(as_lift(np.median(log_ratios))) if log_ratios else None, unrated=unrated(lifts))


def _metric(fits: Fits) -> str:
    return str(next(iter(fits.values()))["metric"])


def _error(fits: Fits, arm: str) -> float:
    """The arm's error on a dataset, of its mean score over the splits read; infinite when it failed on one."""
    mine = [r for (_, a), r in fits.items() if a == arm]
    if any("error" in r for r in mine):
        return float("inf")
    return error(_metric(fits), float(np.mean([r["score"] for r in mine])))


def _fit_predict_seconds(r: Record) -> float:
    """The time from the training rows to the test rows' predictions: the fit (``fit_s``: parleml-fe's one fit ahead
    of the model, then the model's training, inside which each fold model fits its own feature generators) and the
    prediction (``predict_s``, inside which they transform the test rows)."""
    return float(r["fit_s"]) + float(r["predict_s"])


def _lift_text(lift: Lift) -> str:
    """A lift over all datasets with its interval, and over how many datasets when not all."""
    if lift.lift is None:
        return "no lift measured"
    bracket = f" [{lift.interval[0]:+.2f}, {lift.interval[1]:+.2f}]" if lift.interval else ""
    return f"{lift.lift:+.2f}%{bracket}{lift_span(lift.lifted, lift.measured)}"


def _tally(lift: Lift) -> str:
    """"2 wins, 1 tie, 0 losses over 3 datasets": each word singular for one."""
    def count(n: int, one: str, many: str) -> str:
        return f"{n} {one if n == 1 else many}"
    no_ratio = (f" (of the ties, {lift.unrated} without an error ratio: an arm's error is zero there)"
                if lift.unrated else "")
    return (f"{count(lift.wins, 'win', 'wins')}, {count(lift.ties, 'tie', 'ties')}, "
            f"{count(lift.losses, 'loss', 'losses')} over {count(lift.measured, 'dataset', 'datasets')}{no_ratio}")


def _lift_cell(row: ArmRow, reference: str) -> str:
    if row.arm == reference:
        return "reference"
    lift = (row.lifts or {}).get(reference)
    if lift is None or not lift.measured:
        return "–"
    return f"{_lift_text(lift)} ({lift.wins} W / {lift.ties} T / {lift.losses} L)"


def headline(table: FamilyTable) -> str:
    """parleml-fe against TabPrep's feature engineering, each inside the identical model (:data:`HEADLINES`: the
    stock model, and on LightGBM the Prep LightGBM's settings, where TabPrep's arm is AutoGluon's Prep LightGBM as
    shipped): wins, ties, losses, and the lift over all datasets with its interval."""
    lines = []
    for fe, reference in HEADLINES:
        if not {fe, reference} <= set(table.arms):
            continue
        row = next(r for r in table.rows if r.arm == fe)
        label = f"**{row_title(fe, table.family)} against {row_title(reference, table.family)}:**"
        lift = (row.lifts or {}).get(reference)
        if lift is None or not lift.measured:
            ran = row.status != "not run" and reference in {r.arm for r in table.rows if r.status == "measured"}
            lines.append(f"{label} {'no dataset measured' if ran else 'not run'}.")
            continue
        lines.append(f"{label} {_tally(lift)}; lift over all datasets {_lift_text(lift)}.")
    return "\n\n".join(lines)


def _without(table: FamilyTable, without: FamilyTable | None, names: Sequence[str]) -> str:
    """The family's headline again without the tables for non-commercial use (``names``) it measured, or ``""``."""
    mine = [n for n in names if n in table.datasets]
    if without is None or not mine:
        return ""
    return (f"Without the {len(mine)} table{'s' if len(mine) != 1 else ''} whose licence allows non-commercial use "
            f"only ({', '.join(mine)}):\n\n{headline(without)}")


def _family_markdown(table: FamilyTable, level: str, without: FamilyTable | None = None,
                     names: Sequence[str] = ()) -> str:
    head = ["Arm", "Mean rank", *(f"Lift over {TITLES[r] if r != RAW else 'raw columns'}" for r in table.references),
            "Columns", "Fit + predict (s)", "Predict (s)", "Feature engineering (s)"]
    rows = []
    for r in table.rows:
        if r.status != "measured":
            rows.append([row_title(r.arm, table.family), r.status, *("–" for _ in head[2:])])
            continue
        rows.append([row_title(r.arm, table.family), _number(r.mean_rank, "{:.2f}"),
                     *(_lift_cell(r, reference) for reference in table.references),
                     _number(r.median_columns, "{:,.0f}"), _number(r.median_fit_predict_s, "{:,.1f}"),
                     _number(r.median_predict_s, "{:,.2f}"),
                     _number(r.median_fe_s, "{:,.1f}")])
    read_ = (f"{len(table.datasets)} dataset{'s' if len(table.datasets) != 1 else ''}, {_splits_text(table.splits)}."
             if table.datasets else "No dataset that every arm ran.")
    if table.left_out:
        read_ += f" Left out, as not every arm ran on them: {', '.join(table.left_out)}."
    title = FAMILY_TITLES[table.family]
    parts = [f"{level} {title[0].upper()}{title[1:]}", headline(table), _without(table, without, names), read_,
             markdown(head, rows)]
    parts = [p for p in parts if p]
    if table.per_dataset:
        parts.append(_datasets_markdown(table))
    return "\n\n".join(parts)


def grouped_markdown(records: Sequence[Record], found: Sequence[Mapping[str, Any]], level: str = "###") -> str:
    """Each family's lifts by group of tables: a row per group of ``found`` (:func:`suite_sets.groups`) with how many
    of its tables every arm ran and each parleml-fe arm's lift over the other arms of its model on those tables alone
    (the lift, its interval, the tables won, tied and lost, as in the family's own table), then a row over all
    tables, each counted once whatever groups have it, a second reading of a table (a group's ``again``,
    :func:`suite_sets.groups`) left out of it."""
    again = {name: base for group in found for name, base in group.get("again", {}).items()}
    parts = [f"{level[:-1] or '#'} By group of tables"]
    for whole in summarize(records):
        mine = [r for r in records if r["roster"] == whole.family]
        head = ["Tables", "Measured", *(f"{TITLES[fe]} over {TITLES[ref] if ref != RAW else 'raw columns'}"
                                        for fe, ref in whole.pairs)]

        def row(title: str, table: FamilyTable, planned: int, pairs: Sequence[tuple[str, str]] = whole.pairs
                ) -> list[str]:
            by_arm = {r.arm: r for r in table.rows}
            return [title, f"{len(table.datasets)} of {planned}", *(_lift_cell(by_arm[fe], ref) for fe, ref in pairs)]

        rows = []
        for group in found:
            names = set(group["datasets"])
            rows.append(row(group["title"], _family(whole.family, [r for r in mine if r["dataset"] in names]),
                            len(names)))
        every = {name for group in found for name in group["datasets"]} | set(whole.datasets) | set(whole.left_out)
        once = _family(whole.family, [r for r in mine if r["dataset"] not in again]) if again else whole
        rows.append(row("All tables, each once", once, len(every - set(again))))
        names = set(restricted(mine))
        if names:
            free = _family(whole.family, [r for r in mine if r["dataset"] not in set(again) | names])
            rows.append(row("All tables for any use, each once", free, len(every - set(again) - names)))
        title = FAMILY_TITLES[whole.family]
        parts += [f"{level} {title[0].upper()}{title[1:]}", markdown(head, rows)]
    parts.append("A table that two groups hold is fitted once and counts in each of them, and once in a row over all "
                 "tables. Measured: the group's tables that every arm ran.")
    if restricted(records):
        parts.append("For any use: without the tables whose licence allows non-commercial use only ("
                     + ", ".join(restricted(records)) + ").")
    if again:
        parts.append("Read twice, counted once in a row over all tables: "
                     + "; ".join(f"{name} reads the rows of {base} with other roles declared, and counts in its "
                                 f"group's row only" for name, base in again.items()) + ".")
    return "\n\n".join(parts)


def _splits_text(splits: Sequence[SplitId]) -> str:
    """The splits read: ``folds 0, 1, 2`` on repeat 0 alone, else each repeat's folds."""
    by_repeat: dict[int, list[int]] = {}
    for repeat, fold in splits:
        by_repeat.setdefault(repeat, []).append(fold)

    def folds(numbers: Sequence[int]) -> str:
        return f"fold{'s' if len(numbers) != 1 else ''} {', '.join(map(str, numbers))}"

    if set(by_repeat) == {0}:
        return folds(by_repeat[0])
    return "; ".join(f"repeat {repeat} {folds(numbers)}" for repeat, numbers in sorted(by_repeat.items()))


def _datasets_markdown(table: FamilyTable) -> str:
    """Each dataset's scores and each parleml-fe arm's lifts on it over the other arms of its model, the datasets
    smallest first."""
    head = ["Dataset", "Task", "Metric", *(row_title(a, table.family) for a in table.arms),
            *(f"{TITLES[fe]} over {TITLES[r] if r != RAW else 'raw columns'}" for fe, r in table.pairs)]
    rows = [[d.dataset, d.task, d.metric, *(d.scores[a] for a in table.arms),
             *(_dataset_lift_cell(d.lifts.get(pair), pair[0]) for pair in table.pairs)]
            for d in table.per_dataset]
    return markdown(head, rows)


def _dataset_lift_cell(lift: Mapping[str, Any] | None, ours: str) -> str:
    if lift is None:
        return "–"
    if "failed" in lift:
        return f"{TITLES[lift['failed']]} failed ({verdict(lift, ours)})"
    lo, hi = lift["ci"]
    return f"{lift['lift']:+.2f}% [{lo:+.2f}, {hi:+.2f}] {verdict(lift, ours)}"


def _number(value: float | None, form: str) -> str:
    return "–" if value is None else form.format(value)


def references(records: Sequence[Record]) -> list[ReferenceRow]:
    """Each reference model's row (:class:`ReferenceRow`) on the raw columns, for every reference with a record, in
    :data:`compare_fe.REFERENCE_MODELS`' order. Its ``parleml-fe`` arm is reported apart (:func:`foundation_tables`)."""
    out = []
    for family in REFERENCE_MODELS:
        if not any(r["roster"] == family for r in records):
            continue
        mine = [r for r in records if r["roster"] == family and r["arm"] == RAW]
        datasets, skipped, failed, cells = [], {}, [], []
        for dataset, fits in by_dataset(mine).items():
            splits = sorted({s for s, _ in fits})
            reasons = [r["skipped"] for r in fits.values() if "skipped" in r]
            if reasons:
                skipped[dataset], cell = reasons[0], "skipped"
            else:
                cell = mean_score(fits, RAW, splits)
                (failed if cell == "failed" else datasets).append(dataset)
            cells.append((dataset, str(next(iter(fits.values()))["task"]), _metric(fits), cell))
        ran = [r for r in mine if r["dataset"] in datasets]
        out.append(ReferenceRow(
            family, tuple(datasets), skipped, tuple(failed), fits=len(ran),
            median_columns=float(np.median([r["columns"]["mean"] for r in ran])) if ran else None,
            median_fit_predict_s=float(np.median([_fit_predict_seconds(r) for r in ran])) if ran else None,
            median_predict_s=float(np.median([r["predict_s"] for r in ran])) if ran else None,
            per_dataset=tuple(cells)))
    return out


def reference_markdown(row: ReferenceRow, records: Sequence[Record], level: str = "###") -> str:
    """A reference model's section: what it is, its row on the raw columns (no rank and no lift), each dataset's
    score, its ``parleml-fe`` arm against the raw columns when that arm ran (:func:`foundation_markdown`), and what
    made its numbers."""
    ref = REFERENCE_MODELS[row.family]
    found = next((f for f in foundation_tables(records) if f.family == row.family), None)
    beside = ("Neither TabPrep nor parleml-fe runs with it, so its row has no rank and no lift." if found is None else
              f"Its row has no rank and no lift; {ref.title} reading parleml-fe's attributes is set against it below.")
    intro = (f"A reference for perspective, not a family of the comparison: {ref.title}, a tabular foundation model, "
             f"fitted by AutoGluon's own model of it ({ref.key}) at AutoGluon's defaults, on the dataset's own "
             f"columns, with a GPU. {beside} "
             "Its times come from its own machine and are not comparable with the families' times.")
    read_ = (f"{len(row.datasets)} dataset{'s' if len(row.datasets) != 1 else ''}, {row.fits} dataset-splits."
             if row.datasets else "No dataset scored.")
    if row.skipped:
        read_ += (" Skipped, beyond the limits of AutoGluon's model: "
                  + "; ".join(f"{dataset} ({reason})" for dataset, reason in row.skipped.items()) + ".")
    if row.failed:
        read_ += f" Failed: {', '.join(row.failed)}."
    head = ["Model", "Datasets", "Skipped", "Columns", "Fit + predict (s)", "Predict (s)"]
    table = markdown(head, [[row.title, str(len(row.datasets)), str(len(row.skipped)),
                             _number(row.median_columns, "{:,.0f}"), _number(row.median_fit_predict_s, "{:,.1f}"),
                             _number(row.median_predict_s, "{:,.2f}")]])
    datasets = markdown(["Dataset", "Task", "Metric", row.title], [list(cells) for cells in row.per_dataset])
    mine = [r for r in records if r["roster"] == row.family and "skipped" not in r]
    titles = found.titles if found is not None else {RAW: row.title}
    made = runs([{**r, "versions": {**r["versions"], **r.get("model_versions", {})}} for r in mine], [*titles],
                titles) if mine else ""
    fe = foundation_markdown(found, f"{level}#") if found is not None else ""
    return "\n\n".join(p for p in [f"{level} {row.title} (a reference)", intro, read_, table, datasets, fe, made]
                       if p)


def foundation_tables(records: Sequence[Record]) -> list[FoundationTable]:
    """Each reference model's ``parleml-fe`` arm against its raw columns (:class:`FoundationTable`), for every
    reference whose ``parleml-fe`` arm has a record, in :data:`compare_fe.REFERENCE_MODELS`' order. A table beyond the
    model's limits (both arms skipped) is in neither arm; one where the ``parleml-fe`` arm alone was skipped is listed
    with the reason, and is in no average."""
    out = []
    for family in REFERENCE_MODELS:
        mine = [r for r in records if r["roster"] == family]
        if not any(r["arm"] == FE for r in mine):
            continue
        raw_fitted = {r["dataset"] for r in mine if r["arm"] == RAW and "skipped" not in r}
        fe_fitted = {r["dataset"] for r in mine if r["arm"] == FE and "skipped" not in r}
        unchanged = {r["dataset"]: str(r["skipped"]) for r in mine if r["arm"] == FE and "skipped" in r
                     and r["dataset"] in raw_fitted and r["dataset"] not in fe_fitted}
        fitted = [r for r in mine if "skipped" not in r and r["dataset"] not in unchanged]
        out.append(FoundationTable(_family(family, fitted), unchanged))
    return out


def foundation_markdown(found: FoundationTable, level: str = "####") -> str:
    """A reference model's ``parleml-fe`` arm against its raw columns: what the two arms are, the headline (wins,
    ties, losses and the lift over all datasets with its interval, as the families' headlines), the datasets read and
    those skipped, the two rows (the lift, the columns and the seconds) and each dataset's row."""
    table, titles = found.table, found.titles
    ref = REFERENCE_MODELS[found.family]
    intro = (f"{ref.title} reading the attributes of parleml-fe fitted for a foundation model (family=\"foundation\", "
             "at its defaults: the declared columns as they are, with the content of the text, date, code, domain "
             "and messy columns), fitted ahead of the model on the same 5 bag folds as for the families, against "
             f"{ref.title} on the dataset's own columns: the same model at AutoGluon's defaults on the same machine. "
             "There is no TabPrep row: TabPrep is built for tree models. On a table where parleml-fe builds no column "
             "for a foundation model, its output is the table's own columns: the arm is skipped there, and that "
             "table is in no average.")
    by_arm = {r.arm: r for r in table.rows}
    lift = (by_arm[FE].lifts or {}).get(RAW)
    label = f"**{titles[FE]} against {titles[RAW]}:**"
    headline_ = (f"{label} {_tally(lift)}; lift over all datasets {_lift_text(lift)}." if lift and lift.measured
                 else f"{label} no dataset measured.")
    read_ = (f"{len(table.datasets)} dataset{'s' if len(table.datasets) != 1 else ''}, {_splits_text(table.splits)}."
             if table.datasets else "No dataset that both arms ran.")
    if found.unchanged:
        read_ += (" Skipped, as parleml-fe builds no column for a foundation model there: "
                  + ", ".join(found.unchanged) + ".")
    if table.left_out:
        read_ += f" Left out, as not both arms ran on them: {', '.join(table.left_out)}."
    head = ["Arm", "Lift over raw columns", "Columns", "Fit + predict (s)", "Predict (s)", "Feature engineering (s)"]
    rows = []
    for r in table.rows:
        if r.status != "measured":
            rows.append([titles[r.arm], r.status, *("–" for _ in head[2:])])
            continue
        rows.append([titles[r.arm], _lift_cell(r, RAW), _number(r.median_columns, "{:,.0f}"),
                     _number(r.median_fit_predict_s, "{:,.1f}"), _number(r.median_predict_s, "{:,.2f}"),
                     _number(r.median_fe_s, "{:,.1f}")])
    parts = [f"{level} parleml-fe in front of {ref.title}", intro, headline_, read_, markdown(head, rows)]
    if table.per_dataset:
        parts.append(_datasets_markdown(table))
    return "\n\n".join(parts)


def comparison_markdown(records: Sequence[Record], level: str = "###", several_machines: bool = False) -> str:
    """The tables as a document shows them (``--fill``): each family's under a heading of ``level``, each reference
    model's section, what the columns mean, and what made the numbers (the families' records from more than one
    machine when ``several_machines``)."""
    compared = [r for r in records if r["roster"] not in REFERENCE_MODELS]
    names = restricted(compared)
    free = {t.family: t for t in summarize([r for r in compared if r["dataset"] not in names])} if names else {}
    tables = [_family_markdown(t, level, free.get(t.family), names) for t in summarize(compared)]
    extra = [reference_markdown(row, records, level) for row in references(records)]
    return "\n\n".join([*tables, *extra, *([NOTE, _runs(compared, several_machines)] if compared else [])])


def _runs(records: Sequence[Record], several_machines: bool = False) -> str:
    """What made the families' numbers (:func:`reporting.runs`). Records of the families but the neural net from an
    environment without the neural net's PyTorch (:data:`TORCH_FAMILY`): PyTorch is said once, for the neural net."""
    arms = [a for a in ARMS if any(r["arm"] == a for r in records)]
    torch = sorted({str(r["versions"].get("torch")) for r in records if r["roster"] == TORCH_FAMILY})
    if len({r["versions"].get("torch") for r in records}) <= 1:
        return runs(records, arms, TITLES, several_machines)
    without = [{**r, "versions": {k: v for k, v in r["versions"].items() if k != "torch"}} for r in records]
    title = FAMILY_TITLES[TORCH_FAMILY]
    made = runs(without, arms, TITLES, several_machines)
    return made + "".join(f"\n- {title[0].upper()}{title[1:]}: torch {v}" for v in torch)


def variants_markdown(records: Sequence[Record], every: Sequence[Record], level: str = "###") -> str:
    """Each variant of parleml-fe's settings (the records of :data:`compare_fe.VARIANT_ARM`, by ``variant``) against
    parleml-fe at its defaults and against the raw columns, family by family, on the datasets and splits all three
    ran: the same lifts, intervals and wins, ties and losses as the families' tables. ``records`` holds the main
    file's arms, ``every`` the variants' records too."""
    parts = []
    variants = [r for r in every if r["arm"] == VARIANT_ARM]
    for name in dict.fromkeys(r["variant"] for r in variants):
        mine = [r for r in variants if r["variant"] == name]
        settings = ", ".join(f"`{k} = {json.dumps(v)}`" for k, v in mine[0]["fe_settings"].items())
        for family in [f for f in FAMILIES if any(r["roster"] == f for r in mine)]:
            fits = by_dataset([*(r for r in records if r["roster"] == family and r["arm"] in (FE, RAW)),
                               *(r for r in mine if r["roster"] == family)])
            lines = []
            for reference in (FE, RAW):
                lift = _lift([_dataset_lift(f, VARIANT_ARM, reference) for f in fits.values()
                              if {VARIANT_ARM, reference} <= {arm for _, arm in f}], VARIANT_ARM)
                against = "parleml-fe at its defaults" if reference == FE else "the raw columns"
                lines.append(f"**{name} against {against}:** " + (
                    f"{_tally(lift)}; lift over all datasets {_lift_text(lift)}." if lift.measured
                    else "no dataset measured."))
            builds = [sorted({str(r.get("parleml_fe_code")) for r in rows if r["roster"] == family})
                      for rows in ([r for r in records if r["arm"] == FE], mine)]
            if builds[0] and builds[0] != builds[1]:
                # Two builds of parleml-fe: the difference is no longer of the settings alone, so the table says so.
                lines.append("The two ran on different builds of parleml-fe (code " + ", ".join(builds[1])
                             + " against " + ", ".join(builds[0]) + " at the defaults): the difference is of the "
                             "builds and the settings together.")
            parts += [f"{level} Settings {name} against the defaults: {FAMILY_TITLES[family]}",
                      f"parleml-fe with {settings}; every other setting at its default.", *lines]
    return "\n\n".join(parts)


def comparison_csv(records: Sequence[Record]) -> str:
    """The tables as CSV (``--csv``): one line per family and arm, the fields of :data:`CSV_FIELDS` (an empty field
    where an arm has no value), then one line per reference model (status ``reference``: its datasets, columns,
    times and dataset-splits, no rank and no lift), each followed, when its ``parleml-fe`` arm ran, by that arm's line
    in the families' shape (its lift over the raw columns in the ``raw_`` fields, over the datasets both arms ran)."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(CSV_FIELDS)
    for table in summarize(records):
        for r in table.rows:
            writer.writerow(_arm_line(r))
    found = {f.family: f for f in foundation_tables(records)}
    for row in references(records):
        named = {"family": row.family, "arm": RAW, "status": "reference", "datasets": len(row.datasets),
                 "median_columns": row.median_columns, "median_fit_predict_s": row.median_fit_predict_s,
                 "median_predict_s": row.median_predict_s, "fits": row.fits}
        writer.writerow(_csv_values([named.get(f) for f in CSV_FIELDS]))
        if row.family in found:
            writer.writerow(_arm_line(next(r for r in found[row.family].table.rows if r.arm == FE)))
    return out.getvalue()


def _arm_line(r: ArmRow) -> list[Any]:
    """One arm's CSV line (:data:`CSV_FIELDS`), an empty field where it has no value."""
    values: list[Any] = [r.family, r.arm, r.status]
    if r.status == "measured":
        values += [r.datasets, r.mean_rank]
        for reference in CSV_PREFIXES:
            lift = (r.lifts or {}).get(reference)
            low, high = lift.interval if lift and lift.interval else (None, None)
            values += ([lift.lift, low, high, lift.lifted, lift.wins, lift.ties, lift.losses]
                       if lift else [None] * 7)
        values += [r.median_columns, r.median_fit_predict_s, r.median_predict_s, r.median_fe_s, r.fits]
        values += [lift.median if (lift := (r.lifts or {}).get(reference)) else None
                   for reference in CSV_PREFIXES]
    return _csv_values(values + [None] * (len(CSV_FIELDS) - len(values)))


def _tables(records: Sequence[Record]) -> list[FamilyTable]:
    """Every table with lifts: each family's (:func:`summarize`), then each reference's ``parleml-fe`` arm against its
    raw columns (:func:`foundation_tables`)."""
    return [*summarize(records), *(f.table for f in foundation_tables(records))]


def _csv_values(values: Sequence[Any]) -> list[Any]:
    return ["" if v is None else round(v, 6) if isinstance(v, float) else v for v in values]


def _csv(fields: Sequence[str], lines: Sequence[Sequence[Any]]) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(fields)
    for values in lines:
        writer.writerow(_csv_values(values))
    return out.getvalue()


def datasets_csv(records: Sequence[Record]) -> str:
    """Each dataset's lifts as CSV (``--csv-datasets``): one line per family, dataset and pair of arms of
    :data:`PAIRS`, the fields of :data:`DATASET_CSV_FIELDS`. A pair where an arm failed has a verdict and no lift; a
    pair not measured on a dataset has no line. A reference's ``parleml-fe`` arm over its raw columns follows the
    families' lines (:func:`foundation_tables`)."""
    lines: list[list[Any]] = []
    for table in _tables(records):
        for row in table.per_dataset:
            for (arm, reference), lift in row.lifts.items():
                if lift is None:
                    continue
                low, high = lift.get("ci", (None, None))
                lines.append([table.family, row.dataset, row.task, row.metric, arm, CSV_PREFIXES[reference],
                              lift.get("lift"), low, high, verdict(lift, arm), lift.get("folds")])
    return _csv(DATASET_CSV_FIELDS, lines)


def splits_csv(records: Sequence[Record]) -> str:
    """Each split's lift over its datasets as CSV (``--csv-splits``): one line per family, pair of arms of
    :data:`PAIRS` and split, the fields of :data:`SPLIT_CSV_FIELDS`. A split's lift reads the datasets with an
    error ratio on that split, so it shows how far the lift over all datasets moves from one split of the data to
    the next. A reference's ``parleml-fe`` arm over its raw columns follows the families' lines."""
    lines: list[list[Any]] = []
    for table in _tables(records):
        for pair in table.pairs:
            by_split: dict[SplitId, list[float]] = {}
            for row in table.per_dataset:
                for split, ratio in ((row.lifts.get(pair) or {}).get("split_log_ratios") or {}).items():
                    if np.isfinite(ratio):
                        by_split.setdefault(split, []).append(float(ratio))
            for (repeat, fold), ratios in sorted(by_split.items()):
                lines.append([table.family, pair[0], CSV_PREFIXES[pair[1]], repeat, fold, len(ratios),
                              overall_lift(ratios)])
    return _csv(SPLIT_CSV_FIELDS, lines)


def _fits_to_read_with_care(records: Sequence[Record]) -> list[str]:
    """The failed fits and those that ran short of memory (printed, not filled into the documents)."""
    notes = []
    failed = [f"{_fit(r)} ({r['error']})" for r in records if "error" in r]
    if failed:
        notes.append(f"Failed fits: {', '.join(failed)}.")
    short = [f"{_fit(r)} ({r['min_avail_mb']:,} MB)" for r in records
             if "min_avail_mb" in r and r["min_avail_mb"] < LOW_MEMORY_MB]
    if short:
        notes.append(f"Ran under {LOW_MEMORY_MB:,} MB of free memory, where AutoGluon trains less: {', '.join(short)}.")
    return notes


def _fit(r: Record) -> str:
    return f"{r['dataset']} {split_label((r['repeat'], r['fold']))} {r['roster']} {TITLES[r['arm']]}"


def fill(path: Path, text: str) -> None:
    """Replace what stands between :data:`BEGIN` and :data:`END` in the document at ``path`` with ``text``, keeping
    the document's line endings; a document without both lines, once each and in that order, is refused."""
    raw = path.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in raw else "\n"
    lines = raw.replace("\r\n", "\n").split("\n")
    begins = [i for i, x in enumerate(lines) if x.strip() == BEGIN]
    ends = [i for i, x in enumerate(lines) if x.strip() == END]
    if len(begins) != 1 or len(ends) != 1 or begins[0] > ends[0]:
        raise SystemExit(f"{path}: the comparison's place is marked by one line\n  {BEGIN}\nand, after it, one line\n"
                         f"  {END}")
    out = [*lines[:begins[0] + 1], "", *text.split("\n"), "", *lines[ends[0]:]]
    path.write_bytes(newline.join(out).encode("utf-8"))


if __name__ == "__main__":
    sys.exit(main())
