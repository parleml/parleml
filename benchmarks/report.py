# SPDX-License-Identifier: MIT
"""Read the results and print one table per roster: each dataset's scores, ParleML's lift and its interval, the fit
and prediction times, the columns each arm's model reads and the model ParleML shipped; then, on a roster of several
families, one table per family, of each arm's model of that family.

    python report.py results/tabarena24-ensemble.jsonl
    python report.py results/tabarena24-ensemble*.jsonl --markdown results/REPORT.md

The **lift** on a dataset is how much lower ParleML's error is than the other arm's: ``1 -`` the geometric mean of
ParleML's error divided by the other arm's over the splits (TabArena's repeats and folds) both ran, in percent (the
error is ``1 - AUC`` for AUC, the loss itself for log-loss and RMSE). Its 95% interval comes from resampling the
held-out rows of every split, the same rows for both arms (:mod:`reporting`). A lift whose interval lies above zero is
a win, below zero a loss, and across zero a tie. A fit that failed is a loss for its arm; a split where both arms
failed is listed and left out. Under each table, the headline: the wins, ties and losses, and the lift over all
datasets, ``1 -`` the geometric mean of the datasets' error ratios, with its 95% interval from resampling the
datasets, then each arm's median fit and prediction times and how many times ParleML's took. A prediction time is one
call of the fitted arm on the split's held-out rows, its feature engineering and every bag fold model included
(:func:`run.run_one`). Then each arm's median columns a model reads and how many times fewer (or more) ParleML's
models read: a model's columns are those it trains on after its own feature generators (TabPrep's, ParleML's), the
mean over its bag fold models (:func:`arms.fold_model_columns`).

The roster's table compares what each arm ships: the weighted ensemble of its models. On a roster of several families
(``ensemble``), each family's table compares the arms' models of that family (:func:`family_fit`, the model each fit
names in ``family_models``), from the same fits: its held-out score, its lift with the same interval and verdict, and
the columns it reads, but no times, since ParleML plans the feature engineering of every family before training any,
so its fit time does not split by family.

The records may come from two environments (the AutoGluon arms where no ParleML is installed): they must share the
libraries the models train with, the settings and the machine (:func:`reporting.same_libraries`).
"""
from __future__ import annotations

import argparse
import io
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from arms import ROSTERS
from recording import split_label
from reporting import (
    LOW_MEMORY_MB,
    Fits,
    Record,
    SplitId,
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
)
from suite_sets import groups

#: The arms ParleML is compared with, and each arm's column title.
REFERENCES = ("autogluon", "autogluon-prep")
TITLES = {"autogluon": "AutoGluon", "autogluon-prep": "AutoGluon with TabPrep", "parleml": "ParleML"}
PLURALS = {"win": "wins", "tie": "ties", "loss": "losses", "dataset": "datasets", "model": "models"}
#: Each family's title in its table.
FAMILY_TITLES = {"GBM": "LightGBM", "CAT": "CatBoost", "XGB": "XGBoost", "RF": "Random forest", "XT": "Extra trees",
                 "LR": "Linear model", "NN_TORCH": "Neural net"}
#: How each time is shown: whole seconds for a fit, hundredths for a prediction.
TIME_FORMATS = {"fit_s": "{:,.0f}", "predict_s": "{:,.2f}"}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("results", nargs="+", help="results files written by run.py")
    parser.add_argument("--markdown", help="also write the report to this file")
    parser.add_argument("--groups", metavar="SUITE",
                        help="open each roster's report with ParleML's lifts by group of tables: the suites of this "
                             "set of suites (suites/all36.json)")
    args = parser.parse_args(argv)
    text = render(read(Path(p) for p in args.results), groups(Path(args.groups)) if args.groups else ())
    cast(io.TextIOWrapper, sys.stdout).reconfigure(encoding="utf-8")   # the table's dashes, on any console
    print(text)
    if args.markdown:
        Path(args.markdown).write_text(text + "\n", encoding="utf-8")
    return 0


def render(records: Sequence[Record], found: Sequence[Mapping[str, Any]] = ()) -> str:
    """One table per roster; with the groups of a set of suites (``found``, :func:`suite_sets.groups`), each roster's
    lifts by group of tables first (:func:`grouped_table`)."""
    others = sorted({r["arm"] for r in records} - {*REFERENCES, "parleml"})
    if others:
        raise SystemExit(f"report.py reads run.py's results; these hold the arm(s) {', '.join(others)} "
                         "(the comparison of parleml-fe with TabPrep is read by fe_report.py)")
    same_libraries(records)
    by_roster: dict[str, list[Record]] = defaultdict(list)
    for r in records:
        by_roster[r["roster"]].append(r)
    return "\n\n".join(roster_report(roster, rs, found) for roster, rs in sorted(by_roster.items()))


def grouped_table(fits_by_dataset: Mapping[str, Fits], references: Sequence[str],
                  found: Sequence[Mapping[str, Any]]) -> str:
    """ParleML against each of ``references`` by group of tables: a row per group of ``found`` with how many of its
    tables have a fit and the summary of each comparison on those tables alone (:func:`_summary`), then a row over
    all tables, each counted once whatever groups have it."""
    def row(title: str, names: Sequence[str], planned: int) -> list[str]:
        fits = {name: fits_by_dataset[name] for name in names if name in fits_by_dataset}
        if not fits:
            return [title, f"0 of {planned}", *("–" for _ in references)]
        _, lifts, _ = _comparison(fits, references, [], lambda _fits, _shared: [])
        return [title, f"{len(fits)} of {planned}", *(_summary(lifts[a]) for a in references)]

    again = {name: base for group in found for name, base in group.get("again", {}).items()}
    every = [name for name in dict.fromkeys([*(name for group in found for name in group["datasets"]),
                                             *fits_by_dataset]) if name not in again]
    names = restricted(r for fits in fits_by_dataset.values() for r in fits.values())
    free = [name for name in every if name not in names]
    rows = [*(row(group["title"], group["datasets"], len(group["datasets"])) for group in found),
            row("All tables, each once", every, len(every)),
            *([row("All tables for any use, each once", free, len(free))] if names else [])]
    head = ["Tables", "Run", *(f"{TITLES['parleml']} vs {TITLES[a]}" for a in references)]
    twice = "".join(f" {name} reads the rows of {base} with other roles declared, and counts in its group's row only."
                    for name, base in again.items())
    if names:
        twice += (f" For any use: without the tables whose licence allows non-commercial use only "
                  f"({', '.join(names)}).")
    return (f"{markdown(head, rows)}\n\nA table that two groups hold is fitted once and counts in each of them, and "
            f"once in a row over all tables.{twice}")


def roster_report(roster: str, records: Sequence[Record], found: Sequence[Mapping[str, Any]] = ()) -> str:
    """The roster's table, one row per dataset, then the summary of each comparison, the fit and prediction times,
    the columns the models read, the fits to read with care, each family's table on a roster of several, and what the
    runs were; with the groups of a set of suites (``found``), the lifts by group of tables first."""
    made = runs(records, (*REFERENCES, "parleml"), TITLES)
    fits_by_dataset = by_dataset(records)
    references = [a for a in REFERENCES if any(r["arm"] == a for r in records)]
    arms = [*references, "parleml"]
    head = [*(f"{TITLES[a]} fit (s)" for a in arms), *(f"{TITLES[a]} predict (s)" for a in arms),
            *(f"{TITLES[a]} columns" for a in arms), "ParleML shipped"]

    def cells(fits: Fits, shared: Sequence[SplitId]) -> list[str]:
        return [*(_mean_time(fits, arm, shared, "fit_s") for arm in arms),
                *(_mean_time(fits, arm, shared, "predict_s") for arm in arms),
                *(_columns_cell(fits, arm, shared) for arm in arms), _shipped(fits)]

    table, lifts, left_out = _comparison(fits_by_dataset, references, head, cells)
    notes = [" ".join(filter(None, [f"**{TITLES['parleml']} vs {TITLES[a]}:**", _summary(lifts[a]),
                                     _time_ratio(fits_by_dataset, a), _column_ratio(fits_by_dataset, a)]))
             for a in references]
    names = restricted(records)
    if names:
        keep = [dataset not in names for dataset in fits_by_dataset]
        notes += [f"**{TITLES['parleml']} vs {TITLES[a]}, without the tables whose licence allows non-commercial use "
                  f"only ({', '.join(names)}):** "
                  f"{_summary([lift for lift, kept in zip(lifts[a], keep, strict=True) if kept])}" for a in references]
    notes.append(f"Median fit time: {_median_times(records, arms, 'fit_s')}. Median prediction time on the held-out "
                 f"rows: {_median_times(records, arms, 'predict_s')}. Median columns a model reads: "
                 f"{_median_columns(records, arms)}.")
    notes += left_out
    retried = [_fit(r) for r in records if r["failed_attempts"]]
    if retried:
        notes.append(f"Fitted again after a failure: {', '.join(retried)}.")
    weakened = [f"{_fit(r)} ({', '.join(_failed_model(m) for m in r['model_failures'])})"
                for r in records if r.get("model_failures")]
    if weakened:
        notes.append(f"A model failed to train, the arm shipped without it: {', '.join(weakened)}.")
    blends = [f"{_fit(r)} ({' + '.join(r['shipped_specs'])})" for r in records
              if r["arm"] == "parleml" and families_shipped_twice(r.get("shipped_specs", ()))]
    if blends:
        notes.append("ParleML shipped more than one model of a family, a blend against the other arms' single model "
                     f"of it, so not a comparison model against model: {', '.join(blends)}.")
    short = [f"{_fit(r)} ({r['min_avail_mb']:,} MB)" for r in records
             if "min_avail_mb" in r and r["min_avail_mb"] < LOW_MEMORY_MB]
    if short:
        notes.append(f"Ran under {LOW_MEMORY_MB:,} MB of free memory, where AutoGluon trains less: {', '.join(short)}.")
    grouped = [grouped_table(fits_by_dataset, references, found)] if found else []
    return "\n\n".join([f"## {roster}", *grouped, table, *notes, *family_reports(roster, records, references),
                        made])


def family_reports(roster: str, records: Sequence[Record], references: Sequence[str]) -> list[str]:
    """On a roster of several families, each family's table (one row per dataset: each arm's score of its model of
    the family, ParleML's lift over each other arm, the columns each arm's model reads) and its summary, then why the
    tables show no times; nothing on a roster of one family, whose table is the roster's."""
    families = list(ROSTERS[roster].autogluon)
    if len(families) < 2:
        return []
    arms = [*references, "parleml"]
    out = []
    for family in families:
        fits_by_dataset = by_dataset(family_fit(r, family) for r in records)
        table, lifts, left_out = _comparison(
            fits_by_dataset, references, [f"{TITLES[a]} columns" for a in arms],
            lambda fits, shared: [_columns_cell(fits, arm, shared) for arm in arms])
        notes = [" ".join(filter(None, [f"**{TITLES['parleml']} vs {TITLES[a]}, {FAMILY_TITLES[family]}:**",
                                         _summary(lifts[a]), _column_ratio(fits_by_dataset, a)]))
                 for a in references]
        out += [f"### {roster}: {FAMILY_TITLES[family]}", table, *notes, *left_out]
    out.append("Each family's table scores the arms' models of that family in the same fits as the roster's table: "
               "each arm's one model of the family, as it predicts inside the fit, against the same held-out rows. "
               "They show no times: ParleML plans the feature engineering of every family before training any, so "
               "its fit time does not split by family.")
    return out


def family_fit(r: Record, family: str) -> Record:
    """A fit as its model of ``family`` (the one its ``family_models`` names): that model's held-out score,
    predictions and columns in place of the arm's. A fit with no model of the family (the model failed to train) is
    a failure of its arm, as a failed fit is."""
    if "error" in r:
        return r
    name = r["family_models"].get(family)
    if name is None:
        return {**r, "error": "no model of the family"}
    return {**r, "score": r["models"][name], "test_pred": r["model_test_pred"][name],
            "columns": {name: r["columns"][name]}}


def _comparison(fits_by_dataset: Mapping[str, Fits], references: Sequence[str], columns: Sequence[str],
                cells: Callable[[Fits, Sequence[SplitId]], list[str]]) -> tuple[str, dict[str, list[Any]], list[str]]:
    """A table of one row per dataset (its scores, ParleML's lift over each of ``references``, then ``cells`` of the
    dataset's fits and the splits every arm ran, titled ``columns``), the lifts by reference, and the notes of the
    splits left out."""
    arms = [*references, "parleml"]
    planned = max(len({split for split, _ in fits}) for fits in fits_by_dataset.values())
    rows: list[list[str]] = []
    lifts: dict[str, list[Any]] = {a: [] for a in references}
    both_failed, each_failed = [], []
    for dataset, fits in fits_by_dataset.items():
        first = next(iter(fits.values()))
        # The scores are the means over the splits every arm with a record on the dataset ran.
        shared = shared_splits(fits, [a for a in arms if any(arm == a for _, arm in fits)])
        row = [dataset, first["task"], f"{first['rows_train'] + first['rows_test']:,}", first["metric"]]
        row += [mean_score(fits, arm, shared) for arm in arms]
        for arm in references:
            lift = compare(fits, arm, first["metric"])
            if lift is not None:
                both_failed += [f"{dataset} {split_label(s)} ({TITLES[arm]})" for s in lift["both_failed"]]
                if lift.get("failed") == "each":
                    each_failed.append(f"{dataset} ({TITLES[arm]})")
                if lift.get("failed") in ("both", "each"):
                    lift = None
            lifts[arm].append(lift)
            row.append(_lift_cell(lift, planned))
        rows.append(row + cells(fits, shared))
    head = ["Dataset", "Task", "Rows", "Metric", *(TITLES[a] for a in arms),
            *(f"Lift vs {TITLES[a]}" for a in references), *columns]
    left_out = []
    if both_failed:
        left_out.append(f"Both arms failed, left out: {', '.join(both_failed)}.")
    if each_failed:
        left_out.append(f"Each arm failed on a fold the other ran, left out: {', '.join(each_failed)}.")
    return markdown(head, rows), lifts, left_out


def families_shipped_twice(shipped_specs: Sequence[str]) -> list[str]:
    """The families of which a ParleML fit shipped more than one model (``["GBM"]`` for ``GBM:gbdt + GBM:candidates``):
    a blend of one family's variants against the other arms' single model of it, which ParleML's one model per
    family prevents."""
    families = [spec.split(":")[0] for spec in shipped_specs]
    return sorted({f for f in families if families.count(f) > 1})


def _mean_time(fits: Fits, arm: str, splits: Sequence[tuple[int, int]], field: str) -> str:
    """The arm's mean time ``field`` (``fit_s`` or ``predict_s``) over ``splits``, of the fits that did not fail."""
    times = [fits[(s, arm)][field] for s in splits if (s, arm) in fits and "error" not in fits[(s, arm)]]
    return TIME_FORMATS[field].format(np.mean(times)) if times else "–"


def _family_columns(records: Iterable[Record]) -> dict[str, list[Mapping[str, Any]]]:
    """The columns each family's model reads in ``records`` (the fits that did not fail): family -> the counts of its
    models (each the mean, min and max over the model's bag fold models, :func:`arms.model_columns`)."""
    out: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in records:
        if "error" not in r:
            for name, model in r.get("columns", {}).items():
                out[model["family"] or name].append(model)
    return dict(out)


def _columns_cell(fits: Fits, arm: str, splits: Sequence[tuple[int, int]]) -> str:
    """The columns the arm's model reads, the mean over ``splits`` of its bag fold models' mean, with the fold models'
    least and most when they differ (``200 (199–201)``); each family named on a roster of several."""
    by_family = _family_columns(fits[(s, arm)] for s in splits if (s, arm) in fits)
    cells = []
    for family, counts in by_family.items():
        low, high = min(c["min"] for c in counts), max(c["max"] for c in counts)
        text = f"{np.mean([c['mean'] for c in counts]):,.0f}" + (f" ({low:,}–{high:,})" if low != high else "")
        cells.append(text if len(by_family) == 1 else f"{family} {text}")
    return ", ".join(cells) or "–"


def _column_ratio(fits_by_dataset: Mapping[str, Fits], reference: str) -> str:
    """The median, over the family models both arms trained on the splits both fitted, of how many times more columns
    ``reference``'s model reads than ParleML's (or fewer)."""
    ratios = []
    for fits in fits_by_dataset.values():
        for s in shared_splits(fits, ["parleml", reference]):
            ours, theirs = (_family_columns([fits[(s, arm)]]) for arm in ("parleml", reference))
            ratios += [float(np.mean([c["mean"] for c in theirs[f]]) / np.mean([c["mean"] for c in ours[f]]))
                       for f in ours if f in theirs]
    if not ratios:
        return ""
    fewer = float(np.median(ratios))
    how = f"{fewer:.1f}x fewer" if fewer >= 1 else f"{float(np.median([1 / r for r in ratios])):.1f}x more"
    return (f"ParleML's models read a median {how} columns than {TITLES[reference]}'s ({_count(len(ratios), 'model')} "
            "on the splits both fitted).")


def _median_columns(records: Sequence[Record], arms: Sequence[str]) -> str:
    """Each arm's median, over its models in the fits that did not fail, of the columns a model reads."""
    out = []
    for arm in arms:
        counts = [c["mean"] for models in _family_columns(r for r in records if r["arm"] == arm).values()
                  for c in models]
        out.append(f"{TITLES[arm]} {np.median(counts):,.0f}" if counts else f"{TITLES[arm]} –")
    return ", ".join(out)


def _lift_cell(lift: Mapping[str, Any] | None, planned: int) -> str:
    if lift is None:
        return "–"
    if "failed" in lift:
        return f"{TITLES[lift['failed']]} failed"
    lo, hi = lift["ci"]
    covered = f" ({lift['folds']}/{planned} splits)" if lift["folds"] < planned else ""
    return f"{lift['lift']:+.2f}% [{lo:+.2f}, {hi:+.2f}]{covered}"


def _shipped(fits: Fits) -> str:
    """The model ParleML served on each fold, as its roster spec (a weighted ensemble as its members' specs)."""
    shipped = [" + ".join(r["shipped_specs"]) for (_, arm), r in sorted(fits.items())
               if arm == "parleml" and "shipped_specs" in r]
    return ", ".join(dict.fromkeys(shipped)) or "–"


def _time_ratio(fits_by_dataset: Mapping[str, Fits], reference: str) -> str:
    """The median, over the folds both arms fitted, of ParleML's fit time over ``reference``'s, and of its prediction
    time over ``reference``'s."""
    both = [(fits[(s, "parleml")], fits[(s, reference)])
            for fits in fits_by_dataset.values() for s in shared_splits(fits, ["parleml", reference])
            if not any("error" in fits[(s, arm)] for arm in ("parleml", reference))]
    fit = [ours["fit_s"] / theirs["fit_s"] for ours, theirs in both if theirs["fit_s"]]
    if not fit:
        return ""
    predict = [ours["predict_s"] / theirs["predict_s"] for ours, theirs in both if theirs["predict_s"]]
    its_prediction = f", its prediction a median {np.median(predict):.1f}x" if predict else ""
    return (f"ParleML's fit took a median {np.median(fit):.1f}x {TITLES[reference]}'s time{its_prediction} "
            f"({len(fit)} splits both fitted).")


def _median_times(records: Sequence[Record], arms: Sequence[str], field: str) -> str:
    """Each arm's median time ``field`` (``fit_s`` or ``predict_s``) over the fits that did not fail."""
    out = []
    for arm in arms:
        times = [r[field] for r in records if r["arm"] == arm and "error" not in r]
        out.append(f"{TITLES[arm]} {TIME_FORMATS[field].format(np.median(times))} s" if times else f"{TITLES[arm]} –")
    return ", ".join(out)


def _fit(r: Record) -> str:
    return f"{r['dataset']} {split_label((r['repeat'], r['fold']))} {TITLES[r['arm']]}"


def _failed_model(failure: Mapping[str, Any]) -> str:
    return f"{failure.get('spec') or failure['model'].removesuffix('_BAG_L1')}: {failure['error']}"


def _summary(lifts: Sequence[Mapping[str, Any] | None]) -> str:
    measured, count, values = tally(lifts)
    if not measured:
        return "no datasets measured yet."
    lift, interval = overall_lift(values), overall_interval(values)
    bracket = f" [{interval[0]:+.2f}, {interval[1]:+.2f}]" if interval else ""
    overall = (f"lift over all datasets {lift:+.2f}%{bracket}{lift_span(len(values), measured)}" if lift is not None
               else "no lift measured")
    counted = ", ".join(_count(count[v], v) for v in ("win", "tie", "loss"))
    no_ratio = unrated(lifts)
    if no_ratio:
        counted += f" (of the ties, {no_ratio} without an error ratio: an arm's error is zero there)"
    return f"{_count(measured, 'dataset')}: {counted}; {overall}."


def _count(n: int, word: str) -> str:
    return f"{n} {word if n == 1 else PLURALS[word]}"


if __name__ == "__main__":
    sys.exit(main())
