# SPDX-License-Identifier: MIT
"""Read a run of ``rules_tables.py``: each of parleml-mli's three lists beside the other ways to get rules.

    python rules_report.py results/rules16

The report is text (printed, and written to ``report.txt`` in the folder of results). Everything it is made of is
written beside it as four files: ``measures.csv`` (every number of every table, fold and method),
``outcomes.csv`` (what each method answered and in how many seconds), ``models.csv`` (each model, the reference)
and ``flags.csv`` (the test rows the first ten rules flag in each resampled run). A folder that holds those four
files and no unit files gives the same report, so the results of a run can be published without the run:
``--publish <folder>`` writes them there, the two large ones compressed, with the report, the versions each pass
had installed and the file for the site (``python rules_report.py published/rules16`` then builds the report again
from that folder alone).

Every number is measured on the test rows, which no method saw. It opens
with the question that comes before any measure: which library gives a list at all, for each kind of model and
each form of the table (numbers only, category columns, missing values), and why not when it gives none. Then a
part per list, because each list has a purpose of its own:

1. the all-class list as a model you can read: prediction on the test rows against what there is to read, how
   much of the model's quality it keeps, and the measures of the RuleCOSI+ article (REDU, UNIQ, average ranks);
2. the sequential list: how few rules find a quarter, a half and three quarters of the class, and its precision
   against the model's own at the share of the class the list finds (one broad rule finds far more than half, so
   lists read "until half is found" stand at different shares and their precisions are not compared directly);
3. the independent rules: the ten best rules of each method, each by itself, how different they are, the precision
   against the model's own when a quarter, a half and three quarters of the class is found, and how well the rules
   together rank the test rows;

then parleml-mli's lists at three settings of their bars, what the held-out rows did to parleml-mli's lists, the
checks of that verdict (labels with no signal; the verdict of the choosing rows against the same rule's numbers on the
test rows), the stability of each method over five resamples, and what each method costs.

**How a comparison is read.** One number per table: the mean of its folds. Against each other method, per table,
parleml-mli is ahead, level or behind; level is a difference inside the margin of :data:`MEASURES`. A method that
comes in several sizes (a tree's depth, RuleFit's number of rules) is taken at its best size for that table and
measure, chosen on the test rows, in its favour. A line gives the tables ahead, level and behind, the median
difference, the worst table, and the Wilcoxon signed-rank test over the tables (from six tables up). "Ahead" may be
said of a measure when more tables are ahead than behind, the median difference is beyond the margin and the test is
below 0.05; the last column says so.

**Counts are no verdict.** How many rules a list holds follows from the bars its method sets, so a count
(:data:`COUNTS`) is shown at each method's default settings and never called ahead or behind. A length is compared
only at a fixed amount found: the rules needed to find a share of the class, and the conditions of a list that
decides every row.

**Two kinds of list about a class.** Some methods give a short list that is read from the top, each rule for the
rows the rules above it left (:data:`FROM_THE_TOP`: parleml-mli's sequential list, RuleCOSI+, RIPPER). Others give
rules that are each read by itself (:data:`BY_THEMSELVES`: parleml-mli's independent list, skope-rules, pysubgroup,
SIRUS, and the rules of RuleFit, ruleopt and TE2Rules, which their methods weigh or join and never put in an order),
or the leaves of a tree, which part the rows and are read most precise first. The ranking, and the tables at fixed
shares of the class found, are of one kind of method at a time.

**The independent rules as a ranking.** What does not hang on where a method puts its bars is how the list orders the
rows: a row's place is the place of the first rule that flags it, rows of one rule are tied, rows no rule flags come
last (:func:`rule_baselines.ranking`, the same for every method of the kind). The area under the precision-recall
curve (average precision) is given as it is, less the class share (what a random ranking scores), and as a share of
the fitted model's own average precision on the same test rows; per table, over all tables, and by how rare the class
is (:data:`GROUPS`, by the class share of a table's test rows). A random ranking keeps the class share over the
model's average precision, so the share kept starts well above 0 on a table with a frequent class. A method that comes
in sizes is taken at the size with the best average precision on that table. A mean is over the tables the method gave
an answer on (``tables``), so two means are of the same tables only when those counts are equal; the comparisons are
always paired. The numbers are absent for a run recorded without them. A list that is read from the top gets no such
number here (:data:`NOT_A_RANKING`); ``measures.csv`` keeps the recorded one.

**The two bars are settings.** parleml-mli's lists about the class at its defaults, at ``strict`` and at
``permissive`` (:data:`rule_baselines.SETTINGS`), on the models all three were run on. It shows what a user trades
by moving one setting. Every comparison with another method reads the defaults alone.

**The file for the site** holds a row per number. The ranking tables (part ``independent``) and the tables at fixed
shares (a part per kind of list) put the group of tables in its column ``verdict``; the table of settings puts the
setting in ``measure`` and the group in ``verdict``.

**F1 against length, each size by itself.** At its best size per measure a method that comes in sizes shows the F1
of its longest list beside the length of its shortest. So the all-class list is also compared with each size of
such a method by itself, on F1 and on the conditions to read together: the line that says whether a list is level
on F1 with fewer conditions.

**Average ranks.** As the RuleCOSI+ article reads its tables: per table the methods are ranked on F1 (1 is best,
ties share a rank), the ranks are averaged over the tables, the Friedman test says whether the methods differ at
all, and each method is then compared with parleml-mli by the Wilcoxon signed-rank test with Holm's correction for
the number of comparisons. Only the tables on which every ranked method gave a list are ranked; a method that gave
a list on fewer than half of the tables is left out and named.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

import rule_baselines as baselines

__all__ = ["COUNTS", "GROUPS", "KEPT_MARGIN", "MEASURES", "at_settings", "at_shares", "by_class_share", "compare",
           "gave", "kept_quality", "main", "ranked", "read", "stability"]

KEYS = ["table", "fold", "check", "family", "form", "size"]
#: A list has kept the model's quality on a table when its F1 is at most this far under the model's own.
KEPT_MARGIN = 0.02
#: The measures a comparison reads: ``name: (which way is better, the margin inside which two methods are level,
#: what it is)``. ``kept_points`` is better the nearer it is to zero.
MEASURES: dict[str, tuple[str, float, str]] = {
    "f1": ("higher", 0.01, "F1 of the class"),
    "f1_less_model": ("higher", 0.01, "F1 less the model's own F1"),
    "balanced_accuracy": ("higher", 0.01, "balanced accuracy"),
    "conditions": ("lower", 1.0, "conditions in the whole list, which decides every row"),
    "agreement": ("higher", 0.01, "agreement with the model"),
    "redu": ("higher", 0.01, "REDU: share of the model's leaves the list does without"),
    "uniq": ("higher", 0.02, "UNIQ: share of the list's conditions that are not repeats"),
    "apply_us_per_row": ("lower", 1.0, "microseconds to decide one row"),
    "class_rules": ("higher", 1.0, "rules that name the class, at the default settings"),
    "names_class": ("higher", 0.05, "lists with a rule that names the class"),
    "auc": ("higher", 0.005, "as a scoring model: AUC of its score"),
    "average_precision": ("higher", 0.01, "as a ranking: average precision, the area under the precision-recall "
                                          "curve"),
    "average_precision_of_model": ("higher", 0.02, "as a ranking: share of the model's own average precision kept"),
    "list_auc": ("higher", 0.005, "as a ranking: AUC"),
    "f1_at_share": ("higher", 0.01, "as a scoring model: F1 when it flags as many rows as the class holds"),
    "log_loss": ("lower", 0.005, "as a scoring model: log loss of its score"),
    "needed25_rules": ("lower", 1.0, "rules to find a quarter of the class"),
    "needed50_rules": ("lower", 1.0, "rules to find half of the class"),
    "needed75_rules": ("lower", 1.0, "rules to find three quarters of the class"),
    "needed25_less_model": ("higher", 0.01, "precision when a quarter of the class is found, less the model's at "
                                            "the share found there (tables where both lists find a quarter)"),
    "needed50_less_model": ("higher", 0.01, "precision when half of the class is found, less the model's at the "
                                            "share found there (tables where both lists find half)"),
    "needed75_less_model": ("higher", 0.01, "precision when three quarters of the class is found, less the model's "
                                            "at the share found there (tables where both lists find three quarters)"),
    "precision_less_model": ("higher", 0.01, "precision of the whole list, less the model's at the share of the "
                                             "class it finds"),
    "shared_rows": ("lower", 0.02, "rows two rules share"),
    "told10": ("higher", 0.02, "told about the class in 10 conditions"),
    "told30": ("higher", 0.02, "told about the class in 30 conditions"),
    "told100": ("higher", 0.02, "told about the class in 100 conditions"),
    "kept_points": ("zero", 1.0, "points of precision lost on new rows"),
    "ten_lift_median": ("higher", 0.1, "lift of the ten best rules (median)"),
    "ten_lift_weakest": ("higher", 0.1, "lift of the weakest of the ten"),
    "ten_promise_kept": ("higher", 1.0, "of the ten, rules that kept their promise, at the default settings"),
    "ten_promise_share": ("higher", 0.05, "share of the ten (or fewer) that kept their promise"),
    "ten_shared_rows": ("lower", 0.02, "rows two of the ten share"),
    "ten_columns": ("higher", 1.0, "columns the ten use, at the default settings"),
    "ten_together": ("higher", 0.02, "share of the class the ten flag together"),
    "separate": ("higher", 1.0, "good rules that share few rows, at the default settings"),
}
#: The measures that count rules or columns of a list: what they say follows from how many rules a method's settings
#: let through, so :func:`compare` gives the numbers and no verdict.
COUNTS = ("class_rules", "ten_promise_kept", "ten_columns", "separate")
NO_VERDICT = "a count"
PARTS = {
    "all-class": ("parleml-mli all-class", ("f1", "balanced_accuracy", "conditions", "agreement", "redu", "uniq",
                                            "apply_us_per_row", "class_rules", "names_class", "auc",
                                            "average_precision", "f1_at_share", "log_loss")),
    "sequential": ("parleml-mli sequential", ("needed25_rules", "needed50_rules", "needed75_rules",
                                              "needed25_less_model", "needed50_less_model", "needed75_less_model",
                                              "precision_less_model", "shared_rows", "told10", "told30", "told100",
                                              "kept_points")),
    "independent": ("parleml-mli independent", ("ten_lift_median", "ten_lift_weakest", "ten_promise_kept",
                                                "ten_promise_share", "ten_shared_rows", "ten_columns",
                                                "ten_together", "separate", "needed25_less_model",
                                                "needed50_less_model", "needed75_less_model", "average_precision",
                                                "average_precision_of_model", "list_auc")),
}
#: What the table of means of a part shows beside the measures it compares.
SHOWN = {
    "all-class": ("rules", "f1_less_model"),
    "sequential": ("rules", "found", "precision", "needed50_found", "needed50_precision", "conditions_per_rule"),
    "independent": ("rules", "found", "precision", "conditions_per_rule"),
}
#: A list's precision set against the model's at the share of the class the list finds: ``measure: (the
#: precision, the share found where it is measured)``.
LESS_MODEL = {"precision_less_model": ("precision", "found"),
              **{f"needed{share}_less_model": (f"needed{share}_precision", f"needed{share}_found")
                 for share in (25, 50, 75)}}
#: The groups of tables by the class share of their test rows: ``name: (from, to but not including)``.
GROUPS = {"under 10%": (0.0, 0.10), "10% to 25%": (0.10, 0.25), "25% and over": (0.25, 1.01), "all": (0.0, 1.01)}
#: The two kinds of list about a class (the module's text), by the method's name without its size.
FROM_THE_TOP = ("parleml-mli sequential", "RuleCOSI+", "RIPPER")
BY_THEMSELVES = ("parleml-mli independent", "skope-rules", "pysubgroup", "SIRUS", "rulefit", "ruleopt RUX", "TE2Rules",
                 "tree on the labels", "surrogate tree")
KINDS = {"sequential": FROM_THE_TOP, "independent": BY_THEMSELVES}
#: The measures of a part that are compared with the methods of the part's own kind only.
OWN_KIND = {"sequential": ("needed25_less_model", "needed75_less_model"),
            "independent": ("needed25_less_model", "needed50_less_model", "needed75_less_model", "average_precision",
                            "average_precision_of_model", "list_auc")}
NOT_A_RANKING = ("A list read from the top has no average precision here: its few rules are read as a few decisions, "
                 "not as a ranking of the rows.")
#: The measures of a list as a ranking.
RANKING = ("average_precision", "average_precision_gain", "average_precision_of_model", "list_auc")
VERDICTS = ("holds_up", "does_not_hold_up", "too_few_rows")
# What a row of the file for the site is about (--site); every other column of a table becomes a row of its own.
SITE_KEYS = ("part", "family", "size", "form", "method", "against", "verdict", "measure")


def _group(method: str) -> str:
    """A method without its size: ``tree on the labels depth 4`` is ``tree on the labels``."""
    return re.sub(r" (depth \d+|\d+ rules)$", "", method)


#: The files a run's numbers are kept in, and the two that are compressed in a folder for publication.
FILES = ("measures", "outcomes", "models", "flags")
PACKED = ("measures", "flags")
#: What a packed row of flags is of.
FLAG_KEYS = [*KEYS, "method"]
#: The columns of the files that are text whatever they look like (a table named ``NA``, a packed row of digits).
TEXT = ("table", "check", "family", "form", "size", "method", "kind", "measure", "outcome", "budget_stop", "packed",
        "precision_at_found")


def read(out: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[tuple, str]]:
    """A run as frames (see :func:`_read_units`): from its unit files, or, in a folder that holds none (the
    published results of a run), from the four files :func:`write` made of them."""
    if (out / "units").is_dir():
        return _read_units(out)
    frames = {name: _read_file(out, name) for name in FILES}
    flags = {tuple(key): packed for *key, packed in frames["flags"].itertuples(index=False)}
    return frames["measures"], frames["outcomes"], frames["models"], flags


def _read_file(folder: Path, name: str) -> pd.DataFrame:
    path = next((p for p in (folder / f"{name}.csv", folder / f"{name}.csv.gz") if p.exists()), None)
    if path is None:
        raise SystemExit(f"{folder} holds neither the units of a run nor {name}.csv")
    try:
        return pd.read_csv(path, dtype=dict.fromkeys(TEXT, str), keep_default_na=False, na_values=[""],
                           float_precision="round_trip")
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def write(folder: Path, frames: dict[str, pd.DataFrame], packed: Sequence[str] = ()) -> None:
    """A run's frames as files in ``folder``, the ones named in ``packed`` gzip-compressed without a time stamp, so
    that the same numbers give the same file."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        if name in packed:
            frame.to_csv(folder / f"{name}.csv.gz", index=False, lineterminator="\n",
                         compression={"method": "gzip", "mtime": 0})
        else:
            frame.to_csv(folder / f"{name}.csv", index=False, lineterminator="\n")


def publish(folder: Path, out: Path, frames: dict[str, pd.DataFrame], report: str) -> None:
    """The results of the run in ``out`` as the files to publish, in ``folder``: the four files of numbers, the
    report and the versions each pass had installed. Stops when a text of them names this machine's home folder
    (a library's error message can quote the path of a file)."""
    runs = {path.name: path.read_text(encoding="utf-8") for path in sorted(out.glob("run.*.json"))}
    texts = {"outcomes.csv": " ".join(frames["outcomes"]["outcome"].astype(str)), "report.txt": report, **runs}
    home = Path.home()
    for name, text in texts.items():
        if any(form.lower() in text.lower() for form in (str(home), home.as_posix())):
            raise SystemExit(f"{name} names the folder {home}: not a file to publish as it is")
    write(folder, frames, PACKED)
    (folder / "report.txt").write_text(report, encoding="utf-8", newline="\n")
    for name in runs:
        shutil.copyfile(out / name, folder / name)


def _read_units(out: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[tuple, str]]:
    """A run's unit files as frames: ``measures`` (a row per unit, method, kind of reading and measure),
    ``outcomes`` (a row per unit and method: its seconds and what it answered), ``models`` (the model of each unit
    as the reference) and the packed test rows each method's first ten rules flag, by unit and method."""
    measures, outcomes, models, flags, sources = [], [], [], {}, []
    for path in sorted(out.glob("units/*/*.json")):
        unit = json.loads(path.read_text(encoding="utf-8"))
        keys = {k: unit[k] for k in KEYS}
        source = path.parent.name
        if "model" in unit:
            models.append({**keys, **unit["model"], "train_s": unit.get("train_s"),
                           "rows_test": unit.get("rows_test"), "base_rate": unit.get("base_rate")})
        for method in unit["methods"]:
            outcomes.append({**keys, "method": method["method"], "seconds": method["seconds"],
                             "outcome": method["outcome"], "budget_stop": method.get("budget_stop")})
            sources.append(source)
            for kind in ("list", "model"):
                for measure, value in (method.get(kind) or {}).items():
                    if isinstance(value, (int, float)) and value is not None:
                        measures.append({**keys, "method": method["method"], "kind": kind, "measure": measure,
                                         "value": float(value), "source": source})
            if method.get("model") and "model_texts" in method:
                named = baselines.class_rules(method["model_texts"])
                for measure, value in (("class_rules", named), ("names_class", named > 0)):
                    measures.append({**keys, "method": method["method"], "kind": "model", "measure": measure,
                                     "value": float(value), "source": source})
            if "flagged_ten" in method:
                flags[(*keys.values(), method["method"], source)] = method["flagged_ten"]
    outcomes_frame, measures_frame = pd.DataFrame(outcomes), pd.DataFrame(measures)
    if not outcomes_frame.empty:
        # A library run a second time in an environment of its own counts once: the run that gave a list.
        outcomes_frame["source"] = sources
        best = outcomes_frame.assign(gave=outcomes_frame["outcome"] == "ok") \
            .sort_values("gave", ascending=False, kind="stable").drop_duplicates([*KEYS, "method"])
        kept = set(zip(*(best[c] for c in (*KEYS, "method", "source")), strict=True))
        outcomes_frame = best.sort_index().drop(columns=["gave", "source"])
        if not measures_frame.empty:
            rows = zip(*(measures_frame[c] for c in (*KEYS, "method", "source")), strict=True)
            measures_frame = measures_frame[[row in kept for row in rows]].drop(columns="source")
        flags = {key[:-1]: packed for key, packed in flags.items() if key in kept}
    return measures_frame, outcomes_frame, pd.DataFrame(models), flags


def _spread(frame: pd.DataFrame, families: Sequence[str]) -> pd.DataFrame:
    """The lists that need no model (family "-") repeated under every family, so each model's lists are compared
    with them."""
    plain = frame[frame["family"] == "-"]
    return pd.concat([frame[frame["family"] != "-"],
                      *(plain.assign(family=family) for family in families)], ignore_index=True)


def _less_model(frame: pd.DataFrame, models: pd.DataFrame, size: str) -> pd.DataFrame:
    """``frame`` with one measure more, ``f1_less_model``: the F1 of every method read as a model, less the F1 of
    the model of ``size`` of the same table, fold and family (in the one-hot form, the form the lists are compared
    on)."""
    if frame.empty or models.empty:
        return frame
    reference = models[(models["size"] == size) & (models["form"] == "one-hot") & (models["check"] == "main")]
    own = frame[(frame["kind"] == "model") & (frame["measure"] == "f1")]
    both = own.merge(reference[["table", "fold", "family", "f1"]], on=["table", "fold", "family"])
    less = both.assign(measure="f1_less_model", value=both["value"] - both["f1"]).drop(columns="f1")
    return pd.concat([frame, less], ignore_index=True)


def _precision_less_model(frame: pd.DataFrame, models: pd.DataFrame, size: str) -> pd.DataFrame:
    """``frame`` with the measures of :data:`LESS_MODEL` for every list about the class: its precision less the
    precision of the model's highest scores when they hold the same share of the class. The model is the one of
    ``size`` of the same table, fold and family, in the one-hot form. Precision falls as more of the class is
    found, for the model as for a list, so a list that finds three quarters of the class with one rule and a list
    that finds half with twelve are each set against the model where they stand."""
    if frame.empty or models.empty or "precision_at_found" not in models:
        return frame
    reference = models[(models["size"] == size) & (models["form"] == "one-hot") & (models["check"] == "main")]
    reference = reference.dropna(subset=["precision_at_found"])
    model = {tuple(key): np.array(text.split(), dtype=float) for *key, text in reference[
        ["table", "fold", "family", "precision_at_found"]].itertuples(index=False)}
    lists, more = frame[frame["kind"] == "list"], []
    for measure, (precision, found) in LESS_MODEL.items():
        both = lists[lists["measure"] == precision].merge(
            lists.loc[lists["measure"] == found, [*KEYS, "method", "value"]], on=[*KEYS, "method"],
            suffixes=("", "_found"))
        there = [baselines.model_at(model.get(tuple(key), ()), share) for *key, share in both[
            ["table", "fold", "family", "value_found"]].itertuples(index=False)]
        less = both.assign(measure=measure, value=both["value"] - np.array(there, dtype=float))
        more.append(less.drop(columns="value_found").dropna(subset=["value"]))
    return pd.concat([frame, *more], ignore_index=True)


def _of_model(frame: pd.DataFrame, models: pd.DataFrame, size: str) -> pd.DataFrame:
    """``frame`` with two measures more for every list about the class: ``average_precision_of_model``, its average
    precision as a share of the model's own on the same rows (the model of ``size`` of the same table, fold and
    family, in the one-hot form), and ``ten_promise_share``, the rules that kept their promise among the ten best
    that were there to keep one."""
    if frame.empty:
        return frame
    lists, more, on = frame[frame["kind"] == "list"], [], ["table", "fold", "family"]
    if "average_precision" in models:
        reference = models[(models["size"] == size) & (models["form"] == "one-hot") & (models["check"] == "main")]
        reference = reference[reference["average_precision"] > 0]
        both = lists[lists["measure"] == "average_precision"].merge(
            reference[[*on, "average_precision"]], on=on)
        more.append(both.assign(measure="average_precision_of_model", value=both["value"] / both["average_precision"])
                    .drop(columns="average_precision"))
    kept = lists[lists["measure"] == "ten_promise_kept"].merge(
        lists.loc[(lists["measure"] == "ten_rules") & (lists["value"] > 0), [*KEYS, "method", "value"]],
        on=[*KEYS, "method"], suffixes=("", "_ten"))
    more.append(kept.assign(measure="ten_promise_share", value=kept["value"] / kept["value_ten"])
                .drop(columns="value_ten"))
    return pd.concat([frame, *(rows for rows in more if not rows.empty)], ignore_index=True)


def _per_table(frame: pd.DataFrame, measure: str, kind: str) -> pd.DataFrame:
    """``measure`` as one number per table, family and method: the mean of the folds. A list that never finds the
    share a "rules needed" measure asks for counts as needing infinitely many."""
    rows = frame[(frame["measure"] == measure) & (frame["kind"] == kind)]
    if measure.startswith("needed") and measure.endswith("_rules"):
        listed = frame[(frame["measure"] == "rules") & (frame["kind"] == "list") & (frame["value"] > 0)]
        rows = listed[[*KEYS, "method"]].merge(rows, how="left", on=[*KEYS, "method"])
        rows["value"] = rows["value"].fillna(np.inf)
    return rows.groupby(["table", "family", "method"], as_index=False)["value"].mean()


def _best_size(frame: pd.DataFrame, measure: str, kind: str, each_size: bool = False) -> pd.DataFrame:
    """``measure`` per table, family and method without its size (``group``): a method that comes in sizes at its
    best one for that table, or with ``each_size`` every size as a method of its own. ``signed`` is the value
    turned so that larger is better."""
    way = MEASURES[measure][0]
    values = _per_table(frame, measure, kind)
    if way == "zero":
        values["value"] = values["value"].abs()
    values["signed"] = (-1.0 if way in ("lower", "zero") else 1.0) * values["value"]
    values["group"] = values["method"] if each_size else values["method"].map(_group)
    return values.sort_values("signed", ascending=False).drop_duplicates(["table", "family", "group"])


def compare(frame: pd.DataFrame, ours: str, measure: str, kind: str, each_size: bool = False) -> pd.DataFrame:
    """``ours`` against every other method on ``measure`` (the module's text): a row per family and other method,
    which with ``each_size`` is every size of a method that comes in sizes."""
    margin = MEASURES[measure][1]
    best = _best_size(frame, measure, kind, each_size)
    mine = best[best["group"] == ours].set_index(["table", "family"])["signed"]
    lines = []
    for (family, group), other in best[best["group"] != ours].groupby(["family", "group"], sort=False):
        both = other.set_index(["table", "family"])["signed"].to_frame("other").join(mine.rename("ours"), how="inner")
        if both.empty:
            continue
        with np.errstate(invalid="ignore"):
            gain = both["ours"] - both["other"]
        gain = gain.where(~(np.isinf(both["ours"]) & np.isinf(both["other"])), 0.0)     # neither reaches: level
        gain = gain.dropna()
        if gain.empty:
            continue
        ahead, behind = int((gain > margin).sum()), int((gain < -margin).sum())
        finite = gain[np.isfinite(gain)]
        p = np.nan
        if len(finite) >= 6 and (finite != 0).any():
            from scipy.stats import wilcoxon

            p = float(wilcoxon(finite).pvalue)
        median = float(gain.median())
        back = -1.0 if MEASURES[measure][0] in ("lower", "zero") else 1.0          # the means as measured
        means = {f"{side}_mean": back * float(both.loc[gain.index, side][np.isfinite(both[side])].mean())
                 for side in ("ours", "other")}
        said = "ahead" if ahead > behind and median > margin and p < 0.05 else \
            "behind" if behind > ahead and median < -margin and p < 0.05 else "level"
        lines.append({"family": family, "against": group, **means, "tables": len(gain), "ahead": ahead,
                      "level": len(gain) - ahead - behind, "behind": behind, "median_gain": median,
                      "worst_table": gain.idxmin()[0], "worst_gain": float(gain.min()),
                      "p": p, "may_say": NO_VERDICT if measure in COUNTS else said})
    return pd.DataFrame(lines)


def at_each_size(frame: pd.DataFrame, ours: str, kind: str) -> pd.DataFrame:
    """``ours`` against each size of the methods that come in sizes, on F1 and on the conditions to read together
    (the module's text): a row per family and sized method, the columns of each measure under its name."""
    sides = []
    for measure in ("f1", "conditions"):
        found = compare(frame, ours, measure, kind, each_size=True)
        if found.empty:
            return found
        found = found[found["against"].map(_group) != found["against"]].set_index(["family", "against"])
        sides.append(found[["ours_mean", "other_mean", "ahead", "level", "behind", "may_say"]]
                     .rename(columns={"ours_mean": "ours", "other_mean": "other"}).add_prefix(f"{measure}_"))
    return sides[0].join(sides[1], how="inner").reset_index()


def _of_kind(frame: pd.DataFrame, part: str) -> pd.DataFrame:
    """The rows of the methods that give the kind of list ``part`` is about (:data:`KINDS`)."""
    return frame[frame["method"].map(_group).isin(KINDS[part])]


def _by_group(frame: pd.DataFrame, shares: pd.Series) -> list[tuple[str, pd.DataFrame]]:
    """``frame`` cut to the tables of each group of :data:`GROUPS` that has any, by the class shares ``shares``;
    the group of all tables is the whole of it."""
    cut = [(group, frame if group == "all" else frame[frame["table"].isin(_in_group(shares, group))])
           for group in GROUPS]
    return [(group, rows) for group, rows in cut if not rows.empty]


def at_shares(frame: pd.DataFrame, shares: pd.Series) -> pd.DataFrame:
    """The lists of ``frame`` read until they have found a quarter, a half and three quarters of the class, their
    rules in the list's order: a row per group of tables, family and method (each size of a method that comes in
    sizes by itself), with the ``lists`` it gave (a table and a fold each), the share of the class the whole list
    ``found`` and its ``precision``. Per share: how many of the lists ``reach`` it and, for those, the means over the
    tables of the ``rules`` needed, of the ``precision`` there and of that precision less the model's at the share
    found (``less_model``). A list that does not reach a share has no number there and is missing from ``reach``."""
    parts, by = [], ["family", "method"]
    for group, rows in _by_group(frame[frame["kind"] == "list"], shares):
        out = rows[rows["measure"] == "rules"].groupby(by).size().to_frame("lists")

        def mean(measure: str, rows: pd.DataFrame = rows, index: pd.Index = out.index) -> pd.Series:
            there = rows[rows["measure"] == measure].groupby(["table", *by])["value"].mean()
            return there.groupby(by).mean().reindex(index)

        out["found"], out["precision"] = mean("found"), mean("precision")
        for share in (25, 50, 75):
            out[f"reach{share}"] = rows[rows["measure"] == f"needed{share}_precision"].groupby(by).size() \
                .reindex(out.index, fill_value=0)
            for name in ("rules", "precision", "less_model"):
                out[f"{name}{share}"] = mean(f"needed{share}_{name}")
        parts.append(out.reset_index().assign(group=group))
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    return out[["group", *(c for c in out if c != "group")]]


def _class_shares(models: pd.DataFrame) -> pd.Series:
    """The class share of each table's test rows, the mean of its folds."""
    if models.empty or "base_rate" not in models:
        return pd.Series(dtype=float)
    return models[models["check"] == "main"].groupby("table")["base_rate"].mean().dropna()


def _in_group(shares: pd.Series, group: str) -> list[str]:
    low, high = GROUPS[group]
    return sorted(shares.index[(shares >= low) & (shares < high)])


def rankings(frame: pd.DataFrame, models: pd.DataFrame) -> pd.DataFrame:
    """The lists of ``frame``, independent rules all, as rankings: a row per table, family and method, a method that
    comes in sizes at
    the size with the best average precision there: the measures of :data:`RANKING`, beside the table's class share
    and the model's own average precision. Empty for a run recorded without them."""
    best = _best_size(frame, "average_precision", "list")
    if best.empty:
        return pd.DataFrame()
    out = best[["table", "family", "method", "group"]].rename(columns={"group": "name"})
    for measure in RANKING:
        out = out.merge(_per_table(frame, measure, "list").rename(columns={"value": measure}), how="left",
                        on=["table", "family", "method"])
    out = out.drop(columns="method").rename(columns={"name": "method"})
    out.insert(3, "class_share", out["table"].map(_class_shares(models)))
    if "average_precision" in models:
        own = models[(models["check"] == "main") & (models["form"] == "one-hot") & (models["size"] == "default")]
        own = own.groupby(["table", "family"])["average_precision"].mean().rename("model_average_precision")
        out = out.merge(own.reset_index(), how="left", on=["table", "family"])
    return out.sort_values(["family", "class_share", "table", "average_precision"],
                           ascending=[True, True, True, False], ignore_index=True)


def by_class_share(ranks: pd.DataFrame) -> pd.DataFrame:
    """:func:`rankings` as means over the tables of each group of :data:`GROUPS`: a row per group, family and method,
    with the ``tables`` the method gave an answer on."""
    if ranks.empty:
        return pd.DataFrame()
    parts = []
    for group, rows in _by_group(ranks, ranks.groupby("table")["class_share"].first().dropna()):
        means = rows.groupby(["family", "method"]).mean(numeric_only=True)
        means.insert(0, "tables", rows.groupby(["family", "method"]).size())
        parts.append(means.reset_index().sort_values(["family", "average_precision"], ascending=[True, False])
                     .assign(group=group))
    out = pd.concat(parts, ignore_index=True)
    return out[["group", *(c for c in out if c != "group")]]


def at_settings(measures: pd.DataFrame, models: pd.DataFrame) -> pd.DataFrame:
    """parleml-mli's lists about the class at its defaults and at each setting of :data:`rule_baselines.SETTINGS`, on
    the models that were run at all of them (one-hot form): a row per group of tables, method and setting. ``lists``
    is the lists asked for (a table, a fold and a model each), ``with_a_rule`` those that hold a rule and
    ``bar_above_default`` those whose minimal precision is above the one the defaults set. The rest are means over the
    tables, each table the mean of its lists: ``bar`` (the minimal precision in force) and ``rules``; ``found`` (the
    share of the class; 0 for a list without a rule); ``precision`` and ``holds_up`` (the share of the listed rules
    that hold up again on the test rows), over the lists with a rule; and, for the independent list alone, the average
    precision, as it is and as a share of the model's."""
    names = {"main": "defaults", **{name: name for name in baselines.SETTINGS}}
    rows = measures[measures["check"].isin(names) & (measures["kind"] == "list") & (measures["form"] == "one-hot")
                    & (measures["size"] == "default") & measures["method"].str.startswith("parleml-mli")]
    if not set(names) <= set(rows["check"]):
        return pd.DataFrame()
    on = ["table", "fold", "family", "method"]
    wide = rows.pivot_table(index=[*on, "check"], columns="measure", values="value").reset_index()
    wide = wide[wide.groupby(on)["check"].transform("nunique") == len(names)]
    if wide.empty:
        return pd.DataFrame()
    wide = wide.reindex(columns=[*on, "check", "bar_precision", "rules", "found", "precision", "status_holds_up",
                                 "average_precision"])
    if "average_precision" in models:
        own = models[(models["check"] == "main") & (models["form"] == "one-hot") & (models["size"] == "default")]
        wide = wide.merge(own[[*on[:3], "average_precision"]].rename(columns={"average_precision": "model"}),
                          how="left", on=on[:3])
    else:
        wide["model"] = np.nan
    default = wide[wide["check"] == "main"].set_index(on)["bar_precision"].rename("default_bar")
    wide = wide.join(default, on=on)
    has = wide["rules"] > 0
    wide = wide.assign(with_a_rule=has, bar_above_default=wide["bar_precision"] > wide["default_bar"] + 1e-9,
                       found=wide["found"].fillna(0.0), holds_up=(wide["status_holds_up"] / wide["rules"]).where(has),
                       average_precision_of_model=wide["average_precision"] / wide["model"])
    ranking = ["average_precision", "average_precision_of_model"]
    wide.loc[wide["method"].isin(FROM_THE_TOP), ranking] = np.nan
    parts = []
    for group, of in _by_group(wide, _class_shares(models)):
        by = ["method", "check"]
        counts = of.groupby(by).agg(tables=("table", "nunique"), lists=("table", "size"),
                                    with_a_rule=("with_a_rule", "sum"), bar_above_default=("bar_above_default", "sum"))
        means = of.rename(columns={"bar_precision": "bar"}).groupby([*by, "table"])[
            ["bar", "rules", "found", "precision", "holds_up", "average_precision", "average_precision_of_model"]] \
            .mean().groupby(by).mean()
        parts.append(counts.join(means).reset_index().assign(group=group))
    out = pd.concat(parts, ignore_index=True)
    out["setting"] = pd.Categorical(out["check"].map(names), list(names.values()), ordered=True)
    out = out.sort_values(["method", "group", "setting"], key=lambda c: c.map(list(GROUPS).index)
                          if c.name == "group" else c, ignore_index=True).astype({"setting": str})
    return out[["method", "group", "setting", *(c for c in out if c not in ("group", "method", "setting", "check"))]]


def _holm(p: Sequence[float]) -> list[float]:
    """Holm's correction of the p-values of several comparisons, in the order given."""
    order = np.argsort(p)
    adjusted, largest = [0.0] * len(p), 0.0
    for place, i in enumerate(order):
        largest = max(largest, min(1.0, (len(p) - place) * p[i]))
        adjusted[i] = largest
    return adjusted


def ranked(frame: pd.DataFrame, ours: str, measure: str, kind: str) -> pd.DataFrame:
    """The methods ranked on ``measure`` as the RuleCOSI+ article ranks them (the module's text): per family, a row
    per method with its average rank, the tables ranked, the Friedman test of the family and, for every method but
    ``ours``, the Holm-corrected Wilcoxon test against ``ours``. ``left_out`` names the methods that gave a list on
    fewer than half of the tables."""
    from scipy.stats import friedmanchisquare, rankdata, wilcoxon

    lines = []
    for family, rows in _best_size(frame, measure, kind).groupby("family", sort=False):
        wide = rows.pivot(index="table", columns="group", values="signed")
        if ours not in wide.columns:
            continue
        enough = wide.columns[wide.notna().sum() >= len(wide) / 2]
        left_out = ", ".join(sorted(set(wide.columns) - set(enough)))
        whole = wide[enough].dropna()
        if len(whole) < 2 or whole.shape[1] < 2:
            continue
        ranks = pd.DataFrame(rankdata(-whole.to_numpy(), axis=1), index=whole.index, columns=whole.columns).mean()
        friedman = float(friedmanchisquare(*(whole[c] for c in whole.columns)).pvalue) \
            if whole.shape[1] >= 3 and (whole.nunique() > 1).any() else np.nan
        others = [c for c in whole.columns if c != ours]
        raw = [float(wilcoxon(whole[ours], whole[c]).pvalue) if len(whole) >= 6 and (whole[ours] != whole[c]).any()
               else np.nan for c in others]
        tested = [i for i, p in enumerate(raw) if not np.isnan(p)]
        holm = dict(zip((others[i] for i in tested), _holm([raw[i] for i in tested]), strict=True))
        for method in ranks.sort_values().index:
            lines.append({"family": family, "method": method, "average_rank": float(ranks[method]),
                          "tables": len(whole), "friedman_p": friedman,
                          "holm_p_against_ours": holm.get(method, np.nan), "left_out": left_out})
    return pd.DataFrame(lines)


def kept_quality(frame: pd.DataFrame) -> pd.DataFrame:
    """On how many tables each method read as a model keeps the model's quality: its F1, at its best size, is at
    most :data:`KEPT_MARGIN` under the model's own (``kept``), or not under it at all (``at_least``). A row per
    family and method; ``frame`` carries ``f1_less_model`` (:func:`_less_model`)."""
    best = _best_size(frame, "f1_less_model", "model")
    if best.empty:
        return pd.DataFrame()
    return best.groupby(["family", "group"], as_index=False).agg(
        tables=("value", "size"), kept=("value", lambda v: int((v >= -KEPT_MARGIN - 1e-9).sum())),
        at_least=("value", lambda v: int((v >= 0).sum())), median_less=("value", "median"),
        worst_less=("value", "min")).rename(columns={"group": "method"})


def gave(outcomes: pd.DataFrame, measures: pd.DataFrame) -> pd.DataFrame:
    """Which method gives a list for which model: per family, size and form of the table, the first fold's runs of
    each method that reads a model, how many gave a list, the reason most often given when none came, and, for a
    list that decides every row, how often it decides as the model does."""
    runs = outcomes[(outcomes["check"] == "main") & (outcomes["fold"] == 0) & (outcomes["family"] != "-")
                    & ~outcomes["method"].str.startswith("surrogate")]
    if runs.empty:
        return pd.DataFrame()
    by = ["family", "size", "form", "method"]
    told = runs.groupby(by, as_index=False).agg(
        runs=("outcome", "size"), gave=("outcome", lambda s: int((s == "ok").sum())),
        why_not=("outcome", lambda s: (s[s != "ok"].mode().iat[0][:90] if (s != "ok").any() else "")))
    agrees = measures[(measures["check"] == "main") & (measures["fold"] == 0) & (measures["kind"] == "model")
                      & (measures["measure"] == "agreement")].groupby(by, as_index=False)["value"].mean() \
        .rename(columns={"value": "agreement"})
    return told.merge(agrees, how="left", on=by)


def stability(flags: dict[tuple, str]) -> pd.DataFrame:
    """How alike a method's five resampled runs are: per table, family and method, the mean over the pairs of runs
    of the test rows the first ten rules of both flag, as a share of the rows either flags."""
    runs: dict[tuple, list[np.ndarray]] = {}
    for (table, _fold, check, family, _form, _size, method), packed in flags.items():
        if check.startswith("resample"):
            runs.setdefault((table, family, method), []).append(np.unpackbits(np.frombuffer(bytes.fromhex(packed),
                                                                                            dtype=np.uint8)))
    lines = []
    for (table, family, method), rows in runs.items():
        pairs = [baselines.same_rows(a, b) for i, a in enumerate(rows) for b in rows[i + 1:]]
        if pairs:
            lines.append({"table": table, "family": family, "method": method, "runs": len(rows),
                          "same_rows": float(np.mean(pairs))})
    return pd.DataFrame(lines)


def _show(frame: pd.DataFrame, digits: int = 3) -> str:
    if frame.empty:
        return "(nothing recorded)"
    return frame.to_string(index=False, float_format=lambda v: f"{v:.{digits}f}")


def _means(frame: pd.DataFrame, kind: str, measures: Sequence[str]) -> pd.DataFrame:
    """The mean over the tables of each of ``measures``, a row per family and method."""
    rows = frame[(frame["kind"] == kind) & frame["measure"].isin(measures)]
    if rows.empty:
        return pd.DataFrame()
    per_table = rows.groupby(["family", "method", "measure", "table"], as_index=False)["value"].mean()
    wide = per_table.pivot_table(index=["family", "method"], columns="measure", values="value", aggfunc="mean")
    return wide.reindex(columns=[m for m in measures if m in wide.columns]).reset_index()


def facts(section: str, frame: pd.DataFrame, **fixed: str) -> pd.DataFrame:
    """A table of the report as rows of the file the site reads: one row per cell that is not one of
    :data:`SITE_KEYS`, under ``section``. Text is kept free of commas, so the file splits on them."""
    if frame is None or frame.empty:
        return pd.DataFrame()
    frame = frame.assign(**fixed)
    long = frame.melt(id_vars=[key for key in SITE_KEYS if key in frame], var_name="field", value_name="value")
    long = long.dropna(subset=["value"]).assign(section=section)
    for key in SITE_KEYS:
        if key not in long:
            long[key] = ""
    long["value"] = [f"{v:.6g}" if isinstance(v, float) else " ".join(str(v).replace(",", ";").split())
                     for v in long["value"]]
    return long[["section", *SITE_KEYS, "field", "value"]]


def _counted(frame: pd.DataFrame, prefix: str, by: Sequence[str] = ("method",)) -> pd.DataFrame:
    """The measures of ``frame`` whose name starts with ``prefix``, summed over the runs: a row per method."""
    rows = frame[frame["measure"].str.startswith(prefix) & ~frame["measure"].str.endswith("lift_median")]
    if rows.empty:
        return pd.DataFrame()
    return rows.groupby([*by, "measure"])["value"].sum().unstack(fill_value=0.0).astype(int).reset_index()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("out", help="the folder of results of rules_tables.py")
    parser.add_argument("--site", help="also write mli-rules-eval-<suite>.csv, the file parleml.com builds its "
                                       "rules numbers from, into this folder")
    parser.add_argument("--publish", help="also write the results as the files to publish into this folder: "
                                          "every number, the report, the versions installed and the file for "
                                          "the site; the report can be built again from them alone")
    args = parser.parse_args(argv)
    out = Path(args.out)
    measures, outcomes, models, flags = read(out)
    if measures.empty:
        raise SystemExit(f"{out} holds no finished unit")
    frames = {"measures": measures, "outcomes": outcomes, "models": models,
              "flags": pd.DataFrame([(*key, packed) for key, packed in flags.items()],
                                    columns=[*FLAG_KEYS, "packed"])}
    if (out / "units").is_dir():
        write(out, frames)
    text: list[str] = []

    site: list[pd.DataFrame] = []

    def say(line: str = "") -> None:
        text.append(line)

    def told(section: str, frame: pd.DataFrame, **fixed: str) -> pd.DataFrame:
        site.append(facts(section, frame, **fixed))
        return frame

    # parleml-mli's extra settings are read in their own section and nowhere else.
    by_setting = at_settings(measures, models)
    measures, outcomes = (frame[~frame["check"].isin(baselines.SETTINGS)] for frame in (measures, outcomes))
    main_rows = measures[measures["check"] == "main"]
    families = sorted(set(main_rows["family"]) - {"-"})
    numeric = _spread(main_rows[main_rows["form"] == "one-hot"], families)
    folds = ", ".join(str(int(f)) for f in sorted(measures["fold"].unique()))
    say(f"Tables: {measures['table'].nunique()}; folds: {folds}; "
        f"models: {', '.join(families)}")

    say("\n== which method gives a list at all (first fold; one-hot: numbers only, columns: category columns, "
        "missing: missing values) ==")
    say(_show(told("gave", gave(outcomes, measures))))
    rows = models[models["check"] == "main"].groupby("table")["rows_test"].max() if not models.empty else []
    told("run", pd.DataFrame([{"tables": measures["table"].nunique(), "folds": measures["fold"].nunique(),
                               "families": " ".join(families), "test_rows_least": int(min(rows, default=0)),
                               "test_rows_most": int(max(rows, default=0))}]))

    for part, (ours, names) in PARTS.items():
        sized = numeric[numeric["size"].isin(("small", "-") if part == "all-class" else ("default", "-"))]
        kind = "model" if part == "all-class" else "list"
        sized = _less_model(sized, models, "small") if part == "all-class" \
            else _of_model(_precision_less_model(sized, models, "default"), models, "default")
        say(f"\n== {part}: {ours} against the other methods (one column per category value) ==")
        say("(rules, conditions, the share of the class found and the precision of a whole list are at each method's "
            "default settings, and follow from them)")
        own = OWN_KIND.get(part, ())
        say(_show(told("means", _means(sized, kind, (*(m for m in names if m not in own), *SHOWN[part])), part=part)))
        for measure in names:
            against = _of_kind(sized, part) if measure in own else sized
            found = told("compare", compare(against, ours, measure, kind), part=part, measure=measure)
            if not found.empty:
                say(f"\n{MEASURES[measure][2]} ({measure}; gain is in parleml-mli's favour when positive"
                    f"{'; a count at the default settings, so no verdict' if measure in COUNTS else ''})")
                say(_show(found))
        if part == "all-class":
            say("\nF1 against the conditions to read, each size of a method by itself (ahead, level and behind "
                "are parleml-mli's tables)")
            say(_show(told("each_size", at_each_size(sized, ours, kind))))
            say(f"\ntables on which a list keeps the model's quality (F1 at most {KEPT_MARGIN} under the F1 of "
                "the model's own decisions, which cut its score at one half)")
            say(_show(told("kept", kept_quality(sized))))
            say("\naverage ranks on F1 (1 is best), the Friedman test, and each method against parleml-mli")
            say(_show(told("ranks", ranked(sized, ours, "f1", kind))))
            continue
        lists, shares = _of_kind(sized, part), _class_shares(models)
        say(f"\n{ours} and the other lists of its kind at fixed shares of the class found, by the class share of the "
            "table (lists: a table and a fold each; reach: the lists that find the share; the rules read, the "
            "precision and its distance from the model's own: of those lists)")
        say(_show(told("at_share", at_shares(lists, shares).rename(columns={"group": "verdict"}), part=part)
                  .rename(columns={"verdict": "group"})))
        if part != "independent":
            say(f"\n{NOT_A_RANKING}")
            continue
        ranks = rankings(lists, models)
        grouped = by_class_share(ranks)
        say("\nthe rules as a ranking of the test rows (a row's place is the place of the first rule that flags it; "
            "rows no rule flags are tied last): means over the tables, by the class share of the table. Average "
            "precision less the class share is what the rules add to a random ranking; of_model is the share of the "
            "model's own average precision")
        say(_show(grouped))
        told("ranking", grouped.rename(columns={"group": "verdict"}), part=part)
        if not ranks.empty:
            for group, rows in _by_group(lists, shares):
                found = compare(rows, ours, "average_precision", kind)
                if not found.empty:
                    say(f"\naverage precision, {ours} against the other methods, tables with a class share: {group}")
                    say(_show(found))
                    told("ranking_compare", found, part=part, method=ours, verdict=group, measure="average_precision")
            say("\nper table")
            say(_show(ranks))

    say("\n== the two bars are settings: parleml-mli's lists at three settings, on the same models ==")
    say("defaults: a minimal precision of twice the class share or 0.5, the lower, and at least 1.3 times the class "
        "share; " + "; ".join(f"{name}: min_precision={values['min_precision']:g}"
                              for name, values in baselines.SETTINGS.items())
        + " (raised to the class share). The same for every table. Every comparison with another method in this "
        "report uses the defaults alone. A default is 0.5 or higher when the class is a quarter of the rows or more: "
        "bar_above_default counts the lists for which a setting asks for more than the defaults do. All three run on "
        "the same folds.")
    for method in dict.fromkeys(by_setting["method"]) if not by_setting.empty else ():
        say(f"\n{method}")
        say(_show(by_setting[by_setting["method"] == method].drop(columns="method").dropna(axis=1, how="all")))
    if by_setting.empty:
        say(_show(by_setting))
    told("settings", by_setting.rename(columns={"group": "verdict", "setting": "measure"}))
    if not models.empty:
        say("\n== the models themselves, the reference (mean over tables and folds) ==")
        say(_show(models[models["check"] == "main"].groupby(["family", "form", "size"], as_index=False)[
            [c for c in ("auc", "average_precision", "f1", "balanced_accuracy", "needed25_precision",
                         "needed50_precision", "needed75_precision", "leaves") if c in models]].mean()))

    ours_lists = main_rows[(main_rows["kind"] == "list") & main_rows["method"].str.startswith("parleml-mli")
                           & (main_rows["size"] == "default")]
    say("\n== what the held-out rows did to parleml-mli's lists: rules found on the training rows, what the "
        "choosing rows said of them, and the listed rules judged again on the test rows ==")
    chosen, status = (_counted(ours_lists, prefix, ("method", "form")) for prefix in ("choice_", "status_"))
    say(_show(told("chosen", chosen if status.empty or chosen.empty
                   else chosen.merge(status, how="outer", on=["method", "form"]))))

    say("\n== labels with no signal: what each method lists ==")
    noise = measures[(measures["check"] == "noise") & (measures["kind"] == "list")]
    say(_show(told("noise", _means(noise, "list", ("rules", "ten_lift_train_median", "ten_lift_median")))))
    for _, row in _counted(noise, "choice_").iterrows():
        runs = int(((noise["method"] == row["method"]) & (noise["measure"] == "rules")).sum())
        told("noise_search", pd.DataFrame([{**row, "runs": runs}]))
        say(f"{row['method']}: over {runs} runs on shuffled labels the search found {int(row['choice_found'])} "
            f"rules on the training rows and the choosing rows let {int(row['choice_holds_up'])} through "
            f"({int(row.get('choice_does_not_hold_up', 0))} did not hold up, "
            f"{int(row.get('choice_too_few_rows', 0))} covered too few rows to say, "
            f"{int(row.get('choice_not_reached', 0))} came after the list's end)")

    say("\n== the verdict tested: every rule the search found, by the verdict of the choosing rows, measured on "
        "the test rows (first fold) ==")
    judged = main_rows[main_rows["measure"].str.startswith("judged_")]
    if not judged.empty:
        parts = judged["measure"].str.extract(rf"judged_({'|'.join(VERDICTS)})_(\w+)")
        by_verdict = judged.assign(verdict=parts[0], what=parts[1])
        counts = by_verdict[by_verdict["what"] != "lift_median"].groupby(["method", "verdict", "what"])["value"] \
            .sum().unstack(fill_value=0.0).astype(int)
        lifts = by_verdict[by_verdict["what"] == "lift_median"].groupby(["method", "verdict"])["value"].median()
        say(_show(told("verdict", counts.join(lifts.rename("lift_median"))[["measured", "above_base", "lift_median"]]
                       .reset_index()), digits=2))
        passed = counts.xs("holds_up", level="verdict")
        for method, row in passed[passed["measured"] > 0].iterrows():
            low, high = _interval(int(row["above_base"]), int(row["measured"]))
            say(f"{method}: of {row['measured']} rules the choosing rows marked 'holds up', {row['above_base']} are "
                f"above the base rate on the test rows ({100 * row['above_base'] / row['measured']:.1f}%, 95% "
                f"interval {100 * low:.1f}% to {100 * high:.1f}%)")

    say("\n== stability: the test rows the first ten rules flag, over five resamples ==")
    stable = stability(flags)
    if not stable.empty:
        stable["method"] = stable["method"].map(_group)
        say(_show(told("stability", stable.groupby(["family", "method"], as_index=False)["same_rows"].mean())))

    say("\n== parleml-mli's lists by the form of the table (mean over tables and folds) ==")
    say(_show(ours_lists[ours_lists["measure"].isin(("rules", "found", "precision"))]
              .groupby(["method", "form", "measure"])["value"].mean().unstack().reset_index()
              if not ours_lists.empty else pd.DataFrame()))

    say("\n== cost and answers: seconds to build a list per method, and what did not give a list ==")
    say(_show(told("cost", outcomes.assign(method=outcomes["method"].map(_group)).groupby("method", as_index=False)
                   .agg(runs=("seconds", "size"), median_s=("seconds", "median"), max_s=("seconds", "max"),
                        gave=("outcome", lambda s: int((s == "ok").sum())))), digits=1))
    failed = outcomes[(outcomes["outcome"] != "ok") & (outcomes["form"] == "one-hot")]
    say(_show(failed.groupby(["method", "family", "size", "outcome"], as_index=False)
              .agg(runs=("seconds", "size"))))
    stopped = outcomes[outcomes["budget_stop"].notna()]
    if not stopped.empty:
        say(_show(stopped.groupby(["method", "family", "budget_stop"], as_index=False)
                  .agg(runs=("seconds", "size"))))

    report = "\n".join(text) + "\n"
    (out / "report.txt").write_text(report, encoding="utf-8", newline="\n")
    print(report, end="")
    if args.publish:
        publish(Path(args.publish), out, frames, report)
        print(f"\nwrote the files to publish into {args.publish}")
    folders = [Path(folder) for folder in (args.site, args.publish) if folder]
    if folders:
        runs = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(out.glob("run.*.json"))]
        suite = runs[0]["suite"] if runs else out.name
        versions = {name: version for run in runs if isinstance(run.get("versions"), dict)
                    for name, version in run["versions"].items()}
        told("versions", pd.DataFrame([versions]) if versions else pd.DataFrame())
        for folder in folders:
            target = folder / f"mli-rules-eval-{suite}.csv"
            pd.concat([part for part in site if not part.empty]).to_csv(target, index=False, lineterminator="\n")
            print(f"\nwrote {target}")
    return 0


def _interval(hits: int, rows: int, z: float = 1.96) -> tuple[float, float]:
    """The Wilson interval of ``hits / rows``."""
    p = hits / rows
    centre, spread = p + z * z / (2 * rows), z * np.sqrt(p * (1 - p) / rows + z * z / (4 * rows * rows))
    return float((centre - spread) / (1 + z * z / rows)), float((centre + spread) / (1 + z * z / rows))


if __name__ == "__main__":
    sys.exit(main())
