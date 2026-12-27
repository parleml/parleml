# SPDX-License-Identifier: MIT
"""The three rule lists of parleml-mli on public tables, beside the free rule libraries.

    pip install -r requirements-mli.txt
    python rules_tables.py                        # the models, parleml-mli's lists, the trees and RuleFit
    python rules_tables.py --rule-libraries       # the rule libraries on the same models (an environment of its own)
    python rules_report.py results/rules16

Rules are not a contest with the model: a boosted model's own scores rank cases better than any readable list. What
is measured here is what a reader of rules pays and gets: how many rules and conditions have to be read, what they
tell about the class, how different the rules are from one another, and whether they hold on rows they were not
found on. parleml-mli has three lists with three purposes, and each is measured on its own:

``parleml-mli all-class``
    One ordered list that decides every row, for either class. Measured as a model you can read: how well it
    predicts on the held-out rows and how much of the model's quality it keeps, against how much there is to read.
``parleml-mli sequential``
    A short list about one class, each rule adding rows the rules above it did not reach. Measured by how few rules
    find a quarter, a half and three quarters of the class, and by its precision against the model's own at the
    share of the class the list finds.
``parleml-mli independent``
    Rules that each stand alone. Measured by its ten best rules, each by itself, by how different they are, and by
    its precision against the model's own when a quarter, a half and three quarters of the class is found.

**A measure that does not hang on a threshold, for independent rules.** How many rules a list holds, and how precise
and how broad they are, follows from the bars its method sets: a lower bar gives more and broader rules, more of the
class found and less precision. So rules that are each read by itself, parleml-mli's and the other methods' alike, are
also read as a ranking of the test rows (:func:`rule_baselines.ranking`): a row's place is the place of the first rule
of the list that flags it, the rows of one rule are tied, and the rows no rule flags come last, tied. The order of
every list is fixed before the test rows are seen: parleml-mli's own order, and for the other methods the lower bound
of each rule's precision on their training rows. Recorded are the area under the precision-recall curve (average
precision, ties read as scikit-learn reads them), the same less the class share, which is what a random ranking
scores, and the area under the ROC curve; the report adds the share of the fitted model's own average precision on the
same rows. A list read from the top (the sequential list, RuleCOSI+, RIPPER) is a few decisions and not a ranking: the
same numbers are recorded for it, and the report compares none of them. A method that answers with a list without a
rule ranks nothing and scores the class share; a method that gives no answer has no value.

**The tables.** ``suites/rules16.json``: the fifteen binary tables of TabArena-24 on TabArena's own first three
folds, and the bank's telephone campaign split three times; the class the rules are about is the less frequent one.
``suites/rulecosi_uci.json`` (``--suite``): the tables of the article that introduced RuleCOSI+ that OpenML
serves, each with the class the article names against the rest, split five times. That suite is the article's
own ground and says how it is run: scikit-learn's gradient boosting, LightGBM and XGBoost, the list that decides
every row, and every held-out row a test row.

**The rows.** Each split's held-out rows are parted once, by class, in two halves. parleml-mli tests every rule of
a list about one class on held-out rows before it lists it, so one half (the *choosing rows*) is handed to it for
that. Every number of every method is measured on the other half (the *test rows*), which no method sees. So that
no method has fewer labelled rows than parleml-mli, every other method, and parleml-mli's all-class list, is
handed the choosing rows as further training rows. The model is trained on the training rows alone.

**The forms of a table** (:data:`FORMS`). ``one-hot``: one column per category value, a missing number filled with
the training rows' median, which is the form the other libraries need and the one the lists are compared on.
``columns``: the table's own columns, categories as categories and missing numbers left missing. ``missing``: the
one-hot form with missing numbers left missing and one number in twenty blanked besides. The last two ask one
question of every library that reads a model: does it give a list for a model trained this way, and does the list
still decide as the model does. On the folds after the first only parleml-mli is run on them.

**The models** (:data:`FAMILIES`): LightGBM, XGBoost and CatBoost first, then scikit-learn's gradient boosting and
random forest, each untuned at 100 trees, so every method reads the whole model. A list that decides every row is
built by combining the trees' rules pairwise and does not finish on a model of that size, for parleml-mli or for
RuleCOSI+, so it is measured on a second, small fit of each booster (:data:`SMALL`).

**Every method at its defaults.** parleml-mli's lists are what ``extract_rules`` gives with no setting changed.
The other methods run at theirs; one that comes in sizes (a tree's depth, RuleFit's number of rules) is run at
each, and the report takes its best.

**The bars are settings.** (The sequential list has the two settings with the sharpest rules first, the objective that
ends at a minimal precision.) A rule of parleml-mli's two lists about one class has to reach a minimal precision and a
minimal number of rows of the class. Beside the defaults, both lists are therefore made at two more settings of the
minimal precision (:data:`rule_baselines.SETTINGS`), the same two for every table: ``strict``, 0.5, for rules to act
on, and ``permissive``, the class share itself, for rules that help to understand the class. The minimal number of
rows of the class and the 50 rules an independent list holds stay at their defaults. They show the trade and are
no further tries at the comparison: every comparison with another method reads the defaults alone. On a table whose
class is a quarter of the rows or more the default is 0.5 or higher already, so ``strict`` asks for nothing more
there (and for less than the default where the class is more than 38% of the rows). Both settings run on every
fold, as the defaults do: a list about one class takes seconds, so leaving folds out would save little and compare
the settings on fewer lists. They run on the one-hot form only, and without the second search of fold 0 for every
rule found.

**The checks.** On fold 0 the labels are shuffled (``noise``): a method that lists rules there lists chance. On
the first fold's models parleml-mli is also asked for every rule its search found (``keep="all"``), each with the
verdict of the choosing rows, and each is measured on the test rows: the test of the verdict itself. And on fold 0
each model is trained five times, each on 80% of the training rows (``resample0`` to ``resample4``), and the test
rows the first ten rules flag are kept, so the report can say how alike two runs are.

The methods work in processes apart from the run. One that has not answered after ``--minutes`` (default 10) is
stopped with its process; a method that does not finish, or stops with an error, is recorded with the reason and
counts as giving no list.

A run writes a file per unit of work under ``<out>/units`` (a table, a fold, a check, a model), so a relaunch goes
on where the last one stopped, and ``run.<pass>.json`` with the versions installed. ``--rule-libraries`` imports no
ParleML package; ``--rule-libraries "ruleopt RUX"`` runs the libraries named and writes beside the others, for a
library that needs an environment of its own (ruleopt 1.2.1 stops on Windows with NumPy 2 and runs on Linux).
``--tables``, ``--folds``, ``--families`` and ``--checks`` run a part.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import role_tables
import rule_baselines as baselines
import tabarena
from recording import installed, require_release

__all__ = ["CHECKS", "CHOOSING_SHARE", "FAMILIES", "FORMS", "SMALL", "Table", "Unit", "checked", "load", "main",
           "measure_list", "units"]

HERE = Path(__file__).resolve().parent
SEED = 0
#: The measurement itself; parleml-mli's lists at its two extra settings, on the models of the measurement; and the
#: checks, which run on fold 0 with the two models every library reads.
CHECKS = ("main", *baselines.SETTINGS, "noise", *(f"resample{i}" for i in range(5)))
CHECK_FAMILIES = ("xgboost", "lightgbm")
#: The share of a split's held-out rows that judge parleml-mli's rules; the rest are the test rows.
CHOOSING_SHARE = 0.5
#: The forms a table is read in (the module's text), and the share of numbers the ``missing`` form blanks.
FORMS = ("one-hot", "columns", "missing")
BLANKED = 0.05
#: The small fit the all-class list is measured on: trees and their depth.
SMALL = {"trees": 30, "depth": 3}
#: The packages whose versions a run records.
RECORDED = ("parleml-mli", "parleml-fe", "lightgbm", "xgboost", "catboost", "scikit-learn", "imodels", "numpy",
            "pandas")
#: How many of a list's rules a unit's file keeps as text.
KEPT_TEXTS = 60


def _lightgbm(categorical: Sequence[str], threads: int, seed: int, small: bool) -> Any:
    from lightgbm import LGBMClassifier

    size = {"n_estimators": SMALL["trees"], "max_depth": SMALL["depth"], "num_leaves": 2 ** SMALL["depth"]} \
        if small else {"n_estimators": 100}
    return LGBMClassifier(**size, n_jobs=threads, random_state=seed, verbose=-1)


def _xgboost(categorical: Sequence[str], threads: int, seed: int, small: bool) -> Any:
    from xgboost import XGBClassifier

    size = {"n_estimators": SMALL["trees"], "max_depth": SMALL["depth"]} if small else {"n_estimators": 100}
    return XGBClassifier(**size, tree_method="hist", enable_categorical=True, n_jobs=threads, random_state=seed)


def _catboost(categorical: Sequence[str], threads: int, seed: int, small: bool) -> Any:
    from catboost import CatBoostClassifier

    size = {"iterations": SMALL["trees"], "depth": SMALL["depth"]} if small else {"iterations": 100}
    return CatBoostClassifier(**size, cat_features=list(categorical), thread_count=threads, random_seed=seed,
                              verbose=0, allow_writing_files=False)


def _gradient_boosting(categorical: Sequence[str], threads: int, seed: int, small: bool) -> Any:
    from sklearn.ensemble import GradientBoostingClassifier

    size = {"n_estimators": SMALL["trees"], "max_depth": SMALL["depth"]} if small else {"n_estimators": 100}
    return GradientBoostingClassifier(**size, random_state=seed)


def _random_forest(categorical: Sequence[str], threads: int, seed: int, small: bool) -> Any:
    from sklearn.ensemble import RandomForestClassifier

    size = {"n_estimators": SMALL["trees"], "max_depth": SMALL["depth"]} if small \
        else {"n_estimators": 100, "min_samples_leaf": 5}
    return RandomForestClassifier(**size, n_jobs=threads, random_state=seed)


@dataclass(frozen=True)
class Family:
    """A model family: its name in the tables, the forms of the table it is trained on, and how it is built."""

    label: str
    forms: tuple[str, ...]
    build: Callable[[Sequence[str], int, int, bool], Any]


#: The model families, the three that matter most first.
FAMILIES: dict[str, Family] = {
    "lightgbm": Family("LightGBM", FORMS, _lightgbm),
    "xgboost": Family("XGBoost", FORMS, _xgboost),
    "catboost": Family("CatBoost", FORMS, _catboost),
    "gradient_boosting": Family("Gradient boosting (scikit-learn)", ("one-hot",), _gradient_boosting),
    "random_forest": Family("Random forest (scikit-learn)", ("one-hot",), _random_forest),
}
FIRST = ("lightgbm", "xgboost", "catboost")


@dataclass(frozen=True)
class Table:
    """One split of one table: each form of its columns for the training rows, the choosing rows and the test rows
    (the module's text), the labels of each (1 for the class the rules are about) and the names of the category
    columns."""

    name: str
    fold: int
    train: dict[str, pd.DataFrame]
    choose: dict[str, pd.DataFrame]
    test: dict[str, pd.DataFrame]
    y_train: np.ndarray
    y_choose: np.ndarray
    y_test: np.ndarray
    categorical: list[str]

    def given(self) -> Table:
        """The split as a method that tests no rule on held-out rows is handed it: the choosing rows are further
        training rows."""
        return replace(self, train={form: pd.concat([rows, self.choose[form]], ignore_index=True)
                                    for form, rows in self.train.items()},
                       y_train=np.concatenate([self.y_train, self.y_choose]))


@dataclass(frozen=True)
class Unit:
    """A unit of work: one model of one split under one check. ``family``, ``form`` and ``size`` are "-" for the
    lists that need no model."""

    table: str
    fold: int
    check: str
    family: str = "-"
    form: str = "one-hot"
    size: str = "-"

    @property
    def key(self) -> str:
        return "__".join((self.table, f"fold{self.fold}", self.check, self.family, self.form, self.size))

    @property
    def model_key(self) -> str:
        """The key of the unit whose model this one reads: its own, or for an extra setting the measurement's."""
        return replace(self, check="main").key if self.check in baselines.SETTINGS else self.key

    def record(self) -> dict[str, Any]:
        return {"table": self.table, "fold": self.fold, "check": self.check, "family": self.family,
                "form": self.form, "size": self.size}


def _names(columns: Sequence[str]) -> list[str]:
    """``columns`` as Python names, each once: a rule over them reads as an expression."""
    out: list[str] = []
    for column in columns:
        name = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(column))
        name = name if name[:1].isalpha() or name[:1] == "_" else f"c_{name}"
        while name in out:
            name += "_"
        out.append(name)
    return out


def part_held_out(held_idx: Sequence[int] | np.ndarray, y: np.ndarray, *, share: float = CHOOSING_SHARE,
                  seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """The held-out rows ``held_idx`` (positions in ``y``) parted once, by class: the choosing rows (``share`` of
    them) and the test rows, each in the table's order."""
    from sklearn.model_selection import train_test_split

    choose_idx, test_idx = train_test_split(np.asarray(held_idx), train_size=share, stratify=y[held_idx],
                                            random_state=seed)
    return np.sort(choose_idx), np.sort(test_idx)


def held_rows(X_choose: pd.DataFrame, y_choose: np.ndarray, X_test: pd.DataFrame, y_test: np.ndarray
              ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """The held-out rows as parleml-mli is handed them for a list about one class: the choosing rows, then the test
    rows, their labels, and the mask (``chooses``) that marks the choosing rows, so the test rows choose nothing and
    the list's Test numbers are theirs alone."""
    held = pd.concat([X_choose, X_test], ignore_index=True)
    y_held = np.concatenate([np.asarray(y_choose), np.asarray(y_test)])
    return held, y_held, np.arange(len(y_held)) < len(y_choose)


def load(entry: dict[str, Any], fold: int, cache: Path) -> Table:
    """Fold ``fold`` of the suite's table ``entry``: a table of TabArena on TabArena's own fold, or a table read
    from its own files or from OpenML and split with the entry's seed for that fold. The held-out rows are then
    parted by class into the choosing rows and the test rows (in the entry's own share, when its split gives a
    ``choosing_share``; with 0 every held-out row is a test row, for a suite run without the lists about one
    class)."""
    from sklearn.model_selection import train_test_split

    if "tabarena_task" in entry:
        split = tabarena.load(entry, fold, cache)
        if split.task != "binary":
            raise SystemExit(f"{entry['name']}: not a binary table")
        raw, y = split.frame.drop(columns=[split.target]), split.frame[split.target].to_numpy()
        categorical, dates = list(split.categorical), list(split.dates)
        train_idx, held_idx = split.train_idx, split.test_idx
        y = (y == int(np.argmin(np.bincount(y, minlength=2)))).astype(int)     # the less frequent class
    else:
        if "openml_id" in entry:
            from sklearn.datasets import fetch_openml

            raw = fetch_openml(data_id=entry["openml_id"], as_frame=True, parser="auto",
                               data_home=str(cache / "openml")).frame
            y = raw.pop(entry["target"]).astype(str).isin(entry["positive"]).to_numpy().astype(int)
        else:
            local = role_tables.files({**entry, "source": "url"}, cache)
            raw = pd.concat([pd.read_parquet(local[f["url"]]) for f in entry["files"]], ignore_index=True)
            raw.columns = entry["columns"]
            y = pd.factorize(raw.pop(entry["target"]).astype(str), sort=True)[0]
            y = (y == int(np.argmin(np.bincount(y, minlength=2)))).astype(int)
        raw = raw.drop(columns=entry.get("drop", []))
        categorical = [c for c in raw.columns if not pd.api.types.is_numeric_dtype(raw[c])]
        dates = []
        seeds = entry["split"]["seeds"]
        if fold >= len(seeds):
            raise SystemExit(f"{entry['name']}: the suite gives it {len(seeds)} splits, not a fold {fold}")
        train_idx, held_idx = train_test_split(np.arange(len(y)), test_size=entry["split"]["held_out"], stratify=y,
                                               random_state=seeds[fold])
    share = entry.get("split", {}).get("choosing_share", CHOOSING_SHARE)
    if share:
        choose_idx, test_idx = part_held_out(held_idx, y, share=share, seed=SEED + fold)
    else:                                        # a suite that asks for no list about one class
        choose_idx, test_idx = np.zeros(0, dtype=int), np.sort(held_idx)
    names = dict(zip(raw.columns, _names(list(raw.columns)), strict=True))
    columns = pd.DataFrame(index=raw.index)
    for c in raw.columns:
        if c in categorical:
            columns[names[c]] = raw[c].astype(str).astype("category")
        elif c in dates:
            columns[names[c]] = raw[c].astype("int64") / 86_400e9        # days
        else:
            columns[names[c]] = raw[c].astype(float)
    categorical = [names[c] for c in categorical]
    one_hot = pd.get_dummies(columns, columns=categorical, dtype=float)
    blanked = one_hot.copy()
    rng = np.random.default_rng(SEED)
    for c in columns.columns.difference(categorical, sort=False):
        blanked.loc[rng.random(len(blanked)) < BLANKED, c] = np.nan
    one_hot.columns = blanked.columns = _names(list(one_hot.columns))
    one_hot = one_hot.fillna(one_hot.iloc[train_idx].median())
    forms = {"one-hot": one_hot, "columns": columns, "missing": blanked}

    def rows(of: np.ndarray) -> dict[str, pd.DataFrame]:
        return {form: frame.iloc[of].reset_index(drop=True) for form, frame in forms.items()}

    return Table(entry["name"], fold, rows(train_idx), rows(choose_idx), rows(test_idx),
                 y[train_idx], y[choose_idx], y[test_idx], categorical)


def checked(table: Table, check: str) -> Table:
    """``table`` as the check ``check`` reads it: as it is (``main`` and the extra settings), with
    the labels of the training, the choosing and the test rows shuffled (``noise``), or with 80% of the training
    rows, drawn without replacement (``resample<i>``)."""
    if check == "main" or check in baselines.SETTINGS:
        return table
    if check == "noise":
        rng = np.random.default_rng(SEED)
        return replace(table, y_train=rng.permutation(table.y_train), y_choose=rng.permutation(table.y_choose),
                       y_test=rng.permutation(table.y_test))
    rng = np.random.default_rng(SEED + 1 + int(check.removeprefix("resample")))
    rows = np.sort(rng.choice(len(table.y_train), size=int(0.8 * len(table.y_train)), replace=False))
    return replace(table, train={k: f.iloc[rows].reset_index(drop=True) for k, f in table.train.items()},
                   y_train=table.y_train[rows])


SIZES = ("default", "small")


def units(table: str, fold: int, families: Sequence[str], checks: Sequence[str],
          sizes: Sequence[str] = SIZES) -> Iterator[Unit]:
    """The units of one split, in the order they run: per check, the lists that need no model, then each model in
    each form, at each of ``sizes`` (``main``) or at its default size (the other checks). An extra setting has a
    unit per model of the one-hot form, on every fold. The checks run on fold 0, on the one-hot form, with
    :data:`CHECK_FAMILIES`."""
    for check in checks:
        if check in baselines.SETTINGS:
            if SIZES[0] in sizes:                  # a suite of small models alone has no list about one class
                yield from (Unit(table, fold, check, family, "one-hot", SIZES[0]) for family in families)
            continue
        if check != "main" and fold != 0:
            continue
        yield Unit(table, fold, check)
        for family in families:
            if check != "main" and family not in CHECK_FAMILIES:
                continue
            for form in FAMILIES[family].forms if check == "main" else ("one-hot",):
                for size in sizes if check == "main" else SIZES[:1]:
                    yield Unit(table, fold, check, family, form, size)


def _leaves(model: Any) -> int | None:
    """The leaves of every tree of ``model``: the rules its trees read as, which the RuleCOSI+ article takes as the
    size of a model. None when the model does not say."""
    try:
        kind = type(model).__name__
        if kind == "LGBMClassifier":
            return int(sum(tree["num_leaves"] for tree in model.booster_.dump_model()["tree_info"]))
        if kind == "XGBClassifier":
            return int((model.get_booster().trees_to_dataframe()["Feature"] == "Leaf").sum())
        if kind == "CatBoostClassifier":
            return int(sum(model.get_tree_leaf_counts()))
        return int(sum(tree.tree_.n_leaves for tree in np.ravel(model.estimators_)))
    except Exception:                              # noqa: BLE001 - a size is a courtesy, not a result
        return None


# ---- the measures of one list ------------------------------------------------------------------------------------

def measure_list(one: baselines.RuleList, y_train: np.ndarray, y_test: np.ndarray, names: Sequence[str]
                 ) -> dict[str, Any]:
    """Every measure of a list of rules for the positive class (the module's text and :mod:`rule_baselines`)."""
    out: dict[str, Any] = {"rules": len(one.texts), **baselines.ranking(one, y_test)}
    if not one.texts:
        return out
    whole = np.asarray(one.test, dtype=bool).any(axis=0)
    positives = np.asarray(y_test) == 1
    train_ten, y_tr = np.asarray(one.train, dtype=bool)[:10], np.asarray(y_train) == 1
    with np.errstate(divide="ignore", invalid="ignore"):
        ten_train = (train_ten & y_tr).sum(axis=1) / train_ten.sum(axis=1)
    out.update({
        "conditions_per_rule": float(np.mean(one.conditions)),
        "found": float((whole & positives).sum() / max(int(positives.sum()), 1)),
        "precision": float(positives[whole].mean()) if whole.any() else float("nan"),
        "shared_rows": baselines.shared_rows(np.asarray(one.test)[:50]),
        "separate": baselines.separate(one, y_train, y_test),
        "ten_lift_train_median": float(np.nanmedian(ten_train) / max(float(y_tr.mean()), 1e-12)),
        "adds": baselines.adds(one, y_test),
    })
    for share in baselines.SHARES:
        found = baselines.needed(one, y_test, share)
        for key, value in (found or {}).items():
            out[f"needed{round(100 * share)}_{key}"] = value
    for conditions, value in baselines.told(one, y_test).items():
        out[f"told{conditions}"] = value
    for key, value in (baselines.kept(one, y_train, y_test) or {}).items():
        out[f"kept_{key}"] = value
    for key, value in baselines.best_ten(one, y_train, y_test, names).items():
        out[f"ten_{key}"] = value
    return out


def _flagged_ten(one: baselines.RuleList) -> str:
    """The held-out rows a list's first ten rules flag, packed (the report reads them back for stability)."""
    flags = np.asarray(one.test, dtype=bool)[:10]
    rows = flags.any(axis=0) if len(flags) else np.zeros(np.asarray(one.test).shape[-1], dtype=bool)
    return np.packbits(rows).tobytes().hex()


def _texts(one: baselines.RuleList, y_train: np.ndarray, y_test: np.ndarray,
           extra: dict[str, list[Any]] | None = None) -> list[dict[str, Any]]:
    """The first :data:`KEPT_TEXTS` rules of a list as records, with whatever ``extra`` holds per rule."""
    frame = baselines.rule_rows(one, y_train, y_test).drop(columns=["method"]).head(KEPT_TEXTS)
    for key, values in (extra or {}).items():
        frame[key] = list(values)[:len(frame)]
    return json.loads(frame.to_json(orient="records"))


def _first_match_scores(rules: list[Any], train: np.ndarray, test: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """A list that is read from the top, as a scoring model: a held-out row gets the share of the positive class
    among the training rows that its deciding rule decides (the first rule that matches; one positive and one
    negative row are added to each count, so no score is 0 or 1). A row that no rule matches gets the share of
    the whole training table."""
    y = np.asarray(y_train) == 1

    def deciding(rows: np.ndarray) -> np.ndarray:
        first = np.full(len(rows), len(rules))
        for position, rule in enumerate(rules):
            first[(first == len(rules)) & np.asarray(rule.evaluate(rows), dtype=bool)] = position
        return first

    on_train = deciding(train)
    share = np.array([(y[on_train == position].sum() + 1.0) / ((on_train == position).sum() + 2.0)
                      for position in range(len(rules))] + [float(y.mean())])
    return share[deciding(test)]


def _model_reference(scores: np.ndarray, decides: np.ndarray, y_test: np.ndarray) -> dict[str, float]:
    """The model itself on the held-out rows, the reference no readable list is expected to beat: its AUC and
    average precision, the F1 and balanced accuracy of its decisions, and the precision of its highest scores when
    they hold each hundredth of the positives (``precision_at_found``, a text of a hundred numbers: what a list's
    precision is set against at the share of the class the list finds) and each share of
    :data:`rule_baselines.SHARES`."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(y_test) == 1
    as_model = baselines.ReadableModel("the model", decides, decides, 0, 0, [])
    out = {k: v for k, v in baselines.decided(as_model, y_test).items() if k in ("f1", "balanced_accuracy",
                                                                                 "information")}
    both = 0 < y.sum() < len(y)
    out["auc"] = float(roc_auc_score(y, scores)) if both else float("nan")
    out["average_precision"] = float(average_precision_score(y, scores)) if both else float("nan")
    precisions = baselines.model_precisions(scores, y)
    for share in baselines.SHARES:
        out[f"needed{round(100 * share)}_precision"] = baselines.model_at(precisions, share)
    out["precision_at_found"] = " ".join(f"{value:.4f}" for value in precisions)
    return out


# ---- the work of one method, in a process of its own ------------------------------------------------------------

VERDICTS = ("holds_up", "does_not_hold_up", "too_few_rows")


def _ours(method: str, model_path: str, X: pd.DataFrame, y: np.ndarray, X_choose: pd.DataFrame | None,
          y_choose: np.ndarray | None, X_test: pd.DataFrame, y_test: np.ndarray, every: bool,
          setting: dict[str, float] | None = None) -> dict[str, Any]:
    """One of parleml-mli's lists for the saved model, as ``extract_rules`` gives it with no setting changed, or
    with those of ``setting`` (:data:`rule_baselines.SETTINGS`).

    A list about one class is handed the choosing rows to test its rules on, with the test rows after them, marked
    as the rows that choose nothing. What comes back is the list, the verdict each listed rule gets again on the
    test rows (``status``), the search's own count of what the choosing rows judged (``choice``) and the two bars a
    rule had to reach on the training rows (``bars``). With ``every``, the search is asked a second time for every
    rule it found (``keep="all"``): each rule's verdict on the choosing rows, and its rows and hits on the test rows
    (for the sequential list, the rows the rules that held up above it leave, as it was judged), which is how the
    verdict is tested. The all-class list tests no single rule and takes ``X`` as it is handed."""
    import dataclasses

    import joblib
    from parleml_mli.config import RulesConfig, RulesHoldoutConfig
    from parleml_mli.rules import extract_rules

    model = joblib.load(model_path)
    if method == "all_class":
        listed = extract_rules(model=model, X=X, y=y, config=RulesConfig(method=method), positive_class=1,
                               random_state=SEED)
        rules = list(listed.rules)
        decides_test, apply_s = baselines.timed(lambda: np.asarray(listed.predict(X_test)).astype(int))
        texts = [(rule.text.rsplit(" -> ", 1)[0].replace(" AND ", " and ") if rule.antecedents
                  else baselines.NO_CONDITION[1]) + f" => {int(rule.predicted_class)}" for rule in rules]
        return {"budget_stop": listed.budget_stop, "model": baselines.ReadableModel(
            "parleml-mli all-class", np.asarray(listed.predict(X)).astype(int), decides_test, len(rules),
            int(sum(rule.n_conditions for rule in rules)), texts, apply_s,
            _first_match_scores(rules, *(rows[list(listed.feature_names)].to_numpy() for rows in (X, X_test)), y))}

    held, y_held, chooses = held_rows(X_choose, y_choose, X_test, y_test)

    def mined(keep: str) -> tuple[Any, list[Any], np.ndarray, np.ndarray]:
        # A sequential list ends at a minimal precision when it takes the sharpest rules first; the one built for the
        # best balance, the default, ends by its F1 and has none to set.
        sharp = {"objective": "sharpest"} if setting and method == "sequential" else {}
        config = RulesConfig(method=method, holdout=RulesHoldoutConfig(keep=keep), **sharp, **(setting or {}))
        found = extract_rules(model=model, X=X, y=y, X_test=held, y_test=y_held, chooses=chooses, config=config,
                              positive_class=1, random_state=SEED)
        about = [rule for rule in found.rules if rule.predicted_class == found.positive_class and not rule.is_default]
        # A rule reads the list's columns, in the list's order.
        train, test = (frame[list(found.feature_names)].to_numpy() for frame in (X, X_test))
        flags = [np.stack([rule.evaluate(rows) for rule in about]).astype(bool) if about
                 else np.zeros((0, len(rows)), dtype=bool) for rows in (train, test)]
        return found, about, flags[0], flags[1]

    listed, rules, in_train, in_test = mined("holds_up")
    out: dict[str, Any] = {"budget_stop": listed.budget_stop,
                           "target": baselines.RuleList(f"parleml-mli {method}", [rule.text for rule in rules],
                                                        in_train, in_test, [rule.n_conditions for rule in rules]),
                           "status": [str(rule.holds_up) for rule in rules],
                           "bars": None if listed.acceptance is None else
                           {"precision": listed.acceptance.min_precision, "catches": listed.acceptance.min_catches},
                           "choice": None if listed.choosing is None else
                           {**dataclasses.asdict(listed.choosing), "n_found": listed.choosing.n_found}}
    if every:
        found, judged, _, flags = mined("all")
        if found.ordered:                          # each rule on the rows the rules that held up above it leave
            free = np.ones(flags.shape[1], dtype=bool)
            for i, rule in enumerate(judged):
                matched = flags[i].copy()
                flags[i] &= free
                if rule.choosing_verdict == "holds_up":
                    free &= ~matched
        out["judged"] = [str(rule.choosing_verdict) for rule in judged]
        out["judged_rows"] = flags.sum(axis=1).tolist()
        out["judged_hits"] = (flags & (y_test == 1)).sum(axis=1).tolist()
    return out


def _library(label: str, model_path: str | None, X: pd.DataFrame, y: np.ndarray, X_test: pd.DataFrame,
             y_test: np.ndarray) -> dict[str, Any]:
    """One rule library's answer for the saved model (or for the training rows, when it fits its own)."""
    import rule_libraries

    library = rule_libraries.LIBRARIES[label]
    model = None
    if library.reads_model:
        import joblib

        model = joblib.load(model_path)
    given = library.give(model, X, y, X_test, seed=SEED)
    return {"target": given.target, "model": given.model}


def _plain(kind: str, size: int, X: pd.DataFrame, fit_on: np.ndarray, y: np.ndarray, X_test: pd.DataFrame
           ) -> dict[str, Any]:
    """A list that needs nothing but scikit-learn and imodels: a tree on the labels, RuleFit, or a tree fitted to a
    model's scores (``fit_on``). A tree splits every row, so its rules for the class are the leaves where the class
    is more frequent than in the training rows (:func:`rule_baselines.about_class`)."""
    if kind == "tree":
        listed, model = baselines.tree_both(X, y, X_test, depth=size, seed=SEED)
        return {"target": baselines.about_class(listed, y), "model": model}
    if kind == "rulefit":
        listed, model = baselines.rulefit_both(X, y, X_test, max_rules=size, seed=SEED)
        return {"target": listed, "model": model}
    return {"target": baselines.about_class(baselines.tree_rules("surrogate tree", X, fit_on, y, X_test, depth=size,
                                                                 seed=SEED, classify=False), y)}


_WORK: dict[str, Callable[..., dict[str, Any]]] = {"ours": _ours, "library": _library, "plain": _plain}


def _warm(kind: str) -> None:
    """The imports a kind of work needs, made before its first method is timed."""
    import importlib

    wanted = {"ours": ("parleml_mli.rules",), "plain": ("sklearn.tree", "imodels"),
              "library": ("rule_libraries", "rulecosi", "te2rules.explainer", "ruleopt", "imodels", "sirus",
                          "wittgenstein", "pysubgroup")}[kind]
    for name in wanted:
        try:
            importlib.import_module(name)
        except Exception:                          # noqa: BLE001 - the method itself says what is missing
            continue


def _serve(kind: str, link: Any) -> None:
    """A process that does one kind of work: each job it is sent, answered with ``(what the method gave, "" or why
    it gave nothing, its seconds)``."""
    warnings.filterwarnings("ignore")
    _warm(kind)
    link.send("ready")
    while True:
        try:
            args = link.recv()
        except EOFError:
            return
        started = time.perf_counter()
        try:
            found, note = _WORK[kind](*args), ""
        except baselines.NotApplicable as exc:
            found, note = None, f"not run: {exc}"
        except BaseException as exc:               # noqa: BLE001 - recorded as the method's own answer
            text = str(exc).strip().splitlines()
            found, note = None, f"{type(exc).__name__}: {text[0][:300] if text else ''}"
        link.send((found, note, time.perf_counter() - started))


#: The process of each kind of work that is running, with the run's end of its connection.
_SERVING: dict[str, tuple[Any, Any]] = {}


def _stop(kind: str) -> None:
    worker, link = _SERVING.pop(kind)
    link.close()
    worker.terminate()
    worker.join()


def _in_time(kind: str, jobs: Sequence[tuple[Any, ...]], minutes: float
             ) -> list[tuple[dict[str, Any] | None, str, float]]:
    """The answer of each of ``jobs``: ``(what the method gave, "" or why it gave nothing, its seconds)``. The
    methods of one kind work one after another in a process apart from the run, which stays for the units that
    follow, so its imports are paid once. A method that has not answered after ``minutes`` is recorded as not
    finished and its process is stopped; the next method starts a new one."""
    import multiprocessing

    answers: list[tuple[dict[str, Any] | None, str, float]] = []
    for args in jobs:
        try:
            if kind not in _SERVING:
                # Started afresh on every system: a forked copy of a run that has already used a model's threads
                # can wait for ever on them.
                fresh = multiprocessing.get_context("spawn")
                here, there = fresh.Pipe()
                worker = fresh.Process(target=_serve, args=(kind, there), daemon=True)
                worker.start()
                there.close()
                _SERVING[kind] = (worker, here)
                here.recv()                        # the imports are made
            link = _SERVING[kind][1]
            link.send(args)
            if link.poll(minutes * 60):
                answers.append(link.recv())
                continue
            answers.append((None, f"did not finish in {minutes:g} minutes", minutes * 60))
        except (EOFError, OSError):
            answers.append((None, "the method's process ended without a result", float("nan")))
        _stop(kind)
    return answers


def _method(method: str, found: dict[str, Any] | None, note: str, seconds: float, table: Table,
            names: Sequence[str], model_decides: np.ndarray | None, *, keep_flags: bool,
            leaves: int | None = None) -> dict[str, Any]:
    """The record of one method in a unit's file: what it gave, measured on the test rows of ``table`` (whose
    training rows are the rows the method was handed), or why it gave nothing."""
    record: dict[str, Any] = {"method": method, "seconds": round(seconds, 1), "outcome": note or "ok"}
    if found is None:
        return record
    one, model = found.get("target"), found.get("model")
    if found.get("budget_stop"):
        record["budget_stop"] = found["budget_stop"]
    if one is not None:
        measured = record["list"] = measure_list(one, table.y_train, table.y_test, names)
        extra: dict[str, list[Any]] = {}
        if found.get("choice"):
            # What the search found on the training rows and what the choosing rows said of it.
            for key, value in found["choice"].items():
                if key.startswith("n_"):
                    measured[f"choice_{key[2:]}"] = value
        for key, value in (found.get("bars") or {}).items():
            measured[f"bar_{key}"] = value
        if "status" in found:
            extra["status"] = found["status"]
            for verdict in VERDICTS:
                measured[f"status_{verdict}"] = sum(v == verdict for v in found["status"])
        if "judged" in found:
            rows, hits = np.asarray(found["judged_rows"]), np.asarray(found["judged_hits"])
            base = max(float(np.mean(np.asarray(table.y_test) == 1)), 1e-12)
            for verdict in VERDICTS:
                of = np.asarray([v == verdict for v in found["judged"]], dtype=bool) & (rows > 0)
                lift = hits[of] / rows[of] / base
                measured[f"judged_{verdict}_measured"] = int(of.sum())
                measured[f"judged_{verdict}_above_base"] = int((lift > 1).sum())
                measured[f"judged_{verdict}_lift_median"] = float(np.median(lift)) if len(lift) else None
        record["rules"] = _texts(one, table.y_train, table.y_test, extra)
        if keep_flags:
            record["flagged_ten"] = _flagged_ten(one)
    if model is not None:
        record["model"] = baselines.decided(model, table.y_test, model_decides, leaves)
        record["model_texts"] = model.texts[:KEPT_TEXTS]
    return record


#: parleml-mli's lists, by the name of each in the tables: the rule method that gives it.
OURS = {"parleml-mli sequential": "sequential", "parleml-mli independent": "independent"}


def _run_ours(unit: Unit, table: Table, out: Path, *, threads: int, minutes: float,
              saved: bool = False) -> dict[str, Any]:
    """A unit of the first pass. Without a model: the trees on the labels and RuleFit. With one: the model is
    trained on the training rows and saved (with ``saved``, a model the folder already holds is read and not
    trained again, so the lists are of the very model the other libraries were handed), then parleml-mli's lists
    (the two lists about the class on a model of default size, the all-class list on the small one) and, on the
    one-hot form, the trees fitted to the model's scores. parleml-mli's lists about the class are found on the
    training rows and judged on the choosing rows; every other list is handed both as its training rows
    (:meth:`Table.given`). A unit of an extra setting holds parleml-mli's two lists about the class at that
    setting and nothing else, on the model the measurement saved."""
    import joblib

    given = table.given()
    record: dict[str, Any] = {**unit.record(), "pass": "ours", "rows_train": len(table.y_train),
                              "rows_choose": len(table.y_choose), "rows_test": len(table.y_test),
                              "positives_test": int(table.y_test.sum()), "base_rate": float(table.y_test.mean()),
                              "methods": []}
    keep_flags = unit.check.startswith("resample")
    plain_X, plain_test = given.train["one-hot"], table.test["one-hot"]
    if unit.family == "-":
        named = [(f"tree on the labels depth {size}", ("tree", size)) for size in baselines.TREE_DEPTHS]
        named += [(f"rulefit {size} rules", ("rulefit", size)) for size in baselines.RULEFIT_SIZES]
        answers = _in_time("plain", [(kind, size, plain_X, None, given.y_train, plain_test)
                                     for _, (kind, size) in named], minutes)
        for (method, _), (found, note, seconds) in zip(named, answers, strict=True):
            record["methods"].append(_method(method, found, note, seconds, given, list(plain_X.columns), None,
                                             keep_flags=keep_flags))
        return record
    X, X_test = table.train[unit.form], table.test[unit.form]
    categorical = table.categorical if unit.form == "columns" else []
    setting = baselines.SETTINGS.get(unit.check)
    path = out / "models" / f"{unit.model_key}.joblib"
    if (saved or setting) and path.exists():
        model = joblib.load(path)
    else:
        started = time.perf_counter()
        model = FAMILIES[unit.family].build(categorical, threads, SEED, unit.size == "small").fit(X, table.y_train)
        record["train_s"] = round(time.perf_counter() - started, 1)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path)
    decides = np.asarray(model.predict(X_test)).astype(int)
    leaves = _leaves(model)
    record["model"] = {**_model_reference(model.predict_proba(X_test)[:, 1], decides, table.y_test),
                       "leaves": leaves}
    names = list(X.columns)
    if unit.size == "small":
        found, note, seconds = _in_time("ours", [("all_class", str(path), given.train[unit.form], given.y_train,
                                                  None, None, X_test, table.y_test, False)], minutes)[0]
        record["methods"].append(_method("parleml-mli all-class", found, note, seconds, given, names, decides,
                                         keep_flags=False, leaves=leaves))
        return record
    if not len(table.y_choose):
        raise SystemExit(f"{unit.table}: its suite keeps no choosing rows, so it is run with --sizes small")
    every = unit.check == "main" and unit.fold == 0
    answers = _in_time("ours", [(method, str(path), X, table.y_train, table.choose[unit.form], table.y_choose,
                                 X_test, table.y_test, every, setting) for method in OURS.values()], minutes)
    for method, (found, note, seconds) in zip(OURS, answers, strict=True):
        record["methods"].append(_method(method, found, note, seconds, table, names, decides, keep_flags=keep_flags))
    if unit.form == "one-hot" and not setting:
        scores = model.predict_proba(plain_X)[:, 1]
        answers = _in_time("plain", [("surrogate", depth, plain_X, scores, given.y_train, plain_test)
                                     for depth in baselines.TREE_DEPTHS], minutes)
        for depth, (found, note, seconds) in zip(baselines.TREE_DEPTHS, answers, strict=True):
            record["methods"].append(_method(f"surrogate tree depth {depth}", found, note, seconds, given,
                                             list(plain_X.columns), None, keep_flags=keep_flags))
    return record


def _run_libraries(unit: Unit, table: Table, out: Path, *, minutes: float,
                   only: Sequence[str] | None = None) -> dict[str, Any] | None:
    """A unit of the second pass: every rule library that fits its own trees (a unit without a model), or every
    library that reads a model, on the unit's saved one; of the libraries named in ``only`` when it is given. Each
    is handed the training and the choosing rows as its training rows. None when the first pass has not saved the
    model yet, when none of the libraries asked for has work in the unit, for an extra setting of parleml-mli, or for
    a form that only asks whether a library gives a list (``columns``, ``missing``) on a fold after the first."""
    import joblib

    import rule_libraries

    if unit.check in baselines.SETTINGS or (unit.form != "one-hot" and unit.fold != 0):
        return None
    record: dict[str, Any] = {**unit.record(), "pass": "libraries", "methods": []}
    keep_flags = unit.check.startswith("resample")
    path = out / "models" / f"{unit.key}.joblib"
    decides = leaves = None
    labels = [label for label, library in rule_libraries.LIBRARIES.items()
              if library.reads_model == (unit.family != "-") and (only is None or label in only)]
    if not labels:
        return None
    if unit.family != "-":
        if not path.exists():
            print(f"{unit.key}: no saved model yet (run the first pass)", flush=True)
            return None
        try:
            model = joblib.load(path)
            decides, leaves = np.asarray(model.predict(table.test[unit.form])).astype(int), _leaves(model)
        except Exception as exc:                   # noqa: BLE001 - the libraries' own loads will say the same
            record["model_note"] = f"{type(exc).__name__}: {exc}".splitlines()[0][:300]
    given = table.given()
    X, X_test = given.train[unit.form], table.test[unit.form]
    answers = _in_time("library", [(label, str(path) if unit.family != "-" else None, X, given.y_train, X_test,
                                    table.y_test) for label in labels], minutes)
    for label, (found, note, seconds) in zip(labels, answers, strict=True):
        record["methods"].append(_method(label, found, note, seconds, given, list(X.columns), decides,
                                         keep_flags=keep_flags, leaves=leaves))
    return record


def _versions(packages: Sequence[str]) -> dict[str, str]:
    return {package: installed(package) or "not installed" for package in packages}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--suite", default=str(HERE / "suites" / "rules16.json"))
    parser.add_argument("--out", default=None, help="the folder of results (default: results/<suite>)")
    parser.add_argument("--cache", default=str(tabarena.DEFAULT_CACHE), help="where the tables are downloaded")
    parser.add_argument("--tables", default=None, help="the tables to run, comma-separated (default: all)")
    parser.add_argument("--folds", default=None, help="the folds to run (default: the suite's, else 0,1,2)")
    parser.add_argument("--families", default=None,
                        help=f"the model families, comma-separated, of {', '.join(FAMILIES)} "
                             f"(default: the suite's, else {', '.join(FIRST)})")
    parser.add_argument("--checks", default=None,
                        help=f"the checks to run, comma-separated, of {', '.join(CHECKS)} "
                             "(default: the suite's, else all)")
    parser.add_argument("--sizes", default=None,
                        help=f"the sizes of model to run, comma-separated, of {', '.join(SIZES)} "
                             "(default: the suite's, else both)")
    parser.add_argument("--threads", type=int, default=4, help="the threads each model trains with")
    parser.add_argument("--minutes", type=float, default=10.0,
                        help="the minutes a method gets on one model before it is stopped (default: 10)")
    parser.add_argument("--saved-models", action="store_true",
                        help="the first pass on the models the folder already holds, without training them "
                             "again: parleml-mli's lists from another version of the package on the very models "
                             "the second pass read (move units/ours aside first; a unit that is there is kept)")
    parser.add_argument("--rule-libraries", nargs="?", const="all", default=None, metavar="LIBRARIES",
                        help="the second pass: the rule libraries of rule_libraries.py on the models the first "
                             "pass saved; imports no ParleML package. With names, comma-separated, only those "
                             "(a library that needs an environment of its own)")
    args = parser.parse_args(argv)
    suite = json.loads(Path(args.suite).read_text(encoding="utf-8"))
    asked = suite.get("run", {})                   # what a suite is meant to be run with, unless the call says

    def chosen(said: str | None, key: str, default: Sequence[str]) -> list[str]:
        return [n.strip() for n in said.split(",") if n.strip()] if said else list(asked.get(key, default))

    families, checks, sizes = (chosen(args.families, "families", FIRST), chosen(args.checks, "checks", CHECKS),
                               chosen(args.sizes, "sizes", SIZES))
    folds = [int(fold) for fold in chosen(args.folds, "folds", (0, 1, 2))]
    for given, known, what in ((families, FAMILIES, "family"), (checks, CHECKS, "check"), (sizes, SIZES, "size")):
        unknown = sorted(set(given) - set(known))
        if unknown:
            parser.error(f"no {what} {', '.join(unknown)}; they are {', '.join(known)}")
    entries = {e["name"]: e for e in suite["datasets"]}
    tables = [n.strip() for n in args.tables.split(",")] if args.tables else list(entries)
    unknown = sorted(set(tables) - set(entries))
    if unknown:
        parser.error(f"the suite has no table {', '.join(unknown)}")
    out = Path(args.out) if args.out else HERE / "results" / suite["name"]
    only = None
    which = "libraries" if args.rule_libraries else "ours"
    if not args.rule_libraries:                    # the second pass imports no ParleML package
        require_release("parleml-mli", "requirements-mli.txt", "rules_tables.py")
    if args.rule_libraries:
        import rule_libraries

        if args.rule_libraries != "all":
            only = [n.strip() for n in args.rule_libraries.split(",") if n.strip()]
            unknown = sorted(set(only) - set(rule_libraries.LIBRARIES))
            if unknown:
                parser.error(f"no rule library {', '.join(unknown)}; they are {', '.join(rule_libraries.LIBRARIES)}")
            which = "libraries-" + "-".join("".join(c if c.isalnum() else "-" for c in n.lower()).strip("-")
                                            for n in only)
    (out / "units" / which).mkdir(parents=True, exist_ok=True)
    if args.rule_libraries:
        versions = {**_versions(("numpy", "pandas", "scikit-learn", "lightgbm", "xgboost", "catboost")),
                    **rule_libraries.versions()}
    else:
        versions = _versions(RECORDED)
    run = {"suite": suite["name"], "pass": which, "threads": args.threads, "minutes": args.minutes, "seed": SEED,
           "small": SMALL, "choosing_share": CHOOSING_SHARE, "blanked": BLANKED,
           "settings": baselines.SETTINGS,
           "python": platform.python_version(), "machine": platform.platform(),
           "versions": versions}
    (out / f"run.{which}.json").write_text(json.dumps(run, indent=2), encoding="utf-8")

    warnings.filterwarnings("ignore")
    for name in tables:
        for fold in folds:
            table = None
            for unit in units(name, fold, families, checks, sizes):
                target = out / "units" / which / f"{unit.key}.json"
                if target.exists():
                    continue
                if table is None:
                    table = load(entries[name], fold, Path(args.cache))
                started = time.perf_counter()
                read = checked(table, unit.check)
                record = _run_libraries(unit, read, out, minutes=args.minutes, only=only) if args.rule_libraries \
                    else _run_ours(unit, read, out, threads=args.threads, minutes=args.minutes,
                                   saved=args.saved_models)
                if record is None:
                    continue
                record["seconds"] = round(time.perf_counter() - started, 1)
                part = target.with_suffix(".part")
                part.write_text(json.dumps(record), encoding="utf-8")
                part.replace(target)
                said = "; ".join(f"{m['method']}: {m['outcome']}" for m in record["methods"] if m["outcome"] != "ok")
                print(f"{unit.key}: {record['seconds']:.0f}s, {len(record['methods'])} methods"
                      + (f"; {said}" if said else ""), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
