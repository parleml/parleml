# SPDX-License-Identifier: MIT
"""How clean are the rules, and how close to the model: parleml-mli beside RuleCOSI+, TE2Rules, a tree and RIPPER.

    pip install -r requirements-mli.txt
    python rules_side_by_side.py                  # the models, parleml-mli's lists and the trees
    python rules_side_by_side.py --peers          # RuleCOSI+, TE2Rules and RIPPER (requirements-rules.txt)
    python rules_side_by_side.py --chance         # parleml-mli's lists on labels in random order
    python rules_side_by_side.py --report         # the tables, from either environment
    python rules_examples.py                      # six of the models, the lists printed one under the other

A small run about one question. You have a trained model and want its rules: what do you get to read, how much of it is
needed, and does it still say what the model says? It is not a contest of predictions.

**The tables** are the sixteen of ``suites/rules16.json``, none chosen and none left out, each with one column per
category value and no missing number, because RuleCOSI+, TE2Rules and a scikit-learn tree need that form. The splits,
the rows and the untuned models of 100 trees are those of ``rules_tables.py``. Nothing is set per table: every method
runs at its defaults, each with ``--minutes`` (10) for one model.

**Part 1, the whole model as one list.** LightGBM, XGBoost and CatBoost. parleml-mli's all-class list, RuleCOSI+'s list,
and a decision tree fitted to the model's scores on the same rows, each leaf a rule. The tree is the smallest one with
at least as many conditions as parleml-mli's list. A second tree, with as many splits as that list has conditions, is
the tree as somebody would read it from a picture.

**Part 2, rules about one class.** scikit-learn's gradient boosting and random forest, the models TE2Rules reads:
parleml-mli's sequential list, made both ways it offers, beside TE2Rules. *Best balance* looks for the list that finds
much of the class and is often right; *sharpest* starts with the most precise rule. And on the three boosters the same
two lists beside RIPPER, which learns its rules from the labels and is never shown a model. A sequential list holds
only rules confirmed on held-out rows, so it can come out without a rule; the report counts those.

**Part 3, who reads the model at all.** Small models (30 trees of depth 3) trained on the tables' own category columns,
and on numbers with some missing: on how many does each library give a list? ``rules_spectrum.py`` goes further there,
with full-size models and the measures of the lists, and to more model families, shapes of tree and rarer classes.

**Part 4, labels that mean nothing.** LightGBM trained on each table with the labels in random order: how many of
parleml-mli's lists still show a rule? Here the all-class list is handed the test rows too. Given held-out rows it
tests itself on them and comes out empty when it ranks the class no better than chance. In part 1 it is not given them,
because there they measure it.

**The measures** (``rule_reading.py`` defines each, one function for every method), on test rows no method saw:

- *rules* and *conditions*; everything a rule says about one column is one condition, so a range counts once, and
  "otherwise" is not counted;
- *removable*: the share of conditions that can each be dropped for less than 0.1 points of agreement with the model
  (one row in a thousand); the report adds the share that can go all at once for less than one point;
- *removable, score kept*: the share of conditions that can each be dropped with neither that loss of agreement nor a
  loss of more than 0.001 in the share of the model's score the list's groups explain. A condition that only parts the
  rows the model is sure of from those it is less sure of is removable by the first measure and not by this one;
- *agreement*: the share of rows on which the list gives the model's decision, and *kappa*, the same beyond chance. The
  model is read at two cuts of its score. *The naming threshold* is the score from which parleml-mli's list names the
  class: one half when half of the rows are of the class and lower for a rarer one (``list.groups.bar``). *One half* is
  the model's own ``predict``. A list is read as it was given at the cut it was made for: parleml-mli's and the tree at
  the naming threshold, RuleCOSI+ at one half. At the other cut its rules stay and their classes are named again, by
  the model's mean score on the training rows each rule decides;
- *F1* against the labels, for information, and the time the list took: on the clock (*seconds*) and of the processor,
  all threads together (*processor_seconds*).

**The limit** is ten minutes of processor time for a list, the same for every library. It does not count the time a busy
machine gives to other programs. A busy processor is also a slower one, so a list near the limit can still finish on
one day and not on another; both times are recorded.

parleml-mli's sequential list judges its rules on half of the held-out rows (the choosing rows). Every other list here,
the all-class one included, gets those rows as further training rows, so no method has fewer labels.

A relaunch goes on where the last run stopped. RuleCOSI+ and TE2Rules take hours, so ``--peers`` runs those two on the
first split unless ``--splits`` names others; a comparison is always made on the models both methods gave a list for.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import platform
import re
import sys
import tempfile
import threading
import time
import warnings
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import rule_reading as reading
import rules_tables as tables
import tabarena
from recording import installed, require_release

HERE = Path(__file__).resolve().parent
SPLITS = (0, 1, 2)
#: The models of each part.
BOOSTERS = ("lightgbm", "xgboost", "catboost")
TE2RULES_READS = ("gradient_boosting", "random_forest")
FAMILIES = (*BOOSTERS, *TE2RULES_READS)
#: The smallest leaf of a tree, in training rows; a rule of the all-class list decides at least as many.
LEAF_ROWS = 30
#: The tolerances of a removable condition: tried alone, and all together.
ALONE, TOGETHER = 0.001, 0.01
#: The share of the model's score that may be lost in the second measure.
SCORE = 0.001
OURS, TREE, PICTURE = "parleml-mli all-class", "tree", "tree, same splits"
SEQUENTIAL, SHARPEST = "parleml-mli sequential, best balance", "parleml-mli sequential, sharpest"
INDEPENDENT = "parleml-mli independent"
#: parleml-mli's lists: the options of ``RulesConfig`` that name each. Nothing else is set.
METHODS = {OURS: {"method": "all_class"}, SEQUENTIAL: {"method": "sequential", "objective": "balance"},
           SHARPEST: {"method": "sequential", "objective": "sharpest"}, INDEPENDENT: {"method": "independent"}}
ONE_CLASS = (SEQUENTIAL, SHARPEST, "TE2Rules")
RECORDED = ("parleml-mli", "rulecosi", "te2rules", "wittgenstein", "lightgbm", "xgboost", "catboost", "scikit-learn",
            "numpy", "pandas")
#: The name of each measure in the tables.
SHOWN = {"rules": "rules", "conditions": "conditions", "removable": "removable",
         "removable_score_kept": "removable, score kept",
         "removable_together": "all at once",
         "agreement_threshold": "agreement, naming threshold", "kappa_threshold": "kappa",
         "agreement_half": "agreement, one half", "kappa_half": "kappa", "found": "found", "precision": "precision",
         "f1": "F1", "seconds": "seconds",
         "holds_up": "hold up", "does_not_hold_up": "do not hold up", "too_few_rows": "too few rows",
         "f1_model": "the model's F1", "ideas": "ideas", "lift": "lift"}


def _hist(threads: int) -> Any:
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(random_state=tables.SEED)


def _extra(threads: int) -> Any:
    from sklearn.ensemble import ExtraTreesClassifier

    return ExtraTreesClassifier(100, min_samples_leaf=5, n_jobs=threads, random_state=tables.SEED)


def _bagging(threads: int) -> Any:
    from sklearn.ensemble import BaggingClassifier
    from sklearn.tree import DecisionTreeClassifier

    return BaggingClassifier(DecisionTreeClassifier(min_samples_leaf=5), 30, n_jobs=threads, random_state=tables.SEED)


def _adaboost(threads: int) -> Any:
    from sklearn.ensemble import AdaBoostClassifier
    from sklearn.tree import DecisionTreeClassifier

    return AdaBoostClassifier(DecisionTreeClassifier(max_depth=3), n_estimators=50, random_state=tables.SEED)


def _tree(threads: int) -> Any:
    from sklearn.tree import DecisionTreeClassifier

    return DecisionTreeClassifier(min_samples_leaf=20, random_state=tables.SEED)


#: scikit-learn's other tree models, for ``rules_spectrum.py``: the name in the tables and how each is built.
MORE_FAMILIES: dict[str, tuple[str, Callable[[int], Any]]] = {
    "hist_gradient_boosting": ("Histogram gradient boosting (scikit-learn)", _hist),
    "extra_trees": ("Extra trees (scikit-learn)", _extra), "bagging": ("Bagged trees (scikit-learn)", _bagging),
    "adaboost": ("AdaBoost (scikit-learn)", _adaboost), "decision_tree": ("One decision tree (scikit-learn)", _tree)}
#: The depth of the two shapes beside the default one.
DEPTHS = {"shallow": 3, "deep": 10}


def family_label(family: str) -> str:
    return MORE_FAMILIES[family][0] if family in MORE_FAMILIES else tables.FAMILIES[family].label


@dataclass(frozen=True)
class Unit:
    """One model of one split of one table."""

    table: str
    split: int
    family: str
    form: str = "one-hot"
    shape: str = "default"

    @property
    def key(self) -> str:
        return "__".join((self.table, f"split{self.split}", self.family, self.form, self.shape))


# ---- the lists ---------------------------------------------------------------------------------------------------

def _bound(antecedent: Any) -> list[Any]:
    """One of parleml-mli's conditions as a bound of ``rule_reading.py``; None stands for a missing category. The values
    of a category set are sorted, so that a list is written the same way every time."""
    op = str(antecedent.op.value)
    if antecedent.value_set is not None:
        return [antecedent.feature, op.lower().replace("_", " "),
                [None if pd.isna(value) else value for value in sorted(antecedent.value_set, key=str)]]
    return [antecedent.feature, op, float(antecedent.value), *([True] if antecedent.missing_fires else [])]


def our_list(options: dict[str, str], model: Any, table: tables.Table, form: str) -> dict[str, Any]:
    """parleml-mli's list of the model that ``options`` name (:data:`METHODS`), with no other setting changed."""
    from parleml_mli.config import RulesConfig
    from parleml_mli.rules import extract_rules

    asked: dict[str, Any] = {"model": model, "config": RulesConfig(**options), "positive_class": 1,
                             "random_state": tables.SEED}
    if options["method"] == "all_class":
        given = table.given()
        if table.name.endswith("@shuffled"):          # the rows the list tests itself on
            asked |= {"X_test": table.test[form], "y_test": table.y_test}
        X, found = given.train[form], extract_rules(X=given.train[form], y=given.y_train, **asked)
    else:
        held, y_held, chooses = tables.held_rows(table.choose[form], table.y_choose, table.test[form], table.y_test)
        X, found = table.train[form], extract_rules(X=table.train[form], y=table.y_train, X_test=held, y_test=y_held,
                                                    chooses=chooses, **asked)
    rules = [rule for rule in found.rules if rule.antecedents]
    last = [int(rule.predicted_class) for rule in found.rules if not rule.antecedents]
    listed = {"rules": [{"when": [_bound(a) for a in rule.antecedents],
                         "then": int(rule.predicted_class)} for rule in rules], "otherwise": last[0] if last else 0,
              "stopped": found.budget_stop}
    if options["method"] == "independent":           # read idea by idea, the best rule of each
        for written, rule in zip(listed["rules"], rules, strict=True):
            written["idea"] = rule.idea.number if rule.idea else None
    if options["method"] == "all_class" and found.groups is not None:
        listed["threshold"] = float(found.groups.bar)
        # The list as the library writes it for a database. BigQuery's numbers need no exponent, so they read plainly.
        listed["sql"] = str(found.to_sql("cases", dialect="bigquery"))
    rows = X[list(found.feature_names)].to_numpy()
    listed["rows_read_differently"] = int(sum(
        (reading._all([reading._holds([bound], X) for bound in written["when"]], len(X)) != rule.evaluate(rows)).sum()
        for rule, written in zip(rules, listed["rules"], strict=True)))
    return listed


def rulecosi_list(model: Any, table: tables.Table, form: str) -> dict[str, Any]:
    """RuleCOSI+'s list of the model, called as in ``rule_libraries.py``."""
    from rulecosi import RuleCOSIClassifier

    given = table.given()
    X = given.train[form]
    found = RuleCOSIClassifier(base_ensemble=model, metric="f1", column_names=X.columns, random_state=tables.SEED)
    found.fit(X.to_numpy(), given.y_train)
    signs = {"gt": ">", "ge": ">=", "lt": "<", "le": "<=", "eq": "=="}
    rules, otherwise = [], 0
    for rule in found.simplified_ruleset_.rules:
        says = int(np.ravel(rule.y)[0])
        if rule.A:
            rules.append({"when": [[str(X.columns[int(c.att_index)]), signs[c.op.__name__], float(c.value)]
                                   for _, c in sorted(rule.A, key=lambda pair: str(pair[1]))], "then": says})
        else:
            otherwise = says
    listed = {"rules": rules, "otherwise": otherwise}
    if form == "one-hot":
        said = np.ravel(found.predict(X.to_numpy())).astype(int) == 1
        listed["rows_read_differently"] = int((reading.decide(listed, X) != said).sum())
    return listed


def query_bounds(text: str) -> list[list[Any]]:
    """A TE2Rules rule, a pandas query such as ``a <= 3.5 & b > 1``, as bounds."""
    bounds = []
    for part in text.split("&"):
        found = re.fullmatch(r"\s*\(?\s*(\w+)\s*(<=|>=|<|>)\s*([-+.\deE]+)\s*\)?\s*", part)
        if not found:
            raise ValueError(f"cannot read the condition {part!r}")
        bounds.append([found[1], found[2], float(found[3])])
    return bounds


def te2rules_list(model: Any, table: tables.Table, form: str) -> dict[str, Any]:
    """TE2Rules' rules for the class, mined against the model's own decisions, as in ``rule_libraries.py``."""
    from te2rules.explainer import ModelExplainer

    X = table.given().train[form]
    explainer = ModelExplainer(model, feature_names=[str(c) for c in X.columns])
    texts = explainer.explain(X.to_numpy(), np.asarray(model.predict(X)).astype(int))
    listed = {"rules": [{"when": query_bounds(str(text)), "then": 1} for text in texts], "otherwise": 0}
    if form == "one-hot":
        said = np.ravel(explainer.predict(X.to_numpy())).astype(int) == 1
        listed["rows_read_differently"] = int((reading.decide(listed, X) != said).sum())
    return listed


def ripper_numbers(model: Any, table: tables.Table, form: str) -> dict[str, Any]:
    """RIPPER on the labels, as in ``rule_libraries.py``. It cuts every number into bins and its conditions name the
    bins, so what is kept is its own count of rules and conditions and its own decisions on the test rows."""
    import rule_libraries

    given = table.given()
    read = rule_libraries.ripper_rules(None, given.train[form], given.y_train, given.test[form],
                                       seed=tables.SEED).model
    if read is None:
        raise ValueError("RIPPER gave no list")
    return {"measured": {"rules": read.rules - 1, "conditions": read.conditions,
                         **reading.class_numbers(np.asarray(read.decides_test) == 1, given.y_test)},
            "texts": read.texts}


def tree_of(X: pd.DataFrame, scores: np.ndarray, threshold: float, leaves: int) -> dict[str, Any]:
    """A best-first tree of ``leaves`` leaves fitted to the model's scores, each leaf a rule; a leaf names the class
    when the mean score of its rows reaches ``threshold``."""
    from sklearn.tree import DecisionTreeRegressor

    tree = DecisionTreeRegressor(max_leaf_nodes=leaves, min_samples_leaf=LEAF_ROWS, random_state=tables.SEED)
    at = tree.fit(X, scores).tree_
    rules: list[dict[str, Any]] = []

    def walk(node: int, when: list[list[Any]]) -> None:
        if at.children_left[node] < 0:
            rules.append({"when": when, "then": int(at.value[node].ravel()[0] >= threshold)})
            return
        column, cut = str(X.columns[at.feature[node]]), float(at.threshold[node])
        walk(at.children_left[node], [*when, [column, "<=", cut]])
        walk(at.children_right[node], [*when, [column, ">", cut]])

    walk(0, [])
    if len(rules) == 1:                               # no split: one answer for every row
        return {"rules": [], "otherwise": rules[0]["then"], "splits": 0}
    return {"rules": rules, "otherwise": 0, "splits": len(rules) - 1}


def tree_list(X: pd.DataFrame, scores: np.ndarray, threshold: float, conditions: int) -> dict[str, Any]:
    """The smallest such tree with at least ``conditions`` conditions to read, or the largest one there is."""
    held = tree_of(X, scores, threshold, 2)
    while reading.conditions(held) < conditions:
        larger = tree_of(X, scores, threshold, held["splits"] + 2)
        if larger["splits"] == held["splits"]:
            break
        held = larger
    return held


# ---- one method on one model, within its minutes -----------------------------------------------------------------

LISTS: dict[str, Callable[..., dict[str, Any]]] = {"RuleCOSI+": rulecosi_list, "TE2Rules": te2rules_list,
                                                   "RIPPER": ripper_numbers}


BACKSTOP = 4                                          # times the limit, on the clock: for a method that waits or sleeps


def unfinished(minutes: float, kind: str = "processor ") -> str:
    return f"did not finish in {minutes:g} {kind}minutes"


def stop_after(minutes: float, link: Any, answering: threading.Lock, look: float = 0.5) -> None:
    """Starts a watch over this process: once it has used ``minutes`` of processor time from now on, in all its threads
    together, it says so through ``link`` and ends. ``answering`` is held by whoever answers, so there is one answer."""
    begun, clock = time.process_time(), time.perf_counter()

    def watch() -> None:
        while (used := time.process_time() - begun) <= minutes * 60:
            time.sleep(look)
        answering.acquire()                           # never released: the process ends here
        link.send({"outcome": unfinished(minutes), "seconds": round(time.perf_counter() - clock, 2),
                   "processor_seconds": round(used, 2)})
        os._exit(0)

    threading.Thread(target=watch, daemon=True).start()


def _work(method: str, model_path: str | None, table: tables.Table, form: str, link: Any, minutes: float) -> None:
    warnings.filterwarnings("ignore")
    answering = threading.Lock()
    try:
        import joblib

        model = joblib.load(model_path) if model_path else None
        if method in LISTS:                           # the imports are not part of a method's seconds
            __import__({"RuleCOSI+": "rulecosi", "TE2Rules": "te2rules.explainer", "RIPPER": "rule_libraries"}[method])
        else:
            __import__("parleml_mli.rules")
        stop_after(minutes, link, answering)
        started, used = time.perf_counter(), time.process_time()
        found = LISTS[method](model, table, form) if method in LISTS else our_list(METHODS[method], model, table, form)
        answer = {"outcome": "ok", "seconds": round(time.perf_counter() - started, 2),
                  "processor_seconds": round(time.process_time() - used, 2), **found}
    except Exception as exc:                          # noqa: BLE001 - recorded as the method's own answer
        said = str(exc).strip().splitlines()
        answer = {"outcome": f"{type(exc).__name__}: {said[0][:200] if said else ''}"}
    with answering:
        link.send(answer)


def within(minutes: float, method: str, model_path: Path | None, table: tables.Table, form: str) -> dict[str, Any]:
    """The answer of ``method`` for the saved model, from a process of its own that ends itself after ``minutes``
    of processor time and is ended after ``BACKSTOP`` times as many on the clock."""
    fresh = multiprocessing.get_context("spawn")
    here, there = fresh.Pipe(duplex=False)
    worker = fresh.Process(target=_work, args=(method, str(model_path) if model_path else None, table, form, there,
                                                minutes))
    worker.start()
    there.close()
    try:
        return here.recv() if here.poll(BACKSTOP * minutes * 60) else {"outcome": unfinished(BACKSTOP * minutes, "")}
    except EOFError:
        return {"outcome": "the method's process ended without a result"}
    finally:
        if worker.is_alive():
            worker.join(5)
            worker.terminate()
        worker.join()
        here.close()


# ---- the run -----------------------------------------------------------------------------------------------------

class Results:
    """The folder of a run: a model and its scores per unit, and a file per list."""

    def __init__(self, out: Path) -> None:
        self.out = out
        for part in ("models", "lists"):
            (out / part).mkdir(parents=True, exist_ok=True)

    def model(self, unit: Unit) -> Path:
        return self.out / "models" / f"{unit.key}.joblib"

    def scores(self, unit: Unit) -> Path:
        return self.out / "models" / f"{unit.key}.npz"

    def path(self, unit: Unit, method: str) -> Path:
        return self.out / "lists" / f"{unit.key}__{re.sub(r'[^a-z0-9]+', '-', method.lower()).strip('-')}.json"

    def read(self, unit: Unit, method: str) -> dict[str, Any] | None:
        path = self.path(unit, method)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def write(self, unit: Unit, method: str, listed: dict[str, Any]) -> None:
        path, record = self.path(unit, method), {"table": unit.table, "split": unit.split, "family": unit.family,
                                                 "form": unit.form, "shape": unit.shape, "method": method,
                                                 **listed}
        path.with_suffix(".part").write_text(json.dumps(record), encoding="utf-8")
        path.with_suffix(".part").replace(path)
        print(f"{unit.key} {method}: {listed['outcome']}, {listed.get('seconds', '–')} s, "
              f"{len(listed['rules']) if 'rules' in listed else '–'} rules", flush=True)


def build(unit: Unit, categorical: Sequence[str], threads: int) -> Any:
    """The unit's model, untrained. ``default`` and ``small`` (30 trees of depth 3) are those of ``rules_tables.py``;
    ``shallow`` and ``deep`` are the default model at depth 3 and at depth 10 (LightGBM with 255 leaves)."""
    if unit.family in MORE_FAMILIES:
        return MORE_FAMILIES[unit.family][1](threads)
    model = tables.FAMILIES[unit.family].build(categorical, threads, tables.SEED, unit.shape == "small")
    if unit.shape in DEPTHS:
        name = "depth" if unit.family == "catboost" else "max_depth"
        leaves = {"num_leaves": min(2 ** DEPTHS[unit.shape], 255)} if unit.family == "lightgbm" else {}
        model.set_params(**{name: DEPTHS[unit.shape]}, **leaves)
    return model


def fit(results: Results, unit: Unit, table: tables.Table, threads: int) -> None:
    """The unit's model, trained on the training rows alone, and its scores and decisions."""
    import joblib

    if results.model(unit).exists() and results.scores(unit).exists():
        return
    X = table.train[unit.form]
    model = build(unit, table.categorical if unit.form == "columns" else [], threads).fit(X, table.y_train)
    joblib.dump(model, results.model(unit))
    X_given, X_test = table.given().train[unit.form], table.test[unit.form]
    np.savez_compressed(results.scores(unit), given=model.predict_proba(X_given)[:, 1],
                        test=model.predict_proba(X_test)[:, 1],
                        test_decides=np.ravel(model.predict(X_test)).astype(int) == 1)


def asks(table: tables.Table) -> list[str]:
    """The forms of part 3 this table asks something with: ``columns`` when it has a category column, ``missing`` when
    that form has a missing number."""
    return [form for form, does in (("columns", bool(table.categorical)),
                                    ("missing", bool(table.train["missing"].isna().any(axis=None)))) if does]


def run_ours(results: Results, unit: Unit, table: tables.Table, minutes: float, threads: int,
             methods: Sequence[str]) -> None:
    fit(results, unit, table, threads)
    for method in methods:
        if results.read(unit, method) is None:
            results.write(unit, method, within(minutes, method, results.model(unit), table, unit.form))
    if unit.form != "one-hot" or OURS not in methods or results.read(unit, PICTURE) is not None:
        return
    ours = results.read(unit, OURS)
    if not ours or not ours.get("rules") or "threshold" not in ours:
        return
    X, scores = table.given().train[unit.form], np.load(results.scores(unit))["given"]
    size = reading.conditions(ours)
    for method, make in ((TREE, lambda: tree_list(X, scores, ours["threshold"], size)),
                         (PICTURE, lambda: tree_of(X, scores, ours["threshold"], size + 1))):
        started, used = time.perf_counter(), time.process_time()
        listed = make()
        results.write(unit, method, {"outcome": "ok", "seconds": round(time.perf_counter() - started, 2),
                                     "processor_seconds": round(time.process_time() - used, 2), **listed})


def run_peers(results: Results, unit: Unit, table: tables.Table, minutes: float, methods: Sequence[str]) -> None:
    """Those of RuleCOSI+ and TE2Rules named in ``methods`` on the unit's saved model."""
    if not results.model(unit).exists():
        print(f"{unit.key}: no saved model yet (run the first step)", flush=True)
        return
    for method in methods:
        if results.read(unit, method) is None:
            results.write(unit, method, within(minutes, method, results.model(unit), table, unit.form))


# ---- the report --------------------------------------------------------------------------------------------------

def took(listed: dict[str, Any]) -> dict[str, float]:
    return {key: listed.get(key, float("nan")) for key in ("seconds", "processor_seconds")}


def made_from(listed: dict[str, Any], table: tables.Table) -> tuple[pd.DataFrame, np.ndarray]:
    """The rows a list was made from: the training rows for parleml-mli's lists about one class, which the choosing
    rows then test, and the training and the choosing rows for every other list."""
    rows = table if listed["method"] in (SEQUENTIAL, SHARPEST, INDEPENDENT) else table.given()
    return rows.train[listed["form"]], rows.y_train


def verdicts(listed: dict[str, Any], table: tables.Table) -> list[str]:
    """The verdict on each rule of the list on the test rows (``rule_reading.verdicts``)."""
    return reading.verdicts(listed, *made_from(listed, table), table.test[listed["form"]], table.y_test,
                            side_by_side=listed["method"] == INDEPENDENT)


def measure(listed: dict[str, Any], X_given: pd.DataFrame, X_test: pd.DataFrame, y_test: np.ndarray,
            scores: Any, threshold: float, said: Sequence[str]) -> dict[str, float]:
    """Every measure of one list (the module's text); ``said`` is the verdict on each of its rules."""
    if "measured" in listed:
        return {**listed["measured"], **took(listed)}
    if listed["method"] == INDEPENDENT:
        return {"rules": len(listed["rules"]), "conditions": reading.conditions(listed), **took(listed),
                "rows_read_differently": listed.get("rows_read_differently", 0),
                "ideas": len({rule["idea"] for rule in listed["rules"]}),
                **reading.shares(said), **(found := reading.alone(listed, X_test, y_test)),
                "lift": found["precision"] / float(np.mean(y_test == 1))}
    out = {"rules": len(listed["rules"]), "conditions": reading.conditions(listed), **took(listed),
           "rows_read_differently": listed.get("rows_read_differently", 0),
           **reading.shares(said),
           "f1_model": reading.class_numbers(scores["test"] >= threshold, y_test)["f1"]}
    given = reading.decide(listed, X_test)
    out.update(reading.class_numbers(given, y_test))
    one_class = listed["method"] in ONE_CLASS
    made_for = 0.5 if listed["method"] == "RuleCOSI+" else threshold
    for name, cut, model in (("threshold", threshold, scores["test"] >= threshold),
                             ("half", 0.5, scores["test_decides"])):
        as_read = listed if one_class or cut == made_for else reading.named_at(listed, cut, X_given, scores["given"])
        said = reading.decide(as_read, X_test)
        out[f"agreement_{name}"], out[f"kappa_{name}"] = reading.agreement(said, model), reading.kappa(said, model)
        out[f"agreement_{name}_as_given"] = reading.agreement(given, model)
        for tolerance, label in ((0.0, "at_zero"), (ALONE, "alone"), (TOGETHER, "at_one_point")):
            # At a tolerance of 0 a condition may cost nothing at all.
            out[f"removable_{name}_{label}"] = reading.removable(as_read, X_test, model, tolerance or 1e-9)
        out[f"removable_{name}_together"] = reading.removable_together(as_read, X_test, model, TOGETHER)
        if name == "threshold":
            out["f1_threshold"] = reading.class_numbers(said, y_test)["f1"]
    cut = "half" if one_class else "threshold"
    of_model = scores["test_decides"] if one_class else scores["test"] >= threshold
    out["explained"] = reading.explained(listed, X_given, scores["given"], X_test, scores["test"])
    out["removable_score_kept"] = reading.removable_keeping_score(
        listed if one_class or made_for == threshold else reading.named_at(listed, threshold, X_given, scores["given"]),
        X_given, scores["given"], X_test, scores["test"], of_model, ALONE, SCORE)
    out["removable"], out["removable_together"] = out[f"removable_{cut}_alone"], out[f"removable_{cut}_together"]
    if not one_class:
        out["f1"] = out["f1_threshold"]
    return out


def load(entries: dict[str, Any], name: str, split: int, cache: Path) -> tables.Table:
    """A split of a table of the suite. ``name@0.01`` is the table with rows of the class taken out at random, in the
    training, the choosing and the test rows alike, until the class is that share of each. ``name@shuffled`` is the
    table with the labels of each of the three in random order."""
    name, _, share = name.partition("@")
    table = tables.load(entries[name], split, cache)
    if not share:
        return table
    if share == "shuffled":
        return replace(tables.checked(table, "noise"), name=f"{name}@{share}")
    rng, parts = np.random.default_rng(tables.SEED), {}
    for part, y in (("train", table.y_train), ("choose", table.y_choose), ("test", table.y_test)):
        of_class = np.flatnonzero(y == 1)
        keep = round(float(share) / (1 - float(share)) * int((y == 0).sum()))
        rows = np.sort(np.concatenate([np.flatnonzero(y == 0), rng.choice(of_class, keep, replace=False)]))
        parts[part] = {form: X.iloc[rows].reset_index(drop=True) for form, X in getattr(table, part).items()}
        parts[f"y_{part}"] = y[rows]
    return replace(table, name=f"{name}@{share}", **parts)


def measured(results: Results, entries: dict[str, Any], cache: Path) -> pd.DataFrame:
    """The measures of every list in the folder, a row per list; written to ``measures.csv``."""
    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((results.out / "lists").glob("*.json"))]
    rows = []
    for name, split in sorted({(r["table"], r["split"]) for r in records}):
        here = [r for r in records if (r["table"], r["split"]) == (name, split)]
        table = load(entries, name, split, cache)
        given, splits = table.given(), {}
        # The naming threshold follows the class share of the rows alone, so it is one number per split.
        threshold = next((r["threshold"] for r in here if r.get("threshold")), None)
        for listed in here:
            about = {key: listed[key] for key in ("table", "split", "family", "form", "shape", "method", "outcome")}
            about |= {"class_share": float(np.mean(table.y_test)), "rows_test": len(table.y_test)}
            if listed["outcome"] == "ok" and ("measured" in listed or threshold is not None):
                unit = Unit(*(listed[k] for k in ("table", "split", "family", "form", "shape")))
                path = results.scores(unit)
                form = listed["form"]
                about |= measure(listed, given.train[form], table.test[form], table.y_test,
                                 np.load(path) if path.exists() else None, threshold or 0.5,
                                 verdicts(listed, table) if "rules" in listed else [])
                if listed["method"] in METHODS and unit.family in BOOSTERS and unit.form == "one-hot":
                    import joblib

                    if unit not in splits:
                        splits[unit] = splits_of(joblib.load(results.model(unit)), unit.family)
                    about["cuts_of_model"], about["cuts"] = cuts_of_model(listed, splits[unit])
            rows.append(about)
    frame = pd.DataFrame(rows)
    frame.to_csv(results.out / "measures.csv", index=False)
    return frame


def _written(key: str, value: float) -> str:
    if pd.isna(value):
        return "–"
    if key.startswith(("removable", "agreement", "found", "precision", *reading.VERDICTS)):
        return f"{100 * value:.0f}%" if key.startswith(("removable", *reading.VERDICTS)) else f"{100 * value:.1f}%"
    return f"{value:.1f}" if key in ("rules", "conditions", "seconds", "ideas", "lift") else f"{value:.3f}"


def _markdown(frame: pd.DataFrame, columns: Sequence[str], first: str) -> str:
    lines = [f"| {first} | " + " | ".join(SHOWN[c] for c in columns) + " |", "|---" * (len(columns) + 1) + "|"]
    lines += [f"| {name} | " + " | ".join(_written(c, row[c]) for c in columns) + " |"
              for name, row in frame.iterrows()]
    return "\n".join(lines)


def by_table(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """One number per table and method (the mean over its models and splits)."""
    return frame.groupby(["table", "method"])[list(columns)].mean()


def together(frame: pd.DataFrame, methods: Sequence[str]) -> pd.DataFrame:
    """The rows of ``methods`` on the models every one of them gave a list for."""
    gave = frame[(frame["outcome"] == "ok") & frame["method"].isin(methods) & frame["rules"].notna()]
    count = gave.groupby(["table", "split", "family"])["method"].transform("nunique")
    return gave[count == len(methods)]


def comparison(frame: pd.DataFrame, methods: Sequence[str], columns: Sequence[str], verdicts: dict[str, float]
               ) -> dict[str, Any] | None:
    """The first of ``methods`` beside the others on the models all of them gave a list for: ``models``, ``tables``,
    ``empty`` (lists without a rule, by method), ``means`` over tables, and ``counts``: per other method and measure of
    ``verdicts``, on how many tables the first is higher, level (within the margin) and lower."""
    both = together(frame, methods)
    if both.empty:
        return None
    per_table, counts = by_table(both, columns), {}
    for other in methods[1:]:
        for key, margin in verdicts.items():
            gap = per_table[key].unstack("method")
            gap = (gap[methods[0]] - gap[other]).dropna()
            counts[other, key] = int((gap > margin).sum()), int((gap.abs() <= margin).sum()), int((gap < -margin).sum())
    return {"models": both.groupby(["table", "split", "family"]).ngroups, "tables": both["table"].nunique(),
            "empty": both[both["rules"] == 0].groupby("method", sort=False).size().to_dict(),
            "means": per_table.groupby("method").mean().loc[list(methods)], "counts": counts}


def compared(frame: pd.DataFrame, methods: Sequence[str], columns: Sequence[str], verdicts: dict[str, float]) -> str:
    """:func:`comparison` as text."""
    found = comparison(frame, methods, columns, verdicts)
    if found is None:
        return "No model has a list from every one of these methods yet.\n"
    without = f" Lists without a rule: {', '.join(f'{m} {n}' for m, n in found['empty'].items())}." if found["empty"] \
        else ""
    out = [f"{found['models']} models on {found['tables']} tables; the mean over tables.{without}\n",
           _markdown(found["means"], columns, "list"), ""]
    for other in methods[1:]:
        said = [f"{SHOWN[key]} higher on {found['counts'][other, key][0]}, level on {found['counts'][other, key][1]}, "
                f"lower on {found['counts'][other, key][2]}" for key in verdicts]
        out.append(f"- {methods[0]} against {other}, tables: " + "; ".join(said) + ".")
    return "\n".join(out) + "\n"


def report(results: Results, frame: pd.DataFrame) -> str:
    """The tables, as Markdown; written to ``report.md``."""
    columns = ["rules", "conditions", "removable", "removable_score_kept",
               "removable_together", "agreement_threshold", "kappa_threshold",
               "agreement_half", "kappa_half", "f1", "seconds"]
    near = {"agreement_threshold": 0.005, "agreement_half": 0.005, "kappa_threshold": 0.02, "kappa_half": 0.02}
    # The folder may also hold the models of rules_spectrum.py.
    frame = frame[(frame["form"] == "one-hot") & (frame["shape"] == "default") & ~frame["table"].str.contains("@")]
    boosters = frame[frame["family"].isin(BOOSTERS)]
    out = ["# Rules side by side", "", "Every number is defined in `rules_side_by_side.py`. Level: agreement within "
           "half a point, kappa within 0.02.", "", "## The whole model as one list", ""]
    out += [compared(boosters, (OURS, TREE, PICTURE), columns, near), "The same with RuleCOSI+, on the models it "
            "finished.", "", compared(boosters, (OURS, TREE, "RuleCOSI+"), columns, near)]
    three = together(boosters, (OURS, TREE, "RuleCOSI+"))
    three = three if len(three) else together(boosters, (OURS, TREE))
    short = ["rules", "conditions", "removable", "removable_score_kept", "agreement_threshold", "agreement_half", "f1"]
    per_table = by_table(three, short).reset_index()
    per_table.index = pd.Index(per_table["table"] + ", " + per_table["method"])
    out += ["By table:", "", _markdown(per_table, short, "table, list"), ""]
    out += ["## Rules about one class", "", "scikit-learn's gradient boosting and random forest. Removable and "
            "agreement are against the model's own decision. TE2Rules is built to reproduce the model's positive "
            "decisions, parleml-mli's sequential list to describe the class in few rules.", ""]
    one = ["rules", "conditions", "removable", "removable_score_kept",
           "agreement_half", "kappa_half", "found", "precision", "f1", "seconds"]
    out += [compared(frame[frame["family"].isin(TE2RULES_READS)], (method, "TE2Rules"), one, {
        "agreement_half": 0.005, "f1": 0.01}) for method in (SEQUENTIAL, SHARPEST)]
    # RIPPER reads no model, so its one list of a split stands beside the sequential list of each booster.
    ripper = frame[frame["method"] == "RIPPER"]
    beside = pd.concat([boosters[boosters["method"].isin((SEQUENTIAL, SHARPEST))],
                        *(ripper.assign(family=family) for family in BOOSTERS)], ignore_index=True)
    out += ["The three boosters, beside RIPPER (from the labels, without a model).", "",
            *(compared(beside, (method, "RIPPER"), ["rules", "conditions", "found", "precision", "f1", "seconds"],
                       {"f1": 0.01, "precision": 0.01, "found": 0.01}) for method in (SEQUENTIAL, SHARPEST))]
    out += ["## Who gives a list", "", gave_a_list(results)]
    own = boosters[boosters["method"].isin(METHODS) & boosters["cuts"].notna()]
    out += ["## Are the cuts the model's own?", "", f"{int(own['cuts_of_model'].sum())} of {int(own['cuts'].sum())} "
            "bounds in parleml-mli's lists of the boosters are cuts the model makes on that column.", ""]
    out += ["## Labels in random order", "", on_shuffled_labels(results)]
    text = "\n".join(out)
    (results.out / "report.md").write_text(text, encoding="utf-8")
    return text


def on_shuffled_labels(results: Results) -> str:
    """Per list of parleml-mli, on how many models of shuffled labels it shows a rule."""
    said = []
    for method in METHODS:
        here = [json.loads(path.read_text(encoding="utf-8")) for path in (results.out / "lists").glob("*@shuffled__*")]
        gave = [len(one["rules"]) for one in here if one["method"] == method and one["outcome"] == "ok"]
        if gave:
            said.append(f"- {method}: a rule in {sum(n > 0 for n in gave)} of {len(gave)} lists, {sum(gave)} rules")
    return "\n".join(said or ["Not run."]) + "\n"


def answers(results: Results) -> dict[tuple[str, str, str], Counter[str]]:
    """Per form, method and family, what the method answered on its models: ``ok``, or its own message."""
    asked: dict[tuple[str, str, str], Counter[str]] = {}
    for path in sorted((results.out / "lists").glob("*.json")):
        one = json.loads(path.read_text(encoding="utf-8"))
        if one["method"] in (TREE, PICTURE, INDEPENDENT, "RIPPER") or one["family"] not in FAMILIES or \
                one["shape"] != ("default" if one["form"] == "one-hot" else "small") or "@" in one["table"]:
            continue
        # A message's own numbers and quoted values differ from table to table; the kind of message is counted.
        said = re.sub(r"'\[?[-\d.E]+\]?'", "'<number>'", one["outcome"])
        if said == "ok" and not one["rules"]:
            said = "a list without a rule"
        if said.startswith("ValueError: could not convert string to float") and "<number>" not in said:
            said = "ValueError: could not convert string to float: '<category>'"
        asked.setdefault((one["form"], one["method"], one["family"]), Counter())[said] += 1
    return asked


def gave_a_list(results: Results) -> str:
    """Per method, form and family: on how many models it gave a list, and what it said on the others."""
    names = {"one-hot": "numbers only, 100 trees", "columns": "category columns, 30 small trees",
             "missing": "missing numbers, 30 small trees"}
    lines = ["| trained on | method | model | gave a list | otherwise |", "|---|---|---|---|---|"]
    for (form, method, family), said in answers(results).items():
        rest = "; ".join(f"{text} ({n})" for text, n in said.most_common() if text != "ok")
        lines.append(f"| {names[form]} | {method} | {family_label(family)} | {said['ok']} of "
                     f"{sum(said.values())} | {rest.replace('|', '/')} |")
    return "\n".join(lines) + "\n"


def splits_of(model: Any, family: str) -> dict[str, np.ndarray]:
    """Every cut a booster trained on numbers makes, by column."""
    if family == "catboost":
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.json"
            model.save_model(str(path), format="json")
            said = json.loads(path.read_text(encoding="utf-8"))
        names = {f["feature_index"]: model.feature_names_[f["flat_feature_index"]]
                 for f in said["features_info"]["float_features"]}
        pairs = [(names[split["float_feature_index"]], split["border"]) for tree in said["oblivious_trees"]
                 for split in tree["splits"]]
        trees = pd.DataFrame(pairs, columns=["column", "cut"])
    elif family == "xgboost":
        trees = model.get_booster().trees_to_dataframe().rename(columns={"Feature": "column", "Split": "cut"})
        trees = trees[trees["column"] != "Leaf"]
    else:
        trees = model.booster_.trees_to_dataframe().rename(columns={"split_feature": "column", "threshold": "cut"})
        trees = trees[trees["column"].notna()]
    return {str(column): cuts.to_numpy(dtype=float) for column, cuts in trees.groupby("column")["cut"]}


def cuts_of_model(listed: dict[str, Any], splits: dict[str, np.ndarray]) -> tuple[int, int]:
    """How many of the list's bounds are cuts the model makes on that column, and how many bounds there are."""
    own = [column in splits and bool(np.isclose(splits[column], value, rtol=1e-6, atol=1e-9).any())
           for rule in listed["rules"] for column, _, value, *_ in rule["when"]]
    return sum(own), len(own)


def record_run(results: Results, step: str, minutes: float, threads: int) -> None:
    """The settings, the machine and the installed versions of a step, in ``run.<step>.json``."""
    (results.out / f"run.{step}.json").write_text(json.dumps({
        "minutes": minutes, "threads": threads, "python": platform.python_version(), "machine": platform.platform(),
        "versions": {package: installed(package) for package in RECORDED}}, indent=2), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    step = parser.add_mutually_exclusive_group()
    step.add_argument("--peers", action="store_true", help="RuleCOSI+, TE2Rules and RIPPER on the saved models")
    step.add_argument("--chance", action="store_true", help="parleml-mli's lists on labels in random order")
    step.add_argument("--report", action="store_true", help="measure every list of the folder and print the tables")
    parser.add_argument("--tables", default=None, help="the tables to run, comma-separated (default: all sixteen)")
    parser.add_argument("--splits", default=None,
                        help="the splits to run (default: 0,1,2; for RuleCOSI+ and TE2Rules 0)")
    parser.add_argument("--families", default=None, help=f"the models to run, of {', '.join(FAMILIES)} (default: all)")
    parser.add_argument("--minutes", type=float, default=10.0, help="the processor minutes a method gets on one model")
    parser.add_argument("--threads", type=int, default=4, help="the threads each model trains with")
    parser.add_argument("--out", default=str(HERE / "results" / "rules_side_by_side"))
    parser.add_argument("--cache", default=str(tabarena.DEFAULT_CACHE), help="where the tables are downloaded")
    args = parser.parse_args(argv)
    suite = json.loads((HERE / "suites" / "rules16.json").read_text(encoding="utf-8"))
    entries = {entry["name"]: entry for entry in suite["datasets"]}
    names = args.tables.split(",") if args.tables else list(entries)
    families = args.families.split(",") if args.families else list(FAMILIES)
    splits = [int(s) for s in args.splits.split(",")] if args.splits else list(SPLITS)
    for asked, known in ((names, entries), (families, FAMILIES), (splits, SPLITS)):
        if set(asked) - set(known):
            parser.error(f"no {', '.join(map(str, sorted(set(asked) - set(known))))}; there are "
                         f"{', '.join(map(str, known))}")
    results, cache = Results(Path(args.out)), Path(args.cache)
    if args.report:
        print(report(results, measured(results, entries, cache)))
        return 0
    if not args.peers:
        require_release("parleml-mli", "requirements-mli.txt", "rules_side_by_side.py")
    record_run(results, "peers" if args.peers else "chance" if args.chance else "ours", args.minutes, args.threads)
    warnings.filterwarnings("ignore")
    if args.chance:
        for name in names:
            unit = Unit(f"{name}@shuffled", 0, "lightgbm")
            run_ours(results, unit, load(entries, unit.table, 0, cache), args.minutes, args.threads, tuple(METHODS))
        return 0
    for name in names:
        for split in splits:
            table = tables.load(entries[name], split, cache)
            for family in families:
                unit, booster = Unit(name, split, family), family in BOOSTERS
                if not args.peers:
                    run_ours(results, unit, table, args.minutes, args.threads,
                             (OURS, SEQUENTIAL, SHARPEST) if booster else (SEQUENTIAL, SHARPEST))
                elif args.splits or split == 0:
                    run_peers(results, unit, table, args.minutes, ("RuleCOSI+",) if booster else ("TE2Rules",))
                for form in asks(table) if booster and split == 0 else ():
                    small = Unit(name, split, family, form, "small")
                    if args.peers:
                        run_peers(results, small, table, args.minutes, ("RuleCOSI+", "TE2Rules"))
                    else:
                        run_ours(results, small, table, args.minutes, args.threads,
                                 (OURS, SEQUENTIAL, SHARPEST))
            labels = Unit(name, split, "no model")
            if args.peers and results.read(labels, "RIPPER") is None:
                results.write(labels, "RIPPER", within(args.minutes, "RIPPER", None, table, "one-hot"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
