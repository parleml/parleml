# SPDX-License-Identifier: MIT
"""Explain nine plain models with parleml-mli: what it gives for a model trained without ParleML, family by family.

    pip install -r requirements-mli.txt
    python explain_models.py
    python explain_models.py --rule-libraries     # optional: RuleCOSI+ and skope-rules on the same models
    python explain_report.py results/explain1

The run needs parleml-mli and the libraries the models are trained with (``requirements-mli.txt``), nothing else of
ParleML: ``pip install parleml-mli`` brings no modelling engine, no AutoGluon and no PyTorch, and nothing here imports
them.

One public table (``suites/explain1.json``), split once into training rows and held-out rows, and the held-out rows
parted once, by class, in two halves (:func:`rules_tables.part_held_out`, as the sixteen-table evaluation parts
them). parleml-mli tests every rule of a list about one class on held-out rows before it lists it, so one half (the
*choosing rows*) is handed to it for that. Every held-out number of the run is measured on the other half (the *test
rows*), which no method chooses with: the model's evaluation, every rule list and baseline, permutation importance
and the error tree. So that no method has fewer labelled rows than parleml-mli, every baseline and rule library is
handed the choosing rows as further training rows. On the training rows alone
nine models are trained the way their own documentation shows, at fixed plain settings (:data:`FAMILIES`): LightGBM,
XGBoost and CatBoost on the table's own columns, categories as categories; scikit-learn's random forest, gradient
boosting and a single tree, imodels' RuleFit and a logistic regression on the same table with one column per
category value; an Explainable Boosting Machine on the table's own columns. None of them is tuned: the run is about
what the interpretation gives, not about which model wins.

Each model then goes through parleml-mli, in the steps a user would call, each timed:

1. ``explain_model``: the archetypes of the positive class (groups of positive rows the model treats alike) and the
   evaluation on the test rows;
2. the rules for the positive class (the sequential and the independent lists), found on the training rows, kept
   when they hold up on the choosing rows (``parleml_mli.rules.extract_rules`` with ``chooses``), and every one
   measured again on the test rows, with its verdict there;
3. the default explanations: partial dependence, permutation importance on the test rows, and a surrogate tree of
   the model's predictions, which the library grows on the training rows and whose fidelity it measures on the
   fifth of them the tree was not grown on;
4. the error tree, grown on the test rows: the segments where the model is wrong most often.

A step a family does not have (no rule method can read its model) is recorded with the library's own message, not
hidden: the table of what each family gets (``models.csv``) is written from what ran. A step that fails any other way
is recorded as ``failed:`` with the error's type and message, and said on the console.

For every model with rules, the run then compares them with three common ways to get rules
(:mod:`rule_baselines`): a shallow tree fitted to the model's scores, the same tree fitted to the labels, and
RuleFit, each at several sizes, fitted on the training and the choosing rows and each ordered by its rules'
precision there. Every list is read from the top on the test rows, and the lists are compared at equal coverage:
the same share of test rows flagged. The model's own
highest scores at that coverage are the reference no readable list is expected to beat. parleml-mli's sequential
list is read in its own order, which is part of the list. Its independent rules have no order of their own: they
are read twice, in the order the library's own curve takes them and most precise first, as every baseline is.

``--rule-libraries`` adds the free libraries whose purpose is rules (:data:`rule_baselines.LIBRARIES`) to the same
tables, from each family's saved model (``<family>.model.joblib``), and records in ``libraries.csv`` which library
could read which model. That pass imports no ParleML package, so it can run in an environment of its own.

The folder of results (default ``results/explain1``) gets ``models.csv`` (a row per family), ``rules.csv`` (every
rule with its Train and Test numbers), ``curves.csv`` and ``comparison.csv`` (the rule lists against the baselines),
``lists.csv`` (what each list is about), ``baseline_rules.csv`` (the baselines' rules as text),
``rules_apart.csv`` (the most precise independent rules that share few rows with one another),
``cohorts.csv`` (the error tree's segments), ``archetypes.csv``, each family's fitted model
(``<family>.model.joblib``) and its result (``<family>.result.joblib``), from which ``explain_report.py`` draws the
figures and the page. ``run.json`` records the run's design (:data:`DESIGN`): a folder written by another design
is refused, by a relaunch and by ``explain_report.py``, never mixed. A relaunch skips the families already recorded;
``--families`` runs some of them, ``--max-rows`` a seeded sample of the training rows (a quick look, never a result
to quote).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import role_tables
import rule_baselines as baselines
import rules_tables
import tabarena
from recording import installed, require_release
from rules_tables import Table

__all__ = ["DESIGN", "FAMILIES", "Family", "Table", "explain", "load", "main", "rule_libraries"]

HERE = Path(__file__).resolve().parent
SEED = 0
#: The run's design, recorded in ``run.json``. 2: the held-out rows parted into choosing rows and test rows, every
#: held-out number on the test rows (design 1 measured parleml-mli's lists on the rows that chose them too, and the
#: error tree and permutation importance on the training rows).
DESIGN = 2
#: The files a run writes, by what they hold.
TABLES = ("models", "rules", "curves", "comparison", "cohorts", "archetypes", "lists", "baseline_rules",
          "rules_apart")
#: The packages whose versions a run records.
RECORDED = ("parleml-mli", "parleml-fe", "lightgbm", "xgboost", "catboost", "scikit-learn", "interpret-core",
            "imodels", "shap", "numpy", "pandas")


@dataclass(frozen=True)
class Family:
    """A model family: how it is called in the tables, which form of the table it reads (``columns``: the table's
    own columns with categories as categories; ``one-hot``: one column per category value) and how it is built."""

    label: str
    frame: str
    build: Callable[[Sequence[str], int], Any]


def _lightgbm(categorical: Sequence[str], threads: int) -> Any:
    from lightgbm import LGBMClassifier

    return LGBMClassifier(n_estimators=300, learning_rate=0.05, n_jobs=threads, random_state=SEED, verbose=-1)


def _xgboost(categorical: Sequence[str], threads: int) -> Any:
    from xgboost import XGBClassifier

    return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, tree_method="hist",
                         enable_categorical=True, n_jobs=threads, random_state=SEED)


def _catboost(categorical: Sequence[str], threads: int) -> Any:
    from catboost import CatBoostClassifier

    return CatBoostClassifier(iterations=300, learning_rate=0.05, depth=6, cat_features=list(categorical),
                              thread_count=threads, random_seed=SEED, verbose=0, allow_writing_files=False)


def _random_forest(categorical: Sequence[str], threads: int) -> Any:
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=threads, random_state=SEED)


def _gradient_boosting(categorical: Sequence[str], threads: int) -> Any:
    from sklearn.ensemble import GradientBoostingClassifier

    return GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=SEED)


def _decision_tree(categorical: Sequence[str], threads: int) -> Any:
    from sklearn.tree import DecisionTreeClassifier

    return DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, random_state=SEED)


def _ebm(categorical: Sequence[str], threads: int) -> Any:
    from interpret.glassbox import ExplainableBoostingClassifier

    return ExplainableBoostingClassifier(n_jobs=1, random_state=SEED)


def _rulefit(categorical: Sequence[str], threads: int) -> Any:
    from imodels import RuleFitClassifier

    return RuleFitClassifier(max_rules=60, random_state=SEED)


def _linear(categorical: Sequence[str], threads: int) -> Any:
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(solver="newton-cholesky", max_iter=200)


#: The nine families, in the order of the tables.
FAMILIES: dict[str, Family] = {
    "lightgbm": Family("LightGBM", "columns", _lightgbm),
    "xgboost": Family("XGBoost", "columns", _xgboost),
    "catboost": Family("CatBoost", "columns", _catboost),
    "random_forest": Family("Random forest (scikit-learn)", "one-hot", _random_forest),
    "gradient_boosting": Family("Gradient boosting (scikit-learn)", "one-hot", _gradient_boosting),
    "decision_tree": Family("Decision tree (scikit-learn)", "one-hot", _decision_tree),
    "ebm": Family("Explainable Boosting Machine (InterpretML)", "columns", _ebm),
    "rulefit": Family("RuleFit (imodels)", "one-hot", _rulefit),
    "linear": Family("Logistic regression (scikit-learn)", "one-hot", _linear),
}


def _python_name(text: str) -> str:
    """``text`` with every character a Python name cannot hold replaced, so a rule over the one-hot columns reads as
    an expression."""
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in text)


def load(entry: dict[str, Any], cache: Path, *, max_rows: int | None = None) -> Table:
    """The suite's table, downloaded once and checked against its sha256, split as the entry says, and its held-out
    rows parted once, by class, into the choosing rows and the test rows (:func:`rules_tables.part_held_out`): the
    two forms of its columns (:class:`Family`) for the training, the choosing and the test rows, the labels (1 for the
    positive class) and the names of the category columns."""
    from sklearn.model_selection import train_test_split

    local = role_tables.files({**entry, "source": "url"}, cache)
    raw = pd.concat([pd.read_parquet(local[f["url"]]) for f in entry["files"]], ignore_index=True)
    raw.columns = entry["columns"]
    y = (raw.pop(entry["target"]).astype(str) == str(entry["positive"])).astype(int).to_numpy()
    raw = raw.drop(columns=entry.get("drop", []))
    categorical = [c for c in raw.columns if not pd.api.types.is_numeric_dtype(raw[c])]
    columns = raw.copy()
    for c in raw.columns:
        columns[c] = raw[c].astype(str).astype("category") if c in categorical else raw[c].astype(float)
    one_hot = pd.get_dummies(columns, columns=categorical, dtype=float)
    one_hot.columns = [_python_name(c) for c in one_hot.columns]
    split = entry["split"]
    train_idx, held_idx = train_test_split(np.arange(len(y)), test_size=split["held_out"], stratify=y,
                                           random_state=split["seed"])
    choose_idx, test_idx = rules_tables.part_held_out(held_idx, y, seed=SEED)
    if max_rows is not None and max_rows < len(train_idx):
        train_idx = np.sort(np.random.default_rng(split["seed"]).choice(train_idx, size=max_rows, replace=False))
    forms = {"columns": columns, "one-hot": one_hot}

    def rows(of: np.ndarray) -> dict[str, pd.DataFrame]:
        return {form: frame.iloc[of].reset_index(drop=True) for form, frame in forms.items()}

    return Table(entry["name"], 0, rows(train_idx), rows(choose_idx), rows(test_idx), y[train_idx], y[choose_idx],
                 y[test_idx], categorical)


def _timed(step: Callable[[], Any], what: str, *,
           unavailable: tuple[type[Exception], ...] = ()) -> tuple[Any, float, str]:
    """``(what the step returned, its seconds, "")``; ``(None, seconds, the library's message)`` when the step raises
    one of ``unavailable``, the exceptions by which the library says the family does not have the step; and
    ``(None, seconds, "failed: <type>: <message>")`` when it raises anything else, which is also said on the console
    with ``what`` (the family and the step): a failure is recorded as one, never as a step the family lacks."""
    started = time.perf_counter()
    try:
        out = step()
    except unavailable as exc:
        return None, time.perf_counter() - started, _message(exc)
    except Exception as exc:                       # noqa: BLE001 - recorded and said as a failure of the step
        note = f"failed: {_message(exc)}"
        print(f"explain_models.py: {what} {note}", file=sys.stderr)
        return None, time.perf_counter() - started, note
    return out, time.perf_counter() - started, ""


def _message(exc: Exception) -> str:
    """An exception as a note: its type and the first line of its message, at most 300 characters."""
    return f"{type(exc).__name__}: {exc}".splitlines()[0][:300]


def explain(name: str, table: Table, out: Path, *, threads: int) -> dict[str, pd.DataFrame]:
    """Train the family ``name`` on the training rows and take it through parleml-mli; the rows of every results
    table for it. The choosing rows choose parleml-mli's rules and are further training rows of the baselines; every
    held-out number is measured on the test rows (the module's text)."""
    import joblib
    from parleml_mli import ExplanationsConfig, ModelExplanationConfig, explain_model
    from parleml_mli.config import ErrorTreeConfig
    from parleml_mli.result_builders import build_explanations_result
    from sklearn.metrics import average_precision_score, roc_auc_score

    family = FAMILIES[name]
    X, X_test = table.train[family.frame], table.test[family.frame]
    y, y_test = table.y_train, table.y_test
    given = table.given()
    started = time.perf_counter()
    model = family.build(table.categorical, threads).fit(X, y)
    train_s = time.perf_counter() - started
    joblib.dump(model, out / f"{name}.model.joblib")
    scores_given = model.predict_proba(given.train[family.frame])[:, 1]
    scores = model.predict_proba(X_test)[:, 1]
    row: dict[str, Any] = {
        "family": name, "label": family.label, "model": type(model).__name__, "reads": family.frame,
        "columns": X.shape[1], "rows_train": len(X), "rows_choose": len(table.y_choose), "rows_test": len(X_test),
        "positives_test": int(y_test.sum()),
        "train_s": round(train_s, 1), "auc": roc_auc_score(y_test, scores),
        "average_precision": average_precision_score(y_test, scores),
    }
    tables: dict[str, list[pd.DataFrame]] = {k: [] for k in TABLES}

    result, row["profile_s"], row["profile_note"] = _timed(lambda: explain_model(
        model=model, X=X, y=y, target_mask=(y == 1), X_test=X_test, y_test=y_test, config=ModelExplanationConfig()),
        f"{name}: explain_model")
    if result is None:
        tables["models"].append(pd.DataFrame([row]))
        return {k: pd.concat(v, ignore_index=True) if v else pd.DataFrame() for k, v in tables.items()}
    row["path"] = result.capabilities.backend
    shap = result.shap_computation_       # exact for every row, unless that would take long (a deep forest)
    row["shap_values"] = ("none" if shap is None else shap.method if shap.rows is None
                          else f"{shap.method}, {len(shap.rows):,} of {int(y.sum()):,} positive rows")
    summary = result.summary_
    if "archetype_id" in summary.columns:
        summary = summary[summary["archetype_id"] != -1]          # -1 holds the positive rows in no archetype
    size = next((c for c in ("n_target_cases", "n") if c in summary.columns), None)
    row["archetypes"] = len(summary)
    row["archetype_rows_share"] = float(summary[size].sum()) / max(int(y.sum()), 1) if size else np.nan
    row["tree_drawings"] = len(result.tree_diagrams_ or [])
    if len(summary):
        tables["archetypes"].append(summary.assign(family=name))

    # _our_lists raises RuntimeError when no method could read the model, its message naming each method's reason:
    # the family has no rules.
    rules, row["rules_s"], row["rules_note"] = _timed(lambda: _our_lists(model, X, y, table, family.frame),
                                                      f"{name}: extract_rules", unavailable=(RuntimeError,))
    if rules is not None:
        result.rules_ = rules
        skipped = [f"{method}: {reason}" for method, reason in rules.failed.items()]
        if not len(rules) and not row["rules_note"]:
            row["rules_note"] = ("; ".join(skipped) or "no rule method ran for this model")[:300]
        for method, listed in rules.items():
            frame = listed.to_dataframe()
            frame = frame[frame["predicted_class"] == listed.positive_class]
            verdicts = frame["holds_up"].astype(str).value_counts()
            row[f"{method}_rules"] = len(frame)
            for verdict in ("holds_up", "does_not_hold_up", "too_few_rows"):
                row[f"{method}_{verdict}"] = int(verdicts.get(verdict, 0))
            for split, measured in (("train", listed.metrics), ("test", listed.metrics_holdout)):
                for key in ("precision", "recall", "coverage"):
                    row[f"{method}_{key}_{split}"] = np.nan if measured is None else measured[key]
            tables["rules"].append(frame.drop(columns=["n_samples_per_class", "n_samples_per_class_holdout"],
                                              errors="ignore").assign(family=name, method=method))
            if listed.cumulative is not None and listed.cumulative_holdout is not None:
                tables["curves"].append(_method_curve(name, method, listed))
                as_given = _method_list(method, listed, X, X_test)
                tables["lists"].append(_about(name, as_given, y, y_test))
                if not listed.ordered:
                    tables["curves"].append(_precise_first_curve(name, as_given, y, y_test))
                    tables["rules_apart"].append(_apart(name, as_given, y, y_test))

    # Permutation importance and the error tree judge the model against the truth: the library computes them on the
    # held-out rows it is given, here the test rows. The surrogate of the model's predictions describes the model's
    # function and is grown on X, its fidelity measured on the fifth of X it was not grown on.
    explained, row["explanations_s"], row["explanations_note"] = _timed(lambda: build_explanations_result(
        result, ExplanationsConfig(), X=X, y=y, X_test=X_test, y_test=y_test), f"{name}: explanations")
    if explained is not None:
        result.explanations_ = explained
        surrogate = explained.surrogate
        row["importance_rows"] = _rows_read(explained, "permutation_importance")
        if surrogate is not None:
            row["surrogate_rows"] = _rows_read(explained, "surrogate")
            row["surrogate_fidelity_train"] = surrogate.fidelity_train
            row["surrogate_fidelity_test"] = surrogate.fidelity_holdout
    judged, row["error_tree_s"], row["error_tree_note"] = _timed(lambda: build_explanations_result(
        result, ExplanationsConfig.only(error_tree=ErrorTreeConfig()), X=X, y=y, X_test=X_test, y_test=y_test),
        f"{name}: error tree")
    errors = None if judged is None else judged.error_tree
    if judged is not None and errors is None and not row["error_tree_note"]:
        row["error_tree_note"] = "no error tree was returned"
    if errors is not None:
        row["error_tree_rows"] = _rows_read(judged, "error_tree")
        if result.explanations_ is not None:
            result.explanations_.error_tree = errors
        cohorts = errors.cohort_summary
        row["error_rate"] = errors.error_rate
        if len(cohorts):
            worst = cohorts.iloc[0]
            row.update({"worst_cohort": worst["rule_text"], "worst_cohort_error_rate": worst["error_rate"],
                        "worst_cohort_error_rate_low": worst["error_rate_lo"], "worst_cohort_rows": worst["coverage"],
                        "worst_cohort_errors": worst["error_share"]})
            tables["cohorts"].append(cohorts.assign(family=name))

    row["explain_s"] = round(sum(row[k] for k in ("profile_s", "rules_s", "explanations_s", "error_tree_s")), 1)
    for key in ("profile_s", "rules_s", "explanations_s", "error_tree_s"):
        row[key] = round(row[key], 1)
    tables["models"].append(pd.DataFrame([row]))

    if tables["curves"]:
        ours = pd.concat(tables["curves"], ignore_index=True)
        lists = _baseline_lists(given, scores_given)
        others = pd.concat([_list_curve(name, one, given.y_train, y_test) for one in lists], ignore_index=True)
        tables["curves"] = [ours, others]
        tables["comparison"].append(_comparison(name, pd.concat([ours, others], ignore_index=True), scores, y_test))
        for one in lists:
            tables["lists"].append(_about(name, one, given.y_train, y_test))
            tables["baseline_rules"].append(baselines.rule_rows(one, given.y_train, y_test).assign(family=name))
    result.save(out / f"{name}.result.joblib")
    return {k: pd.concat(v, ignore_index=True) if v else pd.DataFrame() for k, v in tables.items()}


def _our_lists(model: Any, X: pd.DataFrame, y: np.ndarray, table: Table, form: str) -> Any:
    """parleml-mli's lists for the positive class, one per method of ``DEFAULT_RULE_METHODS``, each as
    ``extract_rules`` gives it with no setting changed. Each is handed the choosing rows, then the test rows, marked
    as the rows that choose nothing (:func:`rules_tables.held_rows`), as the sixteen-table evaluation hands them: the
    list keeps the rules that hold up on the choosing rows, and its Test numbers and verdicts are the test rows'.
    A method whose search fails is named in ``failed`` with its error; RuntimeError when every method failed."""
    from parleml_mli.config import DEFAULT_RULE_METHODS, RulesConfig
    from parleml_mli.rules import RuleListsByMethod, extract_rules

    held, y_held, chooses = rules_tables.held_rows(table.choose[form], table.y_choose, table.test[form], table.y_test)
    found = RuleListsByMethod()
    for method in DEFAULT_RULE_METHODS:
        try:
            found[method] = extract_rules(model=model, X=X, y=y, X_test=held, y_test=y_held, chooses=chooses,
                                          config=RulesConfig(method=method), positive_class=1)
        except Exception as exc:                   # noqa: BLE001 - the method's failure, named as the library names it
            found.failed[method] = _message(exc)
    if not found:
        said = "; ".join(f"{method}: {reason}" for method, reason in found.failed.items())
        raise RuntimeError(f"extract_rules: no rule list could be extracted ({said}).")
    return found


def _rows_read(explained: Any, piece: str) -> str:
    """The rows the piece ``piece`` of the explanations read, as the library records them: ``"test rows (n)"`` for
    the held-out rows it was handed (the test rows), ``"training rows (n)"`` for the explained rows."""
    read = (getattr(explained, "config", None) or {}).get("artifact_rows", {}).get(piece)
    if not read:
        return ""
    return f"{'test' if read['rows'] == 'held_out' else 'training'} rows ({int(read['n_rows']):,})"


def _method_curve(family: str, method: str, listed: Any) -> pd.DataFrame:
    """A method's list read from the top, as parleml-mli measured it: after each rule, the coverage, precision and
    recall of the rules so far on the training rows and on the test rows."""
    by_id = {rule.rule_id: rule for rule in listed.rules}
    train, test = listed.cumulative, listed.cumulative_holdout
    return pd.DataFrame({
        "family": family, "method": f"parleml-mli {method}", "rules": np.arange(1, len(train["rule_ids"]) + 1),
        "conditions": [by_id[i].n_conditions for i in train["rule_ids"]],
        "coverage_train": train["cum_coverage"], "precision_train": train["cum_precision"],
        "recall_train": train["cum_recall"], "coverage_test": test["cum_coverage"],
        "precision_test": test["cum_precision"], "recall_test": test["cum_recall"],
    })


def _method_list(method: str, listed: Any, X: pd.DataFrame, X_test: pd.DataFrame) -> baselines.RuleList:
    """A method's rules for the positive class in the order parleml-mli gives them, each with the rows it flags
    by itself on the training and on the test rows (a rule reads the list's columns, in the list's order)."""
    rules = [rule for rule in listed.rules if rule.predicted_class == listed.positive_class and not rule.is_default]
    flags = [np.stack([rule.evaluate(rows) for rule in rules])
             for rows in (frame[list(listed.feature_names)].to_numpy() for frame in (X, X_test))]
    return baselines.RuleList(f"parleml-mli {method}", [rule.text for rule in rules], flags[0].astype(bool),
                              flags[1].astype(bool), [rule.n_conditions for rule in rules])


def _precise_first_curve(family: str, as_given: baselines.RuleList, y: np.ndarray, y_test: np.ndarray
                         ) -> pd.DataFrame:
    """A method's independent rules read as every baseline is: most precise first, by the lower bound of each
    rule's precision on the training rows. The rules have no order of their own, so this is a reading of the same
    rules, not another list."""
    one = baselines.most_precise_first(f"{as_given.method}, most precise first", as_given.texts, as_given.train,
                                       as_given.test, as_given.conditions, y)
    return _list_curve(family, one, y, y_test)


def _apart(family: str, as_given: baselines.RuleList, y: np.ndarray, y_test: np.ndarray) -> pd.DataFrame:
    """The rows of ``rules_apart.csv`` for a method's independent rules: its most precise rules that share few
    rows with one another (:func:`rule_baselines.apart`)."""
    return baselines.rule_rows(baselines.apart(as_given, y), y, y_test).assign(family=family)


def _about(family: str, one: baselines.RuleList, y: np.ndarray, y_test: np.ndarray) -> pd.DataFrame:
    """A row of ``lists.csv``: what the list is about (:func:`rule_baselines.about`)."""
    return pd.DataFrame([{"family": family, "method": one.method, **baselines.about(one, y, y_test)}])


def _list_curve(family: str, one: baselines.RuleList, y: np.ndarray, y_test: np.ndarray) -> pd.DataFrame:
    """A list read from the top on the rows it was fitted on and on the test rows: a row of ``curves.csv`` per
    rule."""
    train, test = baselines.curve(one.train, y), baselines.curve(one.test, y_test)
    return pd.DataFrame({
        "family": family, "method": one.method, "rules": train["rules"], "conditions": one.conditions,
        "coverage_train": train["coverage"], "precision_train": train["precision"],
        "recall_train": train["recall"], "coverage_test": test["coverage"], "precision_test": test["precision"],
        "recall_test": test["recall"],
    })


def _baseline_lists(given: Table, scores: np.ndarray) -> list[baselines.RuleList]:
    """The baselines' lists, each at every size, fitted on the rows of ``given`` (the training and the choosing
    rows, :meth:`rules_tables.Table.given`) and the model's ``scores`` on them."""
    X, X_test = given.train["one-hot"], given.test["one-hot"]
    y = given.y_train
    lists = [baselines.tree_rules("surrogate tree", X, scores, y, X_test, depth=d, seed=SEED, classify=False)
             for d in baselines.TREE_DEPTHS]
    lists += [baselines.tree_rules("tree on the labels", X, y, y, X_test, depth=d, seed=SEED, classify=True)
              for d in baselines.TREE_DEPTHS]
    lists += [baselines.rulefit_rules(X, y, X_test, max_rules=n, seed=SEED) for n in baselines.RULEFIT_SIZES]
    return lists


def _comparison(family: str, curves: pd.DataFrame, scores: np.ndarray | None, y_test: np.ndarray) -> pd.DataFrame:
    """Every list at each coverage of :data:`rule_baselines.COVERAGES` on the test rows, and, given its
    ``scores``, the model itself."""
    rows = []
    for coverage in baselines.COVERAGES:
        if scores is not None:
            rows.append({"family": family, "method": "the model's highest scores", "at_coverage": coverage,
                         **baselines.model_reference(scores, y_test, coverage)})
        for method, points in curves.groupby("method", sort=False):
            held = points.rename(columns={"coverage_test": "coverage", "precision_test": "precision",
                                          "recall_test": "recall"})
            found = baselines.at_coverage(held, coverage)
            if found is not None:
                found["mean_conditions"] = float(points["conditions"].iloc[:found["rules"]].mean())
                rows.append({"family": family, "method": method, "at_coverage": coverage, **found})
    return pd.DataFrame(rows)


def _library_list(label: str, model_path: Path | None, X: pd.DataFrame, y: np.ndarray, X_test: pd.DataFrame,
                  send: Any) -> None:
    """One library's list for one model, sent back as ``(the list or None, why there is none)``. Run in a process
    of its own (:func:`_in_time`), so a library that does not finish on a model can be stopped."""
    warnings.filterwarnings("ignore")
    build, _ = baselines.LIBRARIES[label]
    try:
        model = None
        if model_path is not None:
            import joblib

            try:
                model = joblib.load(model_path)
            except Exception as exc:
                raise baselines.NotApplicable(
                    f"the saved model could not be loaded: {type(exc).__name__}: {exc}"[:300]) from exc
        send.send((build(model, X, y, X_test, seed=SEED), ""))
    except baselines.NotApplicable as exc:
        send.send((None, str(exc)))
    except Exception as exc:                       # noqa: BLE001 - recorded as what the library could not read
        send.send((None, f"{type(exc).__name__}: {exc}".splitlines()[0][:300]))


def _in_time(work: Callable[..., None], args: tuple[Any, ...], minutes: float) -> tuple[Any, str]:
    """What ``work(*args, send)`` sends back from a process of its own, or ``(None, why)`` when it has sent nothing
    after ``minutes``: the process is then stopped."""
    import multiprocessing

    receive, send = multiprocessing.Pipe(duplex=False)
    worker = multiprocessing.Process(target=work, args=(*args, send), daemon=True)
    worker.start()
    send.close()
    try:
        if receive.poll(minutes * 60):
            return receive.recv()
        return None, f"did not finish in {minutes:g} minutes and was stopped"
    except EOFError:
        return None, "the library's process ended without a result"
    finally:
        worker.terminate()
        worker.join()


def rule_libraries(name: str, table: Table, out: Path, *, minutes: float = 30.0) -> dict[str, pd.DataFrame]:
    """The rule libraries of :data:`rule_baselines.LIBRARIES` on the family ``name``: the rows they add to
    ``curves.csv`` and ``comparison.csv``, and a row of ``libraries.csv`` per library saying what it gave or why it
    gave nothing. A library that takes a fitted model reads the family's saved one, on the columns that model
    reads; one that fits its own trees gets the table with one column per category value, as RuleFit does. Each
    library works in a process of its own and is stopped after ``minutes``: on a large forest a method that
    combines the trees' rules may not finish, and the row then says so. Every library is handed the training and
    the choosing rows as its training rows, as every baseline is, and measured on the test rows."""
    family = FAMILIES[name]
    given = table.given()
    y, y_test = given.y_train, table.y_test
    curves, listed, about, texts = [], [], [], []
    for label, (_, reads_model) in baselines.LIBRARIES.items():
        frame = family.frame if reads_model else "one-hot"
        started = time.perf_counter()
        one, note = _in_time(_library_list, (label, out / f"{name}.model.joblib" if reads_model else None,
                                             given.train[frame], y, table.test[frame]), minutes)
        listed.append({"family": name, "library": label, "reads": "the fitted model" if reads_model else
                       "the training and choosing rows (its own trees)", "rules": 0 if one is None else len(one.texts),
                       "seconds": round(time.perf_counter() - started, 1), "note": note})
        if one is not None and one.texts:
            curves.append(_list_curve(name, one, y, y_test))
            about.append(_about(name, one, y, y_test))
            texts.append(baselines.rule_rows(one, y, y_test).assign(family=name))
    found = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
    return {"curves": found, "libraries": pd.DataFrame(listed),
            "comparison": _comparison(name, found, None, table.y_test) if curves else pd.DataFrame(),
            "lists": pd.concat(about, ignore_index=True) if about else pd.DataFrame(),
            "baseline_rules": pd.concat(texts, ignore_index=True) if texts else pd.DataFrame()}


def _replace(path: Path, frame: pd.DataFrame, family: str, methods: Sequence[str]) -> None:
    """``frame``'s rows written to the CSV at ``path`` in place of that family's earlier rows of ``methods``."""
    kept = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(kept):
        column = "library" if "library" in kept.columns else "method"
        kept = kept[~((kept["family"] == family) & kept[column].isin(list(methods)))]
    both = [part for part in (kept, frame) if len(part)]
    if both:
        pd.concat(both, ignore_index=True).to_csv(path, index=False)


def _forget(path: Path, families: Sequence[str]) -> None:
    """The rows of ``families`` removed from the CSV at ``path``."""
    if path.exists():
        kept = pd.read_csv(path)
        kept[~kept["family"].isin(list(families))].to_csv(path, index=False)


def recorded(out: Path) -> dict[str, Any]:
    """The ``run.json`` of the folder of results ``out``, refused unless a run of this design (:data:`DESIGN`)
    wrote it: results of another design measure other rows and are never mixed with this one's."""
    record = out / "run.json"
    if not record.exists():
        raise SystemExit(f"{out} holds no run.json: run explain_models.py first")
    run = json.loads(record.read_text(encoding="utf-8"))
    if run.get("design") != DESIGN:
        raise SystemExit(f"{out} holds a run of design {run.get('design', 1)}, and this script is of design {DESIGN} "
                         "(the held-out rows parted into choosing rows and test rows): its results are not read. "
                         "Run explain_models.py again into another folder.")
    return run


def _versions() -> dict[str, str]:
    return {package: installed(package) or "not installed" for package in RECORDED}


def _append(path: Path, frame: pd.DataFrame) -> None:
    """``frame``'s rows added to the CSV at ``path``, the columns of both kept."""
    if frame.empty:
        return
    if path.exists():
        frame = pd.concat([pd.read_csv(path), frame], ignore_index=True)
    frame.to_csv(path, index=False)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--families", default=",".join(FAMILIES),
                        help=f"the families to run, comma-separated (default: all of {', '.join(FAMILIES)})")
    parser.add_argument("--suite", default=str(HERE / "suites" / "explain1.json"))
    parser.add_argument("--out", default=None, help="the folder of results (default: results/<suite>)")
    parser.add_argument("--cache", default=str(tabarena.DEFAULT_CACHE), help="where the table is downloaded")
    parser.add_argument("--threads", type=int, default=4, help="the threads each model trains with")
    parser.add_argument("--max-rows", type=int, default=None,
                        help="a seeded sample of the training rows: a quick look, not a result to quote")
    parser.add_argument("--build", default=None,
                        help="the name of the build of parleml-mli that runs, recorded in run.json beside its version")
    parser.add_argument("--again", action="store_true",
                        help="run the named families again: what the folder of results holds of them is replaced "
                             "(run --rule-libraries for them afterwards)")
    parser.add_argument("--rule-libraries", action="store_true",
                        help="add the rule libraries that are installed (RuleCOSI+, skope-rules) to the comparison "
                             "of a finished run, from each family's saved model; imports no ParleML package")
    parser.add_argument("--library-minutes", type=float, default=30.0,
                        help="with --rule-libraries: the minutes a library gets on one model before it is stopped "
                             "and recorded as not finished (default: 30)")
    args = parser.parse_args(argv)
    names = [n.strip() for n in args.families.split(",") if n.strip()]
    unknown = sorted(set(names) - set(FAMILIES))
    if unknown:
        parser.error(f"no family {', '.join(unknown)}; the families are {', '.join(FAMILIES)}")

    suite = json.loads(Path(args.suite).read_text(encoding="utf-8"))
    entry = suite["datasets"][0]
    out = Path(args.out) if args.out else HERE / "results" / suite["name"]
    out.mkdir(parents=True, exist_ok=True)
    if args.rule_libraries:
        before = recorded(out)
        table = load(entry, Path(args.cache), max_rows=before["max_rows"])
        warnings.filterwarnings("ignore")
        for name in names:
            if not (out / f"{name}.model.joblib").exists():
                continue
            print(f"{name}: rule libraries ...", flush=True)
            frames = rule_libraries(name, table, out, minutes=args.library_minutes)
            _replace(out / "libraries.csv", frames["libraries"], name, list(baselines.LIBRARIES))
            for key in ("curves", "comparison", "lists", "baseline_rules"):
                _replace(out / f"{key}.csv", frames[key], name, list(baselines.LIBRARIES))
            for row in frames["libraries"].itertuples():
                print(f"  {row.library}: {row.rules} rules in {row.seconds}s" + (f"; {row.note}" if row.note else ""),
                      flush=True)
        return 0
    require_release("parleml-mli", "requirements-mli.txt", "explain_models.py")
    table = load(entry, Path(args.cache), max_rows=args.max_rows)
    run = {"design": DESIGN, "suite": suite["name"], "table": entry["name"], "rows_train": len(table.y_train),
           "rows_choose": len(table.y_choose), "rows_test": len(table.y_test),
           "choosing_share": rules_tables.CHOOSING_SHARE, "max_rows": args.max_rows, "threads": args.threads,
           "seed": SEED, "build": args.build,
           "python": platform.python_version(), "machine": platform.platform(), "versions": _versions()}
    record = out / "run.json"
    if record.exists():
        before = json.loads(record.read_text(encoding="utf-8"))
        differs = [k for k in run if before.get(k) != run[k]]
        if differs:
            raise SystemExit(f"{out} holds a run with another {', '.join(differs)}: its families would not be "
                             "comparable with this run's. Give --out another folder, or remove that one.")
    record.write_text(json.dumps(run, indent=2), encoding="utf-8")
    if args.again:
        for key in (*TABLES, "libraries"):
            _forget(out / f"{key}.csv", names)
    done = set(pd.read_csv(out / "models.csv")["family"]) if (out / "models.csv").exists() else set()

    warnings.filterwarnings("ignore", category=FutureWarning)
    for name in names:
        if name in done:
            print(f"{name}: already recorded in {out}", flush=True)
            continue
        started = time.perf_counter()
        print(f"{name}: training and explaining ...", flush=True)
        frames = explain(name, table, out, threads=args.threads)
        for key in TABLES:
            _append(out / f"{key}.csv", frames[key])
        model = frames["models"].iloc[0]
        notes = "; ".join(f"{k[:-5]}: {model[k]}" for k in model.index if k.endswith("_note") and model[k])
        print(f"{name}: done in {time.perf_counter() - started:.0f}s (AUC {model['auc']:.3f})"
              + (f"; not available: {notes}" if notes else ""), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
