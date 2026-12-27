# SPDX-License-Identifier: MIT
"""The rule lists ``explain_models.py`` and ``rules_tables.py`` compare parleml-mli's rules with, and their measures.

Common ways to get readable rules for the positive class, each fitted on the rows it is handed to train on and never
on the test rows. In the runs here those are the training and the choosing rows (``rules_tables.Table.given``).
Three need nothing but scikit-learn and imodels:

``surrogate``
    A shallow decision tree fitted to the model's own scores, the usual "explain the model with a tree". Each leaf
    is a rule: the conditions on its path.
``tree``
    The same shallow tree fitted to the labels themselves (CART), without the model.
``rulefit``
    RuleFit (Friedman and Popescu), in imodels' implementation: rules cut from a boosted ensemble and weighted by a
    sparse linear model. Its rules with a positive weight are the rules for the positive class.

Two are free libraries whose purpose is rules, run when they are installed (:data:`LIBRARIES`):

``skope-rules``
    Rules for one class from bagged shallow trees it fits itself, each kept by its precision and recall on the
    rows its own tree did not see (imodels' copy of the library).
``RuleCOSI+``
    Obregon and Jung's method: the trees of the fitted ensemble combined and simplified into one ordered list for
    both classes, first rule wins. Read here as the library gives it: a row belongs to the first rule that covers
    it, and the rules that predict the positive class are the list's rules for that class. From GitHub
    (``pip install git+https://github.com/jobregon1212/rulecosi``).

These two are the libraries of ``explain_models.py``. ``rules_tables.py`` runs seven, ruleopt among them, through
``rule_libraries.py``, where each answers for itself. ruleopt's release 1.2.1 stops on Windows with NumPy 2 inside
its compiled code ("Buffer dtype mismatch, expected 'long' but got 'long long'") and runs on Linux.

A method gives an ordered list of rules. Every list is ordered the same way, by the lower bound of each rule's
precision on the training rows (Wilson, 95%), so a rule that looks precise on a handful of rows does not lead the
list. The measure (:func:`curve`) reads the list from the top: after each rule, the rows any rule so far flags are the
list's positives, and their share of all rows (coverage), their precision and their recall are taken on the training
rows and on the held-out rows. Two lists are compared at equal held-out coverage (:func:`at_coverage`): exactly the
same number of rows flagged, so the precision says which list flags the better rows.

The baselines get the settings that favour them: each is fitted at several sizes (:data:`TREE_DEPTHS`,
:data:`RULEFIT_SIZES`) and all of them are recorded, so a reader takes each one at its best.

``rules_tables.py`` measures a list by what a reader pays and gets (the functions after :class:`ReadableModel`'s
helpers): the rules and conditions read until a share of the class is found (:func:`needed`), what each rule adds
(:func:`adds`), the rows two rules share (:func:`shared_rows`), what is told about the class per condition read
(:func:`told`), what the first rules keep on new rows (:func:`kept`), the ten best rules each by itself
(:func:`best_ten`), the good rules that share few rows (:func:`separate`), how well a list ranks the rows
(:func:`ranking`), and a list that decides every row as a model (:func:`decided`).
"""
from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "COVERAGES",
    "LIBRARIES",
    "READ",
    "RULEFIT_SIZES",
    "SETTINGS",
    "SHARES",
    "SKOPE_RULES_SETTINGS",
    "TREE_DEPTHS",
    "NotApplicable",
    "ReadableModel",
    "RuleList",
    "about",
    "about_class",
    "adds",
    "apart",
    "at_coverage",
    "best_ten",
    "columns_used",
    "curve",
    "decided",
    "information",
    "kept",
    "model_at",
    "model_precisions",
    "model_reference",
    "most_precise_first",
    "needed",
    "ranking",
    "ranking_of_steps",
    "rule_rows",
    "rulecosi_rules",
    "rulefit_both",
    "rulefit_rules",
    "same_rows",
    "scored",
    "separate",
    "shared_rows",
    "skope_rules",
    "told",
    "tree_both",
    "tree_rules",
    "wilson_lower",
]

#: The shares of the held-out rows a list is read at.
COVERAGES = (0.01, 0.02, 0.05, 0.10)
#: The depths the two tree baselines are fitted at.
TREE_DEPTHS = (3, 4, 5, 6)
#: The numbers of rules RuleFit is asked for.
RULEFIT_SIZES = (30, 100)
#: The fewest training rows a tree baseline's leaf holds.
MIN_LEAF = 30


@dataclass(frozen=True)
class RuleList:
    """An ordered list of rules: its name, each rule's text and the rows it flags (training and held-out), and how
    many conditions each rule has."""

    method: str
    texts: list[str]
    train: np.ndarray           # (rules, training rows) of bool
    test: np.ndarray            # (rules, held-out rows) of bool
    conditions: list[int]


@dataclass(frozen=True)
class ReadableModel:
    """A method read as a model that decides every row: the class it gives each training and each held-out row
    (1 for the positive class), and what a person reads to follow it: how many rules, and how many conditions in
    all of them together (for a method that adds weighted terms, its terms). ``texts`` are its rules, the
    conditions of each joined by " and ", with " => <class>" after them when the rule names one. ``apply_s`` is the
    seconds it took to decide the held-out rows, when that was timed. ``scores_test`` is the score it gives each
    held-out row for the positive class, when the method gives one beside its decision (:func:`scored`)."""

    method: str
    decides_train: np.ndarray   # (training rows,) of 0 / 1
    decides_test: np.ndarray    # (held-out rows,) of 0 / 1
    rules: int
    conditions: int
    texts: list[str]
    apply_s: float | None = None
    scores_test: np.ndarray | None = None


#: The texts a list writes for a rule without a condition: every row, or the rows no other rule took.
NO_CONDITION = ("(every row)", "(none of the list's other rules)", "else")


def timed(work: Callable[[], Any]) -> tuple[Any, float]:
    """What ``work`` returns, and its seconds."""
    started = time.perf_counter()
    return work(), time.perf_counter() - started


def uniqueness(texts: Sequence[str]) -> float | None:
    """The share of a list's conditions that are not repeats: distinct conditions over all conditions, counted over
    every rule (the UNIQ of the RuleCOSI+ article; 1 when no condition is written twice). None for a list without a
    condition."""
    bodies = [text.split(" => ")[0] for text in texts]
    conditions = [" ".join(condition.strip(" ()").split())
                  for body in bodies if body not in NO_CONDITION
                  for condition in re.split(r"\s+and\s+", body)]
    return len(set(conditions)) / len(conditions) if conditions else None


def class_rules(texts: Sequence[str]) -> int:
    """The rules of a list that carry a condition and decide the class: what the list says about the class itself. A
    list with none names the class only in its last line, as the rows its rules for the other class leave."""
    parted = (text.rpartition(" => ") for text in texts)
    return sum(body not in NO_CONDITION and decided.strip() == "1" for body, _, decided in parted)


def wilson_lower(hits: np.ndarray, rows: np.ndarray, z: float = 1.96) -> np.ndarray:
    """The lower bound of the Wilson interval of ``hits / rows`` (0 where no row)."""
    hits, rows = np.asarray(hits, dtype=float), np.asarray(rows, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = hits / rows
        centre = p + z * z / (2 * rows)
        spread = z * np.sqrt(p * (1 - p) / rows + z * z / (4 * rows * rows))
        low = (centre - spread) / (1 + z * z / rows)
    return np.where(rows > 0, low, 0.0)


def _ordered(method: str, texts: Sequence[str], train: np.ndarray, test: np.ndarray, conditions: Sequence[int],
             y_train: np.ndarray) -> RuleList:
    """The rules that flag a training row, ordered by the lower bound of their training precision."""
    rows = train.sum(axis=1)
    keep = np.flatnonzero(rows > 0)
    low = wilson_lower((train[keep] & (y_train == 1)).sum(axis=1), rows[keep])
    order = keep[np.argsort(-low, kind="stable")]
    return RuleList(method, [texts[i] for i in order], train[order], test[order], [conditions[i] for i in order])


def most_precise_first(method: str, texts: Sequence[str], train: np.ndarray, test: np.ndarray,
                       conditions: Sequence[int], y_train: np.ndarray) -> RuleList:
    """Any method's rules (``train`` and ``test``: rules by rows) as a list in the order every list here is read
    in: by the lower bound of each rule's precision on the training rows."""
    return _ordered(method, list(texts), np.asarray(train, dtype=bool), np.asarray(test, dtype=bool),
                    list(conditions), np.asarray(y_train))


def _leaf_rules(tree: Any, names: Sequence[str]) -> dict[int, tuple[str, int]]:
    """``{leaf: (the conditions on its path, how many)}`` of a fitted scikit-learn tree."""
    t = tree.tree_
    out: dict[int, tuple[str, int]] = {}

    def walk(node: int, path: list[str]) -> None:
        if t.children_left[node] == -1:
            out[node] = (" and ".join(path) or NO_CONDITION[0], len(path))
            return
        name, cut = names[t.feature[node]], t.threshold[node]
        walk(t.children_left[node], [*path, f"{name} <= {cut:.4g}"])
        walk(t.children_right[node], [*path, f"{name} > {cut:.4g}"])

    walk(0, [])
    return out


def tree_rules(method: str, X_train: pd.DataFrame, fit_on: np.ndarray, y_train: np.ndarray, X_test: pd.DataFrame, *,
               depth: int, seed: int, classify: bool) -> RuleList:
    """The leaves of a tree of ``depth`` fitted to ``fit_on`` (the labels with ``classify``, else the model's
    scores), as rules for the positive class."""
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    kind = DecisionTreeClassifier if classify else DecisionTreeRegressor
    tree = kind(max_depth=depth, min_samples_leaf=MIN_LEAF, random_state=seed).fit(X_train, fit_on)
    rules = _leaf_rules(tree, list(X_train.columns))
    leaves = sorted(rules)
    in_train, in_test = tree.apply(X_train), tree.apply(X_test)
    return _ordered(f"{method} depth {depth}", [rules[leaf][0] for leaf in leaves],
                    np.stack([in_train == leaf for leaf in leaves]), np.stack([in_test == leaf for leaf in leaves]),
                    [rules[leaf][1] for leaf in leaves], y_train)


def rulefit_rules(X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame, *, max_rules: int,
                  seed: int) -> RuleList:
    """RuleFit's rules with a positive weight. The column names must be Python names: each rule is evaluated as an
    expression over the frame."""
    from imodels import RuleFitClassifier

    model = RuleFitClassifier(max_rules=max_rules, random_state=seed).fit(X_train, y_train)
    terms = model._get_rules()                    # imodels' own table of the fitted terms
    terms = terms[(terms["type"] == "rule") & (terms["coef"] > 0)]
    texts = [str(rule) for rule in terms["rule"]]
    if not texts:
        empty = np.zeros((0, 0), dtype=bool)
        return RuleList(f"rulefit {max_rules} rules", [], empty.reshape(0, len(X_train)),
                        empty.reshape(0, len(X_test)), [])
    return _ordered(f"rulefit {max_rules} rules", texts,
                    np.stack([X_train.eval(rule).to_numpy(dtype=bool) for rule in texts]),
                    np.stack([X_test.eval(rule).to_numpy(dtype=bool) for rule in texts]),
                    [rule.count(" and ") + 1 for rule in texts], y_train)


class NotApplicable(Exception):
    """A rule library cannot read this model, or is not installed: the reason is recorded, not raised further."""


def _empty(method: str, X_train: pd.DataFrame, X_test: pd.DataFrame) -> RuleList:
    return RuleList(method, [], np.zeros((0, len(X_train)), dtype=bool), np.zeros((0, len(X_test)), dtype=bool), [])


#: skope-rules' settings in both evaluations (``rule_libraries.skope_rules`` too): 30 trees of depth 4, a rule kept
#: at a precision of 0.3 and a recall of 0.005 on the rows its tree did not see.
SKOPE_RULES_SETTINGS: dict[str, Any] = {"n_estimators": 30, "max_depth": 4, "precision_min": 0.3, "recall_min": 0.005}


def skope_rules(model: Any, X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame, *,
                seed: int) -> RuleList:
    """skope-rules' rules for the positive class, from trees it fits itself (``model`` is not read). The column
    names must be Python names: each rule is evaluated as an expression over the frame."""
    try:
        from imodels import SkopeRulesClassifier
    except ImportError as exc:
        raise NotApplicable("imodels is not installed") from exc
    fitted = SkopeRulesClassifier(**SKOPE_RULES_SETTINGS, random_state=seed).fit(X_train, y_train)
    texts = [str(rule.rule) for rule in fitted.rules_]
    if not texts:
        return _empty("skope-rules", X_train, X_test)
    return _ordered("skope-rules", texts,
                    np.stack([X_train.eval(rule).to_numpy(dtype=bool) for rule in texts]),
                    np.stack([X_test.eval(rule).to_numpy(dtype=bool) for rule in texts]),
                    [rule.count(" and ") + 1 for rule in texts], y_train)


#: The fitted ensembles RuleCOSI+ takes (its ``_validate_and_create_base_ensemble``).
_RULECOSI_READS = frozenset({"BaggingClassifier", "RandomForestClassifier", "GradientBoostingClassifier",
                             "XGBClassifier", "LGBMClassifier", "CatBoostClassifier"})


def rulecosi_rules(model: Any, X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame, *,
                   seed: int) -> RuleList:
    """RuleCOSI+'s list for the fitted ``model``, read as the library applies it: a row belongs to the first rule
    that covers it. The rules that predict the positive class, each with the rows that reach it."""
    try:
        from rulecosi import RuleCOSIClassifier
    except ImportError as exc:
        raise NotApplicable("rulecosi is not installed (pip install "
                            "git+https://github.com/jobregon1212/rulecosi)") from exc
    if type(model).__name__ not in _RULECOSI_READS:
        raise NotApplicable(f"RuleCOSI+ does not read a {type(model).__name__}")
    if not all(pd.api.types.is_numeric_dtype(kind) for kind in X_train.dtypes):
        raise NotApplicable("RuleCOSI+ reads numeric columns only: this model was trained on categorical columns")
    names = [str(c) for c in X_train.columns]
    combined = RuleCOSIClassifier(base_ensemble=model, metric="f1", column_names=names, random_state=seed)
    combined.fit(X_train.to_numpy(dtype=float), np.asarray(y_train))
    texts, conditions, in_train, in_test = [], [], [], []
    free_train, free_test = np.ones(len(X_train), dtype=bool), np.ones(len(X_test), dtype=bool)
    arrays = X_train.to_numpy(dtype=float), X_test.to_numpy(dtype=float)
    for rule in combined.simplified_ruleset_.rules:
        covers = [rule.predict(rows)[1] for rows in arrays]
        if int(np.asarray(rule.y).ravel()[0]) == 1:
            body = " and ".join(sorted(str(pair[1]) for pair in rule.A)) or "(none of the list's other rules)"
            texts.append(body)
            conditions.append(len(rule.A))
            in_train.append(covers[0] & free_train)
            in_test.append(covers[1] & free_test)
        free_train, free_test = free_train & ~covers[0], free_test & ~covers[1]
    if not texts:
        return _empty("RuleCOSI+", X_train, X_test)
    return _ordered("RuleCOSI+", texts, np.stack(in_train), np.stack(in_test), conditions, y_train)


#: The rule libraries compared when installed: ``{name in the tables: (the function that gives its list, whether
#: it reads the fitted model)}``. One that does not read the model fits its own trees on the training rows.
LIBRARIES = {"skope-rules": (skope_rules, False), "RuleCOSI+": (rulecosi_rules, True)}


def curve(flags: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """After each rule of an ordered list (``flags``: rules by rows), the rows flagged so far: their share of all
    rows (``coverage``), their ``precision`` and their ``recall``."""
    y = np.asarray(y) == 1
    flags = np.asarray(flags, dtype=bool).reshape(-1, len(y))
    flagged = np.logical_or.accumulate(flags, axis=0)
    n = flagged.sum(axis=1)
    hits = (flagged & y).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(n > 0, hits / n, np.nan)
    return pd.DataFrame({"rules": np.arange(1, len(n) + 1), "coverage": n / len(y), "precision": precision,
                         "recall": hits / max(int(y.sum()), 1)})


def at_coverage(points: pd.DataFrame, coverage: float) -> dict[str, float] | None:
    """A list read at exactly ``coverage``: that share of the rows flagged (``points``: :func:`curve`'s frame, or any
    frame with its columns). The list is taken from the top; when its next rule would flag more rows than the share
    allows, a part of that rule's new rows is taken, at the precision the rule has on them, which is the straight
    line between the two points of the curve. None when the whole list flags fewer rows than ``coverage``: a list
    cannot be read past its end."""
    if points.empty or float(points["coverage"].iloc[-1]) + 1e-12 < coverage:
        return None
    reached = np.concatenate([[0.0], points["coverage"].to_numpy(dtype=float)])
    found = np.concatenate([[0.0], points["recall"].to_numpy(dtype=float)])       # the positives found so far
    hits = np.concatenate([[0.0], (points["precision"].fillna(0.0) * points["coverage"]).to_numpy(dtype=float)])
    used = int(np.searchsorted(reached[1:], coverage - 1e-12)) + 1               # rules read, the last maybe in part
    return {"rules": used, "coverage": coverage, "precision": float(np.interp(coverage, reached, hits)) / coverage,
            "recall": float(np.interp(coverage, reached, found))}


def model_reference(scores: np.ndarray, y: np.ndarray, coverage: float) -> dict[str, float]:
    """The model itself at ``coverage``: the rows with the highest scores. What no rule list of the model's own
    columns is expected to beat, and how far a readable list is from it."""
    y = np.asarray(y) == 1
    k = max(round(coverage * len(y)), 1)
    top = np.argsort(-np.asarray(scores), kind="stable")[:k]
    hits = int(y[top].sum())
    return {"rules": 0, "coverage": k / len(y), "precision": hits / k, "recall": hits / max(int(y.sum()), 1)}


def model_precisions(scores: np.ndarray, y: np.ndarray) -> list[float]:
    """The model read as a list about the class: the precision of its highest scores when they hold each hundredth
    of the positive rows, from 1% to all of them. A list's precision is set against the model's at the share of the
    class the list finds (:func:`model_at`): a list that finds more of the class is less precise, as the model
    itself is, so two precisions say which list is better only at the same share. Empty without a positive row."""
    y = np.asarray(y) == 1
    hits = np.cumsum(y[np.argsort(-np.asarray(scores), kind="stable")])
    if not len(hits) or not hits[-1]:
        return []
    k = np.searchsorted(hits, np.arange(1, 101) / 100 * hits[-1] - 1e-9) + 1
    return [float(v) for v in hits[k - 1] / k]


def model_at(precisions: Sequence[float], found: float) -> float:
    """The model's precision (:func:`model_precisions`) when it has found the share ``found`` of the class: the
    straight line between the two hundredths ``found`` lies between."""
    if not len(precisions) or not found > 0:
        return float("nan")
    return float(np.interp(found, np.arange(1, len(precisions) + 1) / len(precisions), precisions))


def about(one: RuleList, y_train: np.ndarray, y_test: np.ndarray) -> dict[str, float]:
    """What a list is about. Its target rules are the rules that say "the positive class": at least half of the
    training rows a rule flags are positive. A tree's other leaves describe the rows of the other class. Returned:
    how many rules and target rules the list has; what the target rules flag together on the held-out rows (their
    share of the rows, the precision there, and the share of the positives they reach); and how alike two target
    rules are (``shared_rows``: over the pairs of target rules, the mean of the held-out rows both flag as a share
    of the rows either flags, which is 0 for the leaves of one tree)."""
    y_train, y_test = np.asarray(y_train) == 1, np.asarray(y_test) == 1
    hits, rows = (one.train & y_train).sum(axis=1), one.train.sum(axis=1)
    target = np.flatnonzero((rows > 0) & (2 * hits >= rows))
    flags = one.test[target].astype(np.float32)
    together = flags.any(axis=0) if len(target) else np.zeros(len(y_test), dtype=bool)
    shared = shared_rows(flags)
    return {"rules": len(one.texts), "target_rules": len(target), "coverage_test": float(together.mean()),
            "precision_test": float(y_test[together].mean()) if together.any() else np.nan,
            "recall_test": float((together & y_test).sum()) / max(int(y_test.sum()), 1), "shared_rows": shared}


def rule_rows(one: RuleList, y_train: np.ndarray, y_test: np.ndarray) -> pd.DataFrame:
    """A row per rule of a list, in the list's order: its text, how many conditions it has, and the rows it flags
    with their precision, on the training and on the held-out rows."""
    y_train, y_test = np.asarray(y_train) == 1, np.asarray(y_test) == 1
    rows_train, rows_test = one.train.sum(axis=1), one.test.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision_train = np.where(rows_train > 0, (one.train & y_train).sum(axis=1) / rows_train, np.nan)
        precision_test = np.where(rows_test > 0, (one.test & y_test).sum(axis=1) / rows_test, np.nan)
    return pd.DataFrame({"method": one.method, "rank": np.arange(1, len(one.texts) + 1), "text": one.texts,
                         "conditions": one.conditions, "rows_train": rows_train, "precision_train": precision_train,
                         "rows_test": rows_test, "precision_test": precision_test})


def apart(one: RuleList, y_train: np.ndarray, *, top: int = 8, shared: float = 0.1) -> RuleList:
    """The ``top`` most precise rules of a list that share few rows with one another: the list is read by the lower
    bound of each rule's precision on the training rows, and a rule is taken when the training rows it shares with
    every rule already taken are at most ``shared`` of the rows either flags. A way to look at a large set of
    independent rules: its most precise rules are often slices of one group of rows, and this shows the others."""
    ordered = _ordered(one.method, one.texts, one.train, one.test, one.conditions, np.asarray(y_train))
    taken: list[int] = []
    for i, flags in enumerate(ordered.train):
        if all((flags & ordered.train[j]).sum() <= shared * (flags | ordered.train[j]).sum() for j in taken):
            taken.append(i)
            if len(taken) == top:
                break
    return RuleList(one.method, [ordered.texts[i] for i in taken], ordered.train[taken], ordered.test[taken],
                    [ordered.conditions[i] for i in taken])


# ---- the measures of rules_tables.py: what a reader of rules pays and gets -------------------------------------

def _class_score(model: Any, X_test: Any) -> np.ndarray:
    """A fitted classifier's probability of the positive class (1) for each held-out row."""
    return np.asarray(model.predict_proba(X_test))[:, list(model.classes_).index(1)]


def tree_both(X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame, *, depth: int,
              seed: int) -> tuple[RuleList, ReadableModel]:
    """A tree of ``depth`` fitted to the labels, read twice: its leaves as rules for the positive class
    (:func:`tree_rules`), and the tree as a model that decides every row, a rule per leaf."""
    from sklearn.tree import DecisionTreeClassifier

    tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=MIN_LEAF, random_state=seed).fit(X_train, y_train)
    rules = _leaf_rules(tree, list(X_train.columns))
    leaves = sorted(rules)
    in_train, in_test = tree.apply(X_train), tree.apply(X_test)
    method = f"tree on the labels depth {depth}"
    listed = _ordered(method, [rules[leaf][0] for leaf in leaves], np.stack([in_train == leaf for leaf in leaves]),
                      np.stack([in_test == leaf for leaf in leaves]), [rules[leaf][1] for leaf in leaves], y_train)
    decides_test, apply_s = timed(lambda: tree.predict(X_test).astype(int))
    model = ReadableModel(method, tree.predict(X_train).astype(int), decides_test, len(leaves),
                          int(sum(rules[leaf][1] for leaf in leaves)), [rules[leaf][0] for leaf in leaves], apply_s,
                          _class_score(tree, X_test))
    return listed, model


def rulefit_both(X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame, *, max_rules: int,
                 seed: int) -> tuple[RuleList, ReadableModel]:
    """RuleFit read twice: its rules with a positive weight as rules for the positive class (:func:`rulefit_rules`),
    and RuleFit as the model it is. Its terms are weighted and added, not read one at a time: ``rules`` counts
    every term with a weight (rules and single columns), ``conditions`` the conditions of those rules plus one per
    single column."""
    from imodels import RuleFitClassifier

    method = f"rulefit {max_rules} rules"
    model = RuleFitClassifier(max_rules=max_rules, random_state=seed).fit(X_train, y_train)
    terms = model._get_rules()                    # imodels' own table of the fitted terms
    used = terms[terms["coef"] != 0]
    positive = [str(rule) for rule in terms[(terms["type"] == "rule") & (terms["coef"] > 0)]["rule"]]
    if positive:
        listed = _ordered(method, positive,
                          np.stack([X_train.eval(rule).to_numpy(dtype=bool) for rule in positive]),
                          np.stack([X_test.eval(rule).to_numpy(dtype=bool) for rule in positive]),
                          [rule.count(" and ") + 1 for rule in positive], y_train)
    else:
        listed = _empty(method, X_train, X_test)
    conditions = int(sum(str(rule).count(" and ") + 1 if kind == "rule" else 1
                         for rule, kind in zip(used["rule"], used["type"], strict=True)))
    decides_test, apply_s = timed(lambda: np.asarray(model.predict(X_test)).astype(int))
    decides = ReadableModel(method, np.asarray(model.predict(X_train)).astype(int), decides_test, len(used),
                            conditions, [str(rule) for rule in used["rule"]], apply_s, _class_score(model, X_test))
    return listed, decides


def about_class(one: RuleList, y_train: np.ndarray) -> RuleList:
    """The rules of a list that are about the positive class: those whose training rows hold a larger share of
    positives than the training rows as a whole. A tree splits every row, so most of its leaves describe the other
    class; this keeps the leaves a reader looking for the class would read."""
    positives = np.asarray(y_train) == 1
    rows = one.train.sum(axis=1)
    keep = np.flatnonzero((one.train & positives).sum(axis=1) > rows * positives.mean())
    return RuleList(one.method, [one.texts[i] for i in keep], one.train[keep], one.test[keep],
                    [one.conditions[i] for i in keep])


def information(split: np.ndarray, y: np.ndarray) -> float:
    """How much of the uncertainty about the class a two-way split of the rows removes: the mutual information
    between ``split`` (a row is flagged or not) and the class, as a share of the entropy of the class. 0 for a
    split that flags rows at random, 1 for one that separates the classes."""
    split, y = np.asarray(split, dtype=bool), np.asarray(y) == 1
    n = len(y)

    def entropy(positives: int, rows: int) -> float:
        if rows == 0 or positives in (0, rows):
            return 0.0
        p = positives / rows
        return float(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)))

    whole = entropy(int(y.sum()), n)
    if whole == 0.0:
        return 0.0
    inside, outside = int(split.sum()), int((~split).sum())
    left = (inside / n) * entropy(int(y[split].sum()), inside) + (outside / n) * entropy(int(y[~split].sum()), outside)
    return (whole - left) / whole


#: The numbers of conditions read at which :func:`told` reads a list.
READ = (10, 30, 100)


def told(one: RuleList, y_test: np.ndarray) -> dict[int, float]:
    """What a list tells about the class per condition read: for each number of conditions of :data:`READ`, the
    :func:`information` of the rules that fit in it, read from the top (a whole rule or none of it). 0 when the
    first rule alone is longer."""
    read = np.cumsum(one.conditions)
    flagged = np.logical_or.accumulate(np.asarray(one.test, dtype=bool).reshape(len(one.texts), -1), axis=0)
    out = {}
    for conditions in READ:
        rules = int(np.searchsorted(read, conditions, side="right"))
        out[conditions] = information(flagged[rules - 1], y_test) if rules else 0.0
    return out


#: The shares of the positive class a list is asked to find (:func:`needed`).
SHARES = (0.25, 0.50, 0.75)


def needed(one: RuleList, y_test: np.ndarray, share: float) -> dict[str, float] | None:
    """How much of a list has to be read to find ``share`` of the positive held-out rows: the rules, the conditions
    in them, the precision of the rows they flag and the share of the positive rows those hold (``found``: at least
    ``share``, and well over it when one broad rule is enough). None when the whole list finds less. Two lists read
    this way stand at different shares of the class, so their precisions are compared through the model's own at
    each list's ``found`` (:func:`model_at`), not with each other."""
    points = curve(one.test, y_test)
    reached = np.flatnonzero(points["recall"].to_numpy() >= share - 1e-12)
    if not len(reached):
        return None
    k = int(reached[0])
    return {"rules": k + 1, "conditions": int(np.sum(one.conditions[:k + 1])),
            "precision": float(points["precision"].iloc[k]), "found": float(points["recall"].iloc[k])}


#: parleml-mli's two extra settings of its lists about one class, by the name each has as a check of
#: ``rules_tables.py`` and in the report: the arguments of ``RulesConfig`` that differ from the defaults. A minimal
#: precision below the class share is read by the library as the class share itself.
SETTINGS: dict[str, dict[str, float]] = {"strict": {"min_precision": 0.5}, "permissive": {"min_precision": 0.0}}


def ranking_of_steps(rows: Sequence[int], hits: Sequence[int], all_rows: int, positives: int) -> dict[str, float]:
    """How well a ranking of ``all_rows`` held-out rows, ``positives`` of them of the class, finds the class, when
    the ranking comes in steps of tied rows: ``rows`` and ``hits`` give each step's rows and the rows of the class
    among them, best step first, and every row in no step is tied last. ``average_precision`` is the area under the
    precision-recall curve as scikit-learn's ``average_precision_score`` computes it: a step of tied rows is one
    point of the curve, with the precision of all the rows down to it. A random ranking scores the class share, so
    ``average_precision_gain`` is the value less that share. ``list_auc`` is the area under the ROC curve (0.5 for a
    random ranking). Nothing when the held-out rows hold one class only."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    if not 0 < positives < all_rows:
        return {}
    in_class = np.array([*hits, positives - sum(hits)], dtype=float)
    others = np.array([*rows, all_rows - sum(rows)], dtype=float) - in_class
    # A step is two entries with one score: its rows of the class and its other rows, each weighted by their number.
    score = np.tile(-np.arange(len(in_class), dtype=float), 2)
    is_class, weight = np.repeat([1, 0], len(in_class)), np.concatenate([in_class, others])
    held = weight > 0
    asked = {"y_true": is_class[held], "y_score": score[held], "sample_weight": weight[held]}
    value = float(average_precision_score(**asked))
    return {"average_precision": value, "average_precision_gain": value - positives / all_rows,
            "list_auc": float(roc_auc_score(**asked))}


def ranking(one: RuleList, y_test: np.ndarray) -> dict[str, float]:
    """A list about the class read as a ranking of the held-out rows (:func:`ranking_of_steps`), the same way for
    every method: a row's place is the place of the first rule of the list that flags it. The rows of one rule are
    tied, and the rows no rule flags are tied last. Every list is in an order fixed before the held-out rows are
    seen, so in a set of independent rules the first rule that flags a row is the best one that does. A list
    without a rule ties every row, which is a random ranking."""
    y = np.asarray(y_test) == 1
    flags = np.asarray(one.test, dtype=bool).reshape(len(one.texts), len(y))
    first = np.where(flags.any(axis=0), flags.argmax(axis=0), len(flags)) if len(flags) else np.zeros(len(y), int)
    rows, hits = (np.bincount(first[of], minlength=len(flags) + 1)[:len(flags)] for of in (slice(None), y))
    return ranking_of_steps(rows.tolist(), hits.tolist(), len(y), int(y.sum()))


def adds(one: RuleList, y_test: np.ndarray, *, top: int = 10) -> list[float]:
    """For each of the first ``top`` rules: the share of the positive held-out rows it finds that the rules above
    it did not."""
    recall = curve(one.test, y_test)["recall"].to_numpy()[:top]
    return [float(v) for v in np.diff(np.concatenate([[0.0], recall]))]


def shared_rows(flags: np.ndarray) -> float:
    """How alike the rules of a list are: over the pairs of rules, the rows both flag as a share of the rows either
    flags, averaged. Not a number for fewer than two rules."""
    flags = np.asarray(flags, dtype=np.float32)
    if len(flags) < 2:
        return float("nan")
    both, size = flags @ flags.T, flags.sum(axis=1)
    either = size[:, None] + size[None, :] - both
    pairs = np.triu_indices(len(flags), k=1)
    seen = either[pairs] > 0
    return float((both[pairs][seen] / either[pairs][seen]).mean()) if seen.any() else float("nan")


def kept(one: RuleList, y_train: np.ndarray, y_test: np.ndarray) -> dict[str, float] | None:
    """Whether a list gives on new rows what it showed where it was found. The list is read from the top until it
    flags as many training rows as half the positives there; returned are the precision of those rows, the
    precision of the held-out rows the same rules flag, and the change in points. None when the whole list flags
    fewer training rows."""
    y_train, y_test = np.asarray(y_train) == 1, np.asarray(y_test) == 1
    train = np.logical_or.accumulate(np.asarray(one.train, dtype=bool).reshape(len(one.texts), -1), axis=0)
    enough = np.flatnonzero(train.sum(axis=1) >= 0.5 * y_train.sum())
    if not len(enough):
        return None
    k = int(enough[0])
    test = np.asarray(one.test, dtype=bool)[:k + 1].any(axis=0)
    before = float(y_train[train[k]].mean())
    after = float(y_test[test].mean()) if test.any() else float("nan")
    return {"rules": k + 1, "precision_train": before, "precision_test": after, "points": 100 * (after - before)}


def columns_used(texts: Sequence[str], names: Sequence[str]) -> int:
    """How many of the columns ``names`` the rules ``texts`` mention."""
    words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", " ".join(texts)))
    return sum(1 for name in names if name in words)


def best_ten(one: RuleList, y_train: np.ndarray, y_test: np.ndarray, names: Sequence[str]) -> dict[str, float]:
    """A list's ten best rules (its first ten: every list is ordered by the lower bound of training precision),
    each measured by itself on the held-out rows. ``lift``: how many times more frequent the positive class is
    among the rows a rule flags than in the table (the median of the ten, and the weakest; a rule that flags no
    held-out row has none). ``reach``: the share of the positives a rule flags (median). ``promise_kept``: how many
    of the ten have a held-out precision at or above the lower bound they showed on the training rows.
    ``shared_rows``, ``columns`` and ``together`` say how different the ten are: the rows two rules share
    (:func:`shared_rows`), the columns the ten use, and the share of the positives the ten flag together."""
    y_train, y_test = np.asarray(y_train) == 1, np.asarray(y_test) == 1
    train, test = np.asarray(one.train, dtype=bool)[:10], np.asarray(one.test, dtype=bool)[:10]
    out: dict[str, float] = {"rules": len(test)}
    if not len(test):
        return out
    rows, hits = test.sum(axis=1), (test & y_test).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(rows > 0, hits / rows, np.nan)
    lift = precision / y_test.mean()
    promised = wilson_lower((train & y_train).sum(axis=1), train.sum(axis=1))
    out.update({
        "measured": int((rows > 0).sum()),
        "lift_median": float(np.nanmedian(lift)) if (rows > 0).any() else float("nan"),
        "lift_weakest": float(np.nanmin(lift)) if (rows > 0).any() else float("nan"),
        "reach_median": float(np.median(hits / max(int(y_test.sum()), 1))),
        "promise_kept": int(((rows > 0) & (precision >= promised)).sum()),
        "shared_rows": shared_rows(test), "columns": columns_used(one.texts[:10], names),
        "together": float((test.any(axis=0) & y_test).sum() / max(int(y_test.sum()), 1)),
        "conditions_per_rule": float(np.mean(one.conditions[:10])),
    })
    return out


def separate(one: RuleList, y_train: np.ndarray, y_test: np.ndarray, *, shared: float = 0.1) -> int:
    """How many separate things a list has to say: its rules are read best first, a rule is taken when it shares at
    most ``shared`` of its rows with every rule already taken (:func:`apart`), and the count is of the taken rules
    whose held-out precision is above the share of positives in the held-out rows."""
    if not one.texts:
        return 0
    taken = apart(one, y_train, top=len(one.texts), shared=shared)
    y_test = np.asarray(y_test) == 1
    rows, hits = taken.test.sum(axis=1), (taken.test & y_test).sum(axis=1)
    return int(((rows > 0) & (hits > rows * y_test.mean())).sum())


def scored(scores: np.ndarray, y_test: np.ndarray) -> dict[str, float]:
    """A method read as a scoring model on the held-out rows, which F1 at the method's own cut does not show:
    how well its scores rank (``auc``, and ``average_precision``, the area under the precision-recall curve, which
    says more than the AUC when the class is rare), how good they are as probabilities (``log_loss``, scores kept
    inside 0.000001 of 0 and 1), and the F1 when it flags as many rows as the class holds, highest scores first
    (``f1_at_share``; rows with the same score are taken in a fixed random order). At that point precision and
    recall are equal, so two methods are compared at the same number of flagged rows, whatever cut each one uses
    by itself. Nothing when the held-out rows hold one class only."""
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

    y, scores = np.asarray(y_test) == 1, np.asarray(scores, dtype=float)
    if not 0 < y.sum() < len(y):
        return {}
    order = np.lexsort((np.random.default_rng(0).random(len(scores)), -scores))
    hits = int(y[order[: int(y.sum())]].sum())
    return {"auc": float(roc_auc_score(y, scores)), "average_precision": float(average_precision_score(y, scores)),
            "f1_at_share": float(hits / y.sum()),
            "log_loss": float(log_loss(y, np.clip(scores, 1e-6, 1 - 1e-6), labels=[False, True]))}


def decided(model: ReadableModel, y_test: np.ndarray, model_decides: np.ndarray | None = None,
            leaves: int | None = None) -> dict[str, float]:
    """A readable model on the held-out rows: the F1 of the positive class, the balanced accuracy, what its
    decision tells about the class (:func:`information`), its size, and the share of its conditions that are not
    repeats (``uniq``, :func:`uniqueness`). Given the decisions of the model it retells: the share of rows where
    the two agree. Given the leaves of that model's trees: the share of them the list does without (``redu``, the
    rule reduction rate of the RuleCOSI+ article: one less the list's rules over the rules the trees read as).
    When the method was timed, the microseconds it takes to decide one row. When it gives a score: what the
    score is worth (:func:`scored`)."""
    y, said = np.asarray(y_test) == 1, np.asarray(model.decides_test) == 1
    tp, fn, fp, tn = (said & y).sum(), (~said & y).sum(), (said & ~y).sum(), (~said & ~y).sum()
    recall, specificity = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    out = {"f1": float(2 * tp / max(2 * tp + fp + fn, 1)), "balanced_accuracy": float((recall + specificity) / 2),
           "information": information(said, y), "rules": model.rules, "conditions": model.conditions}
    uniq = uniqueness(model.texts)
    if uniq is not None:
        out["uniq"] = uniq
    if model_decides is not None:
        out["agreement"] = float((said == (np.asarray(model_decides) == 1)).mean())
    if leaves:
        out["redu"] = 1.0 - model.rules / leaves
    if model.apply_s is not None and len(y):
        out["apply_us_per_row"] = 1e6 * model.apply_s / len(y)
    if model.scores_test is not None:
        out.update(scored(model.scores_test, y_test))
    return out


def same_rows(one: np.ndarray, other: np.ndarray) -> float:
    """How alike two runs of a method are: the held-out rows both flag as a share of the rows either flags (1 when
    neither flags a row)."""
    one, other = np.asarray(one, dtype=bool), np.asarray(other, dtype=bool)
    either = int((one | other).sum())
    return float((one & other).sum() / either) if either else 1.0
