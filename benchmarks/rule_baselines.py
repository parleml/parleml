# SPDX-License-Identifier: MIT
"""The rule lists ``explain_models.py`` compares parleml-mli's rules with, and the one measure they share.

Common ways to get readable rules for the positive class, each fitted on the training rows only. Three need
nothing but scikit-learn and imodels:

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

A third, ruleopt (RUX: leaves of the fitted ensemble chosen by a linear program), is not here: its release 1.2.1
stops on Windows with NumPy 2 inside its compiled solver ("Buffer dtype mismatch, expected 'long' but got 'long
long'"), and its release for NumPy 1 needs a scikit-learn that cannot read this run's models (tried 2026-12-07).

A method gives an ordered list of rules. Every list is ordered the same way, by the lower bound of each rule's
precision on the training rows (Wilson, 95%), so a rule that looks precise on a handful of rows does not lead the
list. The measure (:func:`curve`) reads the list from the top: after each rule, the rows any rule so far flags are the
list's positives, and their share of all rows (coverage), their precision and their recall are taken on the training
rows and on the held-out rows. Two lists are compared at equal held-out coverage (:func:`at_coverage`): exactly the
same number of rows flagged, so the precision says which list flags the better rows.

The baselines get the settings that favour them: each is fitted at several sizes (:data:`TREE_DEPTHS`,
:data:`RULEFIT_SIZES`) and all of them are recorded, so a reader takes each one at its best.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["COVERAGES", "LIBRARIES", "RULEFIT_SIZES", "TREE_DEPTHS", "NotApplicable", "RuleList", "about",
           "apart", "at_coverage", "curve", "model_reference", "most_precise_first", "rule_rows", "rulecosi_rules",
           "rulefit_rules", "skope_rules", "tree_rules", "wilson_lower"]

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
            out[node] = (" and ".join(path) or "(every row)", len(path))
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


def skope_rules(model: Any, X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame, *,
                seed: int) -> RuleList:
    """skope-rules' rules for the positive class, from trees it fits itself (``model`` is not read). The column
    names must be Python names: each rule is evaluated as an expression over the frame."""
    try:
        from imodels import SkopeRulesClassifier
    except ImportError as exc:
        raise NotApplicable("imodels is not installed") from exc
    fitted = SkopeRulesClassifier(n_estimators=30, max_depth=4, precision_min=0.3, recall_min=0.005,
                                  random_state=seed).fit(X_train, y_train)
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
    shared = np.nan
    if len(target) > 1:
        both, size = flags @ flags.T, flags.sum(axis=1)
        either = size[:, None] + size[None, :] - both
        pairs = np.triu_indices(len(target), k=1)
        seen = either[pairs] > 0
        shared = float((both[pairs][seen] / either[pairs][seen]).mean()) if seen.any() else np.nan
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
