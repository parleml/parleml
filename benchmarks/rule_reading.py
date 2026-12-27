# SPDX-License-Identifier: MIT
"""One shape for a rule list of any method, and the measures ``rules_side_by_side.py`` takes of it.

Every list, whoever made it, is written as the same plain record and goes through the same functions, so a number means
the same thing for every method:

    {"rules": [{"when": [["PAY_0", ">", 1.5], ["LIMIT_BAL", "<=", 140000.0]], "then": 1}, ...], "otherwise": 0}

The first rule whose conditions all hold decides the row; a row no rule decides is "otherwise". 1 is the class the
list is about. A bound may carry a fourth entry, true when a missing number meets it too (``["age", "<=", 60, true]``),
and on a category column it is ``["job", "in", ["student", "retired"]]`` or ``"not in"``. The leaves of a tree are
rules like any other: each row is in exactly one, so nothing is left over.

**What counts as one condition** (:func:`conditions`): everything a rule says about one column. ``a > 3 and a > 5`` is
one condition (the tighter one), and so is the range ``3 < a <= 9``.

**A condition that can go at no loss** (:func:`removable`): drop one condition of one rule, leave the rest of the list
as it is, and let the list decide the held-out rows again. The condition is removable when the share of rows on which
the list gives the model's own decision falls by less than a tolerance. A rule whose only condition is dropped is taken
out.
Each condition is tried alone, on the full list. Because two near-copies are each removable while the other stands,
:func:`removable_together` also gives the share that can go at once: from the last rule up, every condition is dropped
for good if the list stays within the tolerance of the full one.

**The same, with the model's score kept as well** (:func:`removable_keeping_score`): a list also sorts the rows into
groups, and two rules that name the same class may part the rows the model is sure of from those it is not. Dropping a
condition can blur that and change no decision. Here a condition is removable only when, besides the decisions, the
share of the model's score the groups explain (:func:`explained`) falls by no more than a tolerance.
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["VERDICTS", "agreement", "alone", "class_numbers", "conditions", "decide", "deciding", "dropped_together",
           "explained", "kappa", "losses", "merged", "named_at", "removable", "removable_keeping_score",
           "removable_together", "shares", "verdicts"]

#: A bound, ``[column, operator, value]`` or ``[column, operator, value, a missing number meets it]``.
Bound = Sequence[Any]
#: What :func:`verdicts` says of a rule, and the level of its tests.
VERDICTS = ("holds_up", "does_not_hold_up", "too_few_rows")
LEVEL = 0.05
_HOLDS = {">": np.greater, ">=": np.greater_equal, "<": np.less, "<=": np.less_equal, "==": np.equal}


def merged(when: Sequence[Bound]) -> list[list[Bound]]:
    """The conditions of a rule, one entry per column: its lower and its upper bound, each the tightest one written, the
    value it must equal, or the categories it must be among or not among. A missing number meets two bounds on one side
    when it meets both."""
    by_column: dict[str, dict[str, Bound]] = {}
    for bound in when:
        column, op, value = bound[:3]
        sides = by_column.setdefault(column, {})
        if op in ("in", "not in"):
            sides[f"set {len(sides)}"] = bound
            continue
        side = "low" if op in (">", ">=") else "high" if op in ("<", "<=") else "is"
        held = sides.get(side)
        strict = op in (">", "<")
        tighter = held is None or (
            (value, strict) > (held[2], held[1] == ">") if side == "low"
            else (value, not strict) < (held[2], held[1] == "<=") if side == "high" else True)
        both_missing = _missing_meets(bound) and (held is None or _missing_meets(held))
        kept = bound if tighter or held is None else held
        sides[side] = [*kept[:3], True] if both_missing else list(kept[:3])
    return [list(sides.values()) for sides in by_column.values()]


def _missing_meets(bound: Bound) -> bool:
    return len(bound) > 3 and bool(bound[3])


def conditions(listed: dict[str, Any]) -> int:
    """How many conditions there are to read in the whole list."""
    return sum(len(merged(rule["when"])) for rule in listed["rules"])


def _holds(condition: Sequence[Bound], X: pd.DataFrame) -> np.ndarray:
    out = np.ones(len(X), dtype=bool)
    for bound in condition:
        column, op, value = bound[:3]
        if op in ("in", "not in"):
            inside = X[column].isin([v for v in value if v is not None]).to_numpy(dtype=bool)
            if None in value:
                inside |= X[column].isna().to_numpy()
            out &= inside if op == "in" else ~inside
            continue
        numbers = X[column].to_numpy(dtype=float)
        out &= _HOLDS[op](numbers, value) | (np.isnan(numbers) if _missing_meets(bound) else False)
    return out


def _matches(listed: dict[str, Any], X: pd.DataFrame) -> list[list[np.ndarray]]:
    """Per rule and condition, the rows on which the condition holds."""
    return [[_holds(condition, X) for condition in merged(rule["when"])] for rule in listed["rules"]]


def _all(parts: Sequence[np.ndarray], n: int) -> np.ndarray:
    return np.logical_and.reduce(parts) if len(parts) else np.ones(n, dtype=bool)


def _first(rules: Sequence[np.ndarray], n: int) -> np.ndarray:
    """The place of the first rule that matches each row; the number of rules where none does."""
    out = np.full(n, len(rules))
    for place in range(len(rules) - 1, -1, -1):
        out[rules[place]] = place
    return out


def _classes(listed: dict[str, Any]) -> np.ndarray:
    return np.array([rule["then"] for rule in listed["rules"]] + [listed["otherwise"]], dtype=int)


def deciding(listed: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    """The place of the rule that decides each row; the number of rules for "otherwise"."""
    return _first([_all(parts, len(X)) for parts in _matches(listed, X)], len(X))


def decide(listed: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    """What the list says of each row: whether it is of the class."""
    return _classes(listed)[deciding(listed, X)] == 1


def named_at(listed: dict[str, Any], cut: float, X: pd.DataFrame, scores: np.ndarray) -> dict[str, Any]:
    """The same list with its classes named at another cut of the model's score: a rule, and "otherwise", names the
    class when the mean score of the training rows it decides is at least ``cut``. A rule that decides no row keeps the
    class it had."""
    place, n = deciding(listed, X), len(listed["rules"])
    rows = np.bincount(place, minlength=n + 1)
    mean = np.bincount(place, scores, n + 1) / np.maximum(rows, 1)
    says = np.where(rows > 0, mean >= cut, _classes(listed) == 1).astype(int)
    return {**listed, "rules": [{**rule, "then": int(s)} for rule, s in zip(listed["rules"], says, strict=False)],
            "otherwise": int(says[-1])}


def agreement(said: np.ndarray, model: np.ndarray) -> float:
    """The share of rows on which two decisions are the same."""
    return float((said == model).mean())


def kappa(said: np.ndarray, model: np.ndarray) -> float:
    """Cohen's kappa: the agreement beyond what the two would reach by chance, 0 for chance and 1 for the same
    decisions. On a rare class two decisions agree on most rows whatever they say, which the plain share hides."""
    by_chance = float(said.mean() * model.mean() + (1 - said.mean()) * (1 - model.mean()))
    return 1.0 if by_chance >= 1 else (agreement(said, model) - by_chance) / (1 - by_chance)


def class_numbers(said: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """The list against the true labels: the share of the class it finds, its precision (0 when it names the class
    nowhere) and their F1."""
    y = np.asarray(y) == 1
    hits = int((said & y).sum())
    return {"found": hits / max(int(y.sum()), 1), "precision": hits / max(int(said.sum()), 1),
            "f1": 2 * hits / max(int(said.sum() + y.sum()), 1)}


def verdicts(listed: dict[str, Any], X_from: pd.DataFrame, y_from: np.ndarray, X: pd.DataFrame, y: np.ndarray, *,
             side_by_side: bool = False) -> list[str]:
    """Whether each rule holds up on the rows ``X``, which had no say in the list: ``"holds_up"``,
    ``"does_not_hold_up"`` or ``"too_few_rows"``. The tests are those of the Status that parleml-mli prints, given to
    every method's list alike; ``X_from`` and ``y_from`` are the rows the list was made from.

    A rule of an ordered list is judged on the rows it decides, those the rules above it leave. With ``side_by_side``
    every rule is judged on all the rows it matches, as the ideas of an independent list are.

    * A rule that names the class holds up when the class is more frequent among its rows than in all of ``X``, by an
      exact one-sided binomial test at 5%, and it catches at least :func:`_fewest` rows of the class. Of rules read side
      by side many are tested at once, so the level is the one Benjamini and Hochberg's procedure leaves.
    * A rule that names the other class is there to set rows apart from those it leaves to the rules below it, so it
      holds up when the class is rarer among its rows than among those, by a one-sided test of two shares at 5%.
    * A rule has too few rows when they could not hold the fewest rows of what it names even at the share it had where
      the list was made (for the second kind, neither its rows nor the ones below it)."""
    from scipy.stats import binom, norm

    y, y_from, n = np.asarray(y) == 1, np.asarray(y_from) == 1, len(listed["rules"])

    def counted(rows: pd.DataFrame, of_class: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The rows of the class and all the rows, for each rule and, in an ordered list, for "otherwise"."""
        if side_by_side:
            matched = [_all(parts, len(rows)) for parts in _matches(listed, rows)]
            return (np.array([(one & of_class).sum() for one in matched], dtype=int),
                    np.array([one.sum() for one in matched], dtype=int))
        place = deciding(listed, rows)
        return np.bincount(place[of_class], minlength=n + 1), np.bincount(place, minlength=n + 1)

    (hits, rows), (hits_from, rows_from) = counted(X, y), counted(X_from, y_from)
    names_class = _classes(listed)[:n] == 1
    fewest, fewest_other = _fewest(int(y.sum())), _fewest(int((~y).sum()))
    said, p_values = ["too_few_rows"] * n, {}
    for i in range(n):
        if names_class[i]:
            found_at = hits_from[i] / max(rows_from[i], 1)
            if y.sum() >= fewest and rows[i] * found_at >= fewest - 1e-9:
                p_values[i] = float(binom.sf(hits[i] - 1, rows[i], y.mean()))
            continue
        here, below = slice(i, i + 1), slice(i + 1, None)
        parts = [(hits[part].sum(), rows[part].sum(), hits_from[part].sum() / max(rows_from[part].sum(), 1))
                 for part in (here, below)]
        if any(of == 0 or of * (1 - share) < fewest_other - 1e-9 for _, of, share in parts):
            continue
        (in_rule, of_rule, _), (in_rest, of_rest, _) = parts
        both = (in_rule + in_rest) / (of_rule + of_rest)
        error = np.sqrt(both * (1 - both) * (1 / of_rule + 1 / of_rest))
        rarer = bool(error > 0) and norm.sf((in_rest / of_rest - in_rule / of_rule) / error) < LEVEL
        said[i] = "holds_up" if rarer else "does_not_hold_up"
    level = LEVEL
    if side_by_side and p_values:
        levels = np.arange(1, len(p_values) + 1) / len(p_values) * LEVEL
        under = np.flatnonzero(np.sort(list(p_values.values())) < levels)
        level = levels[under[-1]] if len(under) else 0.0
    for i, p in p_values.items():
        said[i] = "holds_up" if p < level and hits[i] >= fewest else "does_not_hold_up"
    return said


def _fewest(rows_of_class: int) -> int:
    """The fewest rows of what it names a rule must catch: 1% of them, and at least 3."""
    return max(3, int(np.ceil(rows_of_class / 100 - 1e-9)))


def shares(said: Sequence[str]) -> dict[str, float]:
    """The share of the rules with each verdict of :func:`verdicts`. Nothing (NaN) for a list without a rule."""
    return {verdict: said.count(verdict) / len(said) if said else float("nan") for verdict in VERDICTS}


def alone(listed: dict[str, Any], X: pd.DataFrame, y: np.ndarray) -> dict[str, float]:
    """A set of rules that each stand alone, every rule on all the rows it matches: the mean over the rules of their
    precision and of the share of the class each finds."""
    y = np.asarray(y) == 1
    if not listed["rules"]:
        return {"precision": float("nan"), "found": float("nan")}
    matched = np.stack([_all(parts, len(X)) for parts in _matches(listed, X)])
    rows, hits = matched.sum(axis=1), (matched & y).sum(axis=1)
    return {"precision": float((hits / np.maximum(rows, 1)).mean()), "found": float((hits / max(y.sum(), 1)).mean())}


def losses(listed: dict[str, Any], X: pd.DataFrame, model: np.ndarray) -> np.ndarray:
    """What dropping each condition alone costs in agreement with ``model`` on the rows ``X``, rule by rule from the
    top; below 0 where the shorter list agrees better."""
    parts, says, n = _matches(listed, X), _classes(listed), len(X)
    rules = [_all(rule, n) for rule in parts]
    first = _first(rules, n)
    right = (says[first] == 1) == model
    out = []
    for place, rule in enumerate(parts):
        for gone in range(len(rule)):
            if len(rule) == 1:                                 # the rule goes: its rows pass to the rules below it
                rest = first == place
                below = _first([match[rest] for match in rules[place + 1:]], int(rest.sum())) + place + 1
                now = (says[below] == 1) == model[rest]
            else:                                              # the rule is broader: it takes rows from below it
                rest = _all(rule[:gone] + rule[gone + 1:], n) & (first > place)
                now = (says[place] == 1) == model[rest]
            out.append((right[rest].sum() - now.sum()) / n)
    return np.array(out, dtype=float)


def removable(listed: dict[str, Any], X: pd.DataFrame, model: np.ndarray, tolerance: float) -> float:
    """The share of the list's conditions that can each be dropped, the rest left as it is, for less than ``tolerance``
    of its agreement with ``model`` on the rows ``X``. Nothing (NaN) for a list without a condition."""
    lost = losses(listed, X, model)
    return float((lost < tolerance - 1e-12).mean()) if len(lost) else float("nan")


def _places_after(listed: dict[str, Any], X: pd.DataFrame) -> Iterator[np.ndarray]:
    """The place of the rule that decides each row after each condition is dropped alone, in the order of
    :func:`losses`. A rule taken out keeps its place and decides no row."""
    parts, n = _matches(listed, X), len(X)
    rules = [_all(rule, n) for rule in parts]
    first = _first(rules, n)
    for place, rule in enumerate(parts):
        for gone in range(len(rule)):
            after = first.copy()
            if len(rule) == 1:
                rest = first == place
                after[rest] = _first([match[rest] for match in rules[place + 1:]], int(rest.sum())) + place + 1
            else:
                after[_all(rule[:gone] + rule[gone + 1:], n) & (first > place)] = place
            yield after


def _explained(on_given: np.ndarray, given: np.ndarray, on_test: np.ndarray, test: np.ndarray, groups: int) -> float:
    rows = np.bincount(on_given, minlength=groups)
    means = np.where(rows > 0, np.bincount(on_given, given, groups) / np.maximum(rows, 1), given.mean())
    spread = float(((test - test.mean()) ** 2).sum())
    return 1 - float(((test - means[on_test]) ** 2).sum()) / spread if spread else 1.0


def explained(listed: dict[str, Any], X_given: pd.DataFrame, given: np.ndarray, X: pd.DataFrame, test: np.ndarray
              ) -> float:
    """The share of the variance of the model's score on the rows ``X`` (``test``) that the list's groups explain. A
    group is the rows one rule decides, or "otherwise", and stands for the mean score (``given``) of the training rows
    ``X_given`` in it. 1 when the groups give every score, 0 when they do no better than one mean."""
    return _explained(deciding(listed, X_given), given, deciding(listed, X), test, len(listed["rules"]) + 1)


def removable_keeping_score(listed: dict[str, Any], X_given: pd.DataFrame, given: np.ndarray, X: pd.DataFrame,
                            test: np.ndarray, model: np.ndarray, tolerance: float, score_tolerance: float) -> float:
    """The share of the list's conditions that can each be dropped for less than ``tolerance`` of its agreement with
    ``model`` on the rows ``X`` and for no more than ``score_tolerance`` of :func:`explained`."""
    lost = losses(listed, X, model)
    if not len(lost):
        return float("nan")
    groups, full = len(listed["rules"]) + 1, explained(listed, X_given, given, X, test)
    after = [_explained(a, given, b, test, groups)
             for a, b in zip(_places_after(listed, X_given), _places_after(listed, X), strict=True)]
    return float(((lost < tolerance - 1e-12) & (full - np.array(after) <= score_tolerance)).mean())


def removable_together(listed: dict[str, Any], X: pd.DataFrame, model: np.ndarray, tolerance: float) -> float:
    """The share of the list's conditions that :func:`dropped_together` drops. Nothing (NaN) without a condition."""
    every = conditions(listed)
    return dropped_together(listed, X, model, tolerance)[0] / every if every else float("nan")


def dropped_together(listed: dict[str, Any], X: pd.DataFrame, model: np.ndarray, tolerance: float
                     ) -> tuple[int, float]:
    """How many of the list's conditions can be dropped at once while the list loses less than ``tolerance`` of its
    agreement, and the agreement of what is left: one pass from the last rule to the first, each
    condition dropped for good if the list may."""
    parts, says, n = _matches(listed, X), _classes(listed), len(X)
    kept = [list(rule) for rule in parts]
    masks: list[np.ndarray] = [_all(rule, n) for rule in kept]

    def agrees(rules: list[np.ndarray]) -> float:
        return agreement(says[_first(rules, n)] == 1, model)

    least, dropped = agrees(masks) - tolerance + 1e-12, 0
    for place in range(len(kept) - 1, -1, -1):
        gone = 0
        while gone < len(kept[place]):
            rest = kept[place][:gone] + kept[place][gone + 1:]
            tried = [*masks]
            tried[place] = _all(rest, n) if rest else np.zeros(n, dtype=bool)
            if agrees(tried) > least:
                kept[place], masks, dropped = rest, tried, dropped + 1
            else:
                gone += 1
    return dropped, agrees(masks)
