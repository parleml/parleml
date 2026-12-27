# SPDX-License-Identifier: MIT
"""The free rule libraries the rules evaluation compares with, each run as its documentation says and its rules
given back in one shape.

Every library here is called the way a user following its README would call it, at its documented defaults, and
answers for itself: a model class it does not read, a column of categories, or a crash inside it comes back as its
own exception, unchanged, so the caller can record it. Only a library that is not installed is turned into
:class:`rule_baselines.NotApplicable`, with the command that installs it.

Each library gives what it has (:class:`Given`):

``target``
    Its rules for the positive class, each with the training and held-out rows it flags, ordered the way every list
    of the evaluation is read (:func:`rule_baselines.most_precise_first`: by the lower bound of each rule's precision
    on the training rows).
``model``
    When the method is a model that decides every row (an ordered list with a default rule, a set of rules that
    vote, a ruleset with "else negative"): the class it gives each training and held-out row, how many rules a person
    reads to follow it (the default rule counted) and how many conditions in all of them together.

Three libraries read the fitted model, four fit their own rules on the training rows (:data:`LIBRARIES`):

``RuleCOSI+`` (``rulecosi``, MIT)
    Obregon and Jung's method: the trees of the fitted ensemble combined and simplified into one ordered list for
    both classes, first rule wins.
``TE2Rules`` (``te2rules``, CC BY-NC 4.0)
    Rules for the positive class mined from the fitted ensemble's trees and their combinations, each with a
    precision of at least 95% against the model's own decisions. It is run as published; nothing of it is changed
    or redistributed.
``ruleopt RUX`` (``ruleopt``, BSD-3-Clause)
    Leaves of the fitted ensemble chosen and weighted by a linear program; the chosen rules vote.
``skope-rules`` (imodels' copy, MIT)
    Rules for one class from bagged shallow trees it fits itself.
``SIRUS`` (``sirus``, MIT)
    The rules that appear most often in a forest of shallow trees on binned columns; the rules' outputs are averaged.
``RIPPER`` (``wittgenstein``, MIT)
    Cohen's covering method: rules for the positive class learnt one after another, "else negative" for the rest.
``pysubgroup`` (``pysubgroup``, Apache 2.0)
    Subgroup discovery: the 30 groups of rows, up to three conditions, where the positive class is most over
    represented by weighted relative accuracy.

The frames handed in have string column names that are valid Python names. Each library gets the columns the way its
API takes them: a library that reads a pandas frame gets the frame, a library whose API is a numeric array gets
``X.to_numpy()``, and what it makes of a column of categories is its own answer.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

import rule_baselines as baselines
from recording import installed

__all__ = ["LIBRARIES", "Given", "Library", "pysubgroup_rules", "ripper_rules", "rulecosi_rules", "ruleopt_rules",
           "sirus_rules", "skope_rules", "te2rules_rules", "versions"]

#: How many subgroups pysubgroup is asked for, and how many conditions each may have.
SUBGROUPS = 30
SUBGROUP_DEPTH = 3


@dataclass(frozen=True)
class Given:
    """What one library gave for one model: its rules for the positive class, and the method as a model that decides
    every row when it is one."""

    target: baselines.RuleList | None
    model: baselines.ReadableModel | None


@dataclass(frozen=True)
class Library:
    """A rule library as the evaluation runs it: its name in the tables, whether it reads the fitted model (else it
    fits its own rules on the training rows and is handed no model), the function that runs it
    (``give(model, X_train, y_train, X_test, *, seed)``), its licence and the distribution whose version is
    recorded."""

    label: str
    reads_model: bool
    give: Callable[..., Given]
    licence: str
    package: str


def _missing(package: str, install: str) -> baselines.NotApplicable:
    return baselines.NotApplicable(f"{package} is not installed (pip install {install})")


def _no_rules(method: str, X_train: pd.DataFrame, X_test: pd.DataFrame) -> baselines.RuleList:
    """A list without a rule, in the shape of every other list."""
    return baselines.RuleList(method, [], np.zeros((0, len(X_train)), dtype=bool),
                              np.zeros((0, len(X_test)), dtype=bool), [])


def _target(method: str, texts: Sequence[str], train: Sequence[np.ndarray], test: Sequence[np.ndarray],
            conditions: Sequence[int], y_train: np.ndarray, X_train: pd.DataFrame,
            X_test: pd.DataFrame) -> baselines.RuleList:
    """The rules as a list in the evaluation's order, or a list without a rule."""
    if not texts:
        return _no_rules(method, X_train, X_test)
    return baselines.most_precise_first(method, texts, np.stack(train).astype(bool), np.stack(test).astype(bool),
                                        conditions, y_train)


def _decides(values: Any) -> np.ndarray:
    """A method's decisions as 0 / 1 (1 for the positive class)."""
    return (np.asarray(values).ravel().astype(float) == 1).astype(np.int8)


def _frame_masks(texts: Sequence[str], frame: pd.DataFrame) -> list[np.ndarray]:
    """Rules written as pandas expressions over the frame's columns, each evaluated to the rows it flags."""
    return [frame.eval(text).to_numpy(dtype=bool) for text in texts]


# --- libraries that read the fitted model ------------------------------------------------------------------------


def rulecosi_rules(model: Any, X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame, *,
                   seed: int) -> Given:
    """RuleCOSI+'s ordered list for the fitted ``model``. Target: the rules that predict the positive class, each with
    the rows that reach it (a row belongs to the first rule that covers it). Model: the whole list, its default rule
    included, deciding by its own ``predict``."""
    try:
        from rulecosi import RuleCOSIClassifier
    except ImportError as exc:
        raise _missing("rulecosi", "git+https://github.com/jobregon1212/rulecosi") from exc
    # The column names as the library takes them from a frame itself (a pandas Index): its XGBoost reader calls
    # ``.to_list()`` on them and compares them with ``==`` as an array, so a plain list stops it.
    arrays = X_train.to_numpy(), X_test.to_numpy()
    combined = RuleCOSIClassifier(base_ensemble=model, metric="f1", column_names=X_train.columns, random_state=seed)
    combined.fit(arrays[0], np.asarray(y_train))
    rules = list(combined.simplified_ruleset_.rules)
    texts, conditions, in_train, in_test, every = [], [], [], [], []
    free_train, free_test = np.ones(len(X_train), dtype=bool), np.ones(len(X_test), dtype=bool)
    for rule in rules:
        covers = [np.asarray(rule.predict(rows)[1], dtype=bool) for rows in arrays]
        body = " and ".join(sorted(str(pair[1]) for pair in rule.A)) or baselines.NO_CONDITION[1]
        decided = int(np.asarray(rule.y).ravel()[0])
        every.append(f"{body} => {decided}")
        if decided == 1:
            texts.append(body)
            conditions.append(len(rule.A))
            in_train.append(covers[0] & free_train)
            in_test.append(covers[1] & free_test)
        free_train, free_test = free_train & ~covers[0], free_test & ~covers[1]
    decides_test, apply_s = baselines.timed(lambda: _decides(combined.predict(arrays[1])))
    readable = baselines.ReadableModel("RuleCOSI+", _decides(combined.predict(arrays[0])), decides_test, len(rules),
                                       sum(len(rule.A) for rule in rules), every, apply_s)
    return Given(_target("RuleCOSI+", texts, in_train, in_test, conditions, y_train, X_train, X_test), readable)


def te2rules_rules(model: Any, X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame, *,
                   seed: int) -> Given:
    """TE2Rules' rules for the positive class of the fitted ``model``, mined against the model's own decisions on
    the training rows at the library's defaults. Each rule is a pandas query over the columns, read the way the
    library reads it. Model: its ``predict``, positive when any rule covers the row (rules counted with the "else
    negative"). TE2Rules takes no seed."""
    try:
        from te2rules.explainer import ModelExplainer
    except ImportError as exc:
        raise _missing("te2rules", "te2rules") from exc
    names = [str(c) for c in X_train.columns]
    explainer = ModelExplainer(model, feature_names=names)
    arrays = X_train.to_numpy(), X_test.to_numpy()
    decided = np.asarray(model.predict(X_train)).astype(int)
    texts = [str(rule) for rule in explainer.explain(arrays[0], decided)]
    frames = pd.DataFrame(arrays[0], columns=names), pd.DataFrame(arrays[1], columns=names)
    conditions = [text.count(" & ") + 1 for text in texts]
    target = _target("TE2Rules", texts, _frame_masks(texts, frames[0]), _frame_masks(texts, frames[1]), conditions,
                     y_train, X_train, X_test)
    decides_test, apply_s = baselines.timed(lambda: _decides(explainer.predict(arrays[1])))
    readable = baselines.ReadableModel("TE2Rules", _decides(explainer.predict(arrays[0])), decides_test,
                                       len(texts) + 1, sum(conditions),
                                       [*(f"{text.replace(' & ', ' and ')} => 1" for text in texts), "else => 0"],
                                       apply_s)
    return Given(target, readable)


def _ruleopt_text(rule: Any, names: Sequence[str]) -> str:
    """A ruleopt rule's clauses (``lb < column <= ub``, missing values going one way) as text."""
    parts = []
    for name, clause in rule.to_dict(list(names)).items():
        low, high = float(clause["lb"]), float(clause["ub"])
        bounds = [f"{name} > {low:.4g}"] if np.isfinite(low) else []
        bounds += [f"{name} <= {high:.4g}"] if np.isfinite(high) else []
        part = " and ".join(bounds) or f"{name} is any value"
        parts.append(f"({part} or missing)" if clause["na"] else part)
    return " and ".join(parts)


def ruleopt_rules(model: Any, X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame, *,
                  seed: int) -> Given:
    """ruleopt's RUX for the fitted ``model``: ``RUXLGBMClassifier`` for LightGBM, ``RUXXGBClassifier`` for XGBoost,
    ``RUXClassifier`` (scikit-learn ensembles) for anything else, at the defaults (an XGBoost model is handed over
    without its column names, which ruleopt does not read). Model: its ``predict``, a weighted
    vote of the chosen rules with the majority class where none covers a row (counted as one more rule). Target:
    the chosen rules whose class is the positive one, each with the rows its own ``check_rule`` covers."""
    try:
        from ruleopt import RUXClassifier, RUXLGBMClassifier, RUXXGBClassifier
    except ImportError as exc:
        raise _missing("ruleopt", "ruleopt") from exc
    kind = {"LGBMClassifier": RUXLGBMClassifier, "XGBClassifier": RUXXGBClassifier}.get(type(model).__name__,
                                                                                          RUXClassifier)
    names = [str(c) for c in X_train.columns]
    arrays = X_train.to_numpy(), X_test.to_numpy()
    if kind is RUXXGBClassifier:
        # ruleopt reads an XGBoost split's column by its position (``f12``), the name XGBoost gives a column of an
        # array. A model trained on a frame carries the frame's names, so it gets a copy with the names taken off.
        import copy

        model = copy.deepcopy(model)
        model.get_booster().feature_names = None
    rux = kind(model, random_state=seed).fit(arrays[0], np.asarray(y_train))
    rules = list(rux.decision_rules_.values())
    every = [f"{_ruleopt_text(rule, names)} => {int(rule.label)} (weight {float(rule.weight):.3g})" for rule in rules]
    decides_test, apply_s = baselines.timed(lambda: _decides(rux.predict(arrays[1])))
    readable = baselines.ReadableModel("ruleopt RUX", _decides(rux.predict(arrays[0])), decides_test, len(rules) + 1,
                                       sum(len(rule) for rule in rules), [*every, "else => the majority class"],
                                       apply_s)
    positive = [rule for rule in rules if int(rule.label) == 1]
    floats = [np.asarray(rows, dtype=np.float32) for rows in arrays]
    target = _target("ruleopt RUX", [_ruleopt_text(rule, names) for rule in positive],
                     [np.asarray(rule.check_rule(floats[0]), dtype=bool) for rule in positive],
                     [np.asarray(rule.check_rule(floats[1]), dtype=bool) for rule in positive],
                     [len(rule) for rule in positive], y_train, X_train, X_test)
    return Given(target, readable)


# --- libraries that fit their own rules on the training rows -----------------------------------------------------


def skope_rules(model: Any, X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame, *,
                seed: int) -> Given:
    """skope-rules' rules for the positive class (imodels' copy), at :data:`rule_baselines.SKOPE_RULES_SETTINGS`.
    ``model`` is not read."""
    try:
        from imodels import SkopeRulesClassifier
    except ImportError as exc:
        raise _missing("imodels", "imodels") from exc
    fitted = SkopeRulesClassifier(**baselines.SKOPE_RULES_SETTINGS, random_state=seed).fit(X_train, y_train)
    texts = [str(rule.rule) for rule in fitted.rules_]
    return Given(_target("skope-rules", texts, _frame_masks(texts, X_train), _frame_masks(texts, X_test),
                         [text.count(" and ") + 1 for text in texts], y_train, X_train, X_test), None)


def _sirus_covers(rule: Any, X: pd.DataFrame) -> np.ndarray:
    """The rows inside a SIRUS rule: every one of its conditions (``<``, ``>=`` or ``in`` a set of categories) holds,
    read on the column the condition names by position, as the library reads it."""
    inside = np.ones(len(X), dtype=bool)
    for condition in rule.conditions:
        column = X.iloc[:, condition.feature]
        if condition.op == "in":
            inside &= column.isin(list(condition.value)).to_numpy(dtype=bool)
        elif condition.op == "<":
            inside &= column.to_numpy(dtype=float) < condition.value
        else:
            inside &= column.to_numpy(dtype=float) >= condition.value
    return inside


def sirus_rules(model: Any, X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame, *,
                seed: int) -> Given:
    """SIRUS (``sirus.SirusClassifier``) at its defaults. Model: its ``predict`` (the mean of the rules' outputs
    above 0.5), its rules and their conditions. Target: the rules whose rows have a higher share of the positive class
    than the rows outside them, each with the rows inside it. ``model`` is not read."""
    try:
        from sirus import SirusClassifier
    except ImportError as exc:
        raise _missing("sirus", "sirus") from exc
    fitted = SirusClassifier(random_state=seed).fit(X_train, np.asarray(y_train))
    rules = list(fitted.rules_)
    decides_test, apply_s = baselines.timed(lambda: _decides(fitted.predict(X_test)))
    readable = baselines.ReadableModel("SIRUS", _decides(fitted.predict(X_train)), decides_test,
                                       len(rules), sum(len(rule.conditions) for rule in rules),
                                       [" and ".join(str(condition) for condition in rule.conditions)
                                        for rule in rules], apply_s)
    raising = [rule for rule in rules if rule.output_in > rule.output_out]
    texts = [" and ".join(str(condition) for condition in rule.conditions) for rule in raising]
    target = _target("SIRUS", texts, [_sirus_covers(rule, X_train) for rule in raising],
                     [_sirus_covers(rule, X_test) for rule in raising], [len(rule.conditions) for rule in raising],
                     y_train, X_train, X_test)
    return Given(target, readable)


def ripper_rules(model: Any, X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame, *,
                 seed: int) -> Given:
    """RIPPER (``wittgenstein.RIPPER``) at its defaults, the positive class 1. Target: the rules of its ruleset, each
    with the rows its own ``covers`` finds on the rows as RIPPER bins them for its ``predict``. Model: its ``predict``
    (rules counted with the "else negative"). ``model`` is not read."""
    try:
        import wittgenstein
        from wittgenstein import preprocess
    except ImportError as exc:
        raise _missing("wittgenstein", "wittgenstein") from exc
    ripper = wittgenstein.RIPPER(random_state=seed)
    ripper.fit(X_train, np.asarray(y_train), pos_class=1)
    rules = list(ripper.ruleset_.rules)

    def covered(X: pd.DataFrame) -> list[np.ndarray]:
        # The rows as RIPPER's own predict prepares them (its bins of the numeric columns), then each rule's covers.
        binned = preprocess.preprocess_prediction_data({
            "X": X.reset_index(drop=True), "class_feat": ripper.class_feat, "pos_class": ripper.pos_class,
            "bin_transformer_": ripper.bin_transformer_, "user_requested_feature_names": None,
            "selected_features_": ripper.selected_features_, "trainset_features_": ripper.trainset_features_,
            "verbosity": ripper.verbosity})
        return [binned.index.isin(rule.covers(binned).index) for rule in rules]

    texts = [str(rule) for rule in rules]
    conditions = [len(rule.conds) for rule in rules]
    target = _target("RIPPER", texts, covered(X_train), covered(X_test), conditions, y_train, X_train, X_test)
    decides_test, apply_s = baselines.timed(lambda: _decides(ripper.predict(X_test)))
    readable = baselines.ReadableModel("RIPPER", _decides(ripper.predict(X_train)), decides_test,
                                       len(rules) + 1, sum(conditions),
                                       [*(" and ".join(str(cond) for cond in rule.conds) + " => 1" for rule in rules),
                                        "else => 0"], apply_s)
    return Given(target, readable)


def pysubgroup_rules(model: Any, X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame, *,
                     seed: int) -> Given:
    """pysubgroup's :data:`SUBGROUPS` best subgroups for the positive class by weighted relative accuracy
    (``WRAccQF``), found by beam search (beam as wide as the result set, which the search requires) with up to
    :data:`SUBGROUP_DEPTH` conditions, on the selectors the library creates from the columns (numeric columns cut
    into its default bins). Each subgroup with the rows its own ``covers`` finds. The search is deterministic and
    takes no seed; ``model`` is not read."""
    try:
        import pysubgroup as ps
    except ImportError as exc:
        raise _missing("pysubgroup", "pysubgroup") from exc
    label = "target"
    while label in X_train.columns:
        label = f"{label}_"
    data = X_train.reset_index(drop=True).assign(**{label: np.asarray(y_train)})
    selectors = ps.create_selectors(data, ignore=[label])
    task = ps.SubgroupDiscoveryTask(data, ps.BinaryTarget(label, 1), selectors, result_set_size=SUBGROUPS,
                                    depth=SUBGROUP_DEPTH, qf=ps.WRAccQF())
    found = ps.BeamSearch(beam_width=SUBGROUPS).execute(task)
    groups = [entry[1] for entry in found.results]
    test = X_test.reset_index(drop=True)
    return Given(_target("pysubgroup", [str(group) for group in groups],
                         [np.asarray(group.covers(data), dtype=bool) for group in groups],
                         [np.asarray(group.covers(test), dtype=bool) for group in groups],
                         [len(group.selectors) for group in groups], y_train, X_train, X_test), None)


#: The libraries, by their name in the tables and in the tables' order.
LIBRARIES: dict[str, Library] = {one.label: one for one in (
    Library("RuleCOSI+", True, rulecosi_rules, "MIT", "rulecosi"),
    Library("TE2Rules", True, te2rules_rules, "CC BY-NC 4.0", "te2rules"),
    Library("ruleopt RUX", True, ruleopt_rules, "BSD-3-Clause", "ruleopt"),
    Library("skope-rules", False, skope_rules, "MIT", "imodels"),
    Library("SIRUS", False, sirus_rules, "MIT", "sirus"),
    Library("RIPPER", False, ripper_rules, "MIT", "wittgenstein"),
    Library("pysubgroup", False, pysubgroup_rules, "Apache-2.0", "pysubgroup"),
)}


def versions() -> dict[str, str]:
    """The installed version of every library's distribution, ``"not installed"`` when it is absent."""
    return {one.package: installed(one.package) or "not installed" for one in LIBRARIES.values()}
