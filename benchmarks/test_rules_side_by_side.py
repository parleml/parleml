# SPDX-License-Identifier: MIT
"""Checks of the measures of ``rule_reading.py`` on lists small enough to work out by hand, and of what the runs of
``rules_side_by_side.py`` read. ``python -m pytest test_rules_side_by_side.py``."""
from __future__ import annotations

import threading
import time

import numpy as np
import pandas as pd
import pytest

import rule_reading as reading
import rules_examples as examples
import rules_side_by_side as side

X = pd.DataFrame({"a": np.arange(10.0), "b": [0.0, 1.0] * 5})
MODEL = np.arange(10) >= 5


def _list(*rules, otherwise=0):
    return {"rules": [{"when": when, "then": then} for when, then in rules], "otherwise": otherwise}


def test_a_range_and_a_repeated_bound_are_one_condition():
    when = [["a", ">", 3], ["a", ">", 5], ["a", "<=", 9], ["b", "<=", 0.5]]
    assert reading.merged(when) == [[["a", ">", 5], ["a", "<=", 9]], [["b", "<=", 0.5]]]
    assert reading.conditions(_list((when, 1))) == 2


@pytest.mark.parametrize(("bounds", "tightest"), [
    ([["a", ">=", 5], ["a", ">", 5]], ["a", ">", 5]), ([["a", "<=", 5], ["a", "<", 5]], ["a", "<", 5]),
    ([["a", "<", 5], ["a", "<=", 5]], ["a", "<", 5])])
def test_the_strict_bound_is_the_tighter_one(bounds, tightest):
    assert reading.merged(bounds) == [[tightest]]


def test_the_first_rule_that_matches_decides():
    listed = _list(([["a", ">", 7.5]], 0), ([["a", ">", 4.5]], 1))
    assert reading.decide(listed, X).tolist() == [False] * 5 + [True] * 3 + [False] * 2


def test_a_condition_that_adds_nothing_is_removable_and_one_that_decides_is_not():
    listed = _list(([["a", ">", 4.5], ["b", "<=", 7]], 1))
    # Without the bound on a the rule takes every row (5 of 10 wrong); without the bound on b nothing changes.
    assert reading.losses(listed, X, MODEL).tolist() == [0.5, 0.0]
    assert reading.removable(listed, X, MODEL, 0.001) == 0.5


def test_a_rule_whose_only_condition_goes_is_taken_out():
    listed = _list(([["a", ">", 7.5]], 1), ([["a", ">", 4.5]], 1))
    # The second rule takes the first one's rows; without the second one three rows fall to "otherwise".
    assert reading.losses(listed, X, MODEL).tolist() == [0.0, pytest.approx(0.3)]


def test_of_two_copies_each_can_go_and_only_one_of_them_at_once():
    listed = _list(([["a", ">", 4.5]], 1), ([["a", ">", 4.5]], 1))
    assert reading.removable(listed, X, MODEL, 0.001) == 1.0
    assert reading.removable_together(listed, X, MODEL, 0.001) == 0.5


def test_what_is_dropped_at_once_is_counted_with_the_agreement_left():
    listed = _list(([["a", ">", 4.5]], 1), ([["a", ">", 4.5]], 1))
    assert reading.dropped_together(listed, X, MODEL, 0.001) == (1, 1.0)
    # For half of the agreement the whole list may go: everything is then "otherwise".
    assert reading.dropped_together(listed, X, MODEL, 0.51) == (2, 0.5)
    assert np.isnan(reading.removable_together(_list(), X, MODEL, 0.01))


def test_a_printed_list_says_what_each_of_its_pieces_is_worth():
    listed = _list(([["a", ">", 4.5], ["b", "<=", 7]], 1), ([["a", ">", 7.5]], 1))
    worth = examples.costs(listed, X, MODEL)
    assert worth["agreement"] == 1.0
    assert worth["without_condition"] == [[0.5, 1.0], [1.0]]
    assert worth["without_rule"] == [0.7, 1.0]                 # rows 5, 6 and 7 fall to "otherwise"
    assert worth["at_zero"] == {"conditions": 3, "can_go": 2, "agreement": 1.0}


@pytest.mark.parametrize(("op", "values", "text"), [
    ("in", ["Nov"], "Month is Nov"), ("not in", ["Nov"], "Month is not Nov"),
    ("in", ["Nov", None], "Month is Nov or missing"), ("in", [None], "Month is missing"),
    ("in", list("abcdef"), "Month in {a, b, c, d, e, f}"),
    ("in", list("abcdefg"), "Month in {a, b, c, d, e and 2 more}")])
def test_a_set_of_categories_is_written_by_name(op, values, text):
    assert examples.Wording.among("Month", op, values) == text


def _wording(values):
    """How the columns of a small table are written: ``c`` holds ``values``, in both forms of the columns."""
    from rules_tables import Table

    text = isinstance(values[0], (str, bool)) or values[0] is None
    c = pd.Series(values).astype(str).astype("category") if text else pd.Series(values, dtype=float)
    columns = pd.DataFrame({"c": c})
    forms = {"columns": columns, "one-hot": pd.get_dummies(columns, dtype=float) if text else columns.fillna(0.0)}
    none = {form: frame.iloc[:0] for form, frame in forms.items()}
    y = np.zeros(len(values), dtype=int)
    return examples.Wording(Table("small", 0, forms, none, forms, y, y[:0], y, ["c"] if text else []))


@pytest.mark.parametrize(("values", "when", "text"), [
    (["yes", "no"], ["c_no", "<=", 0.5], "c is yes"), (["yes", "no"], ["c_no", ">", 0.5], "c is no"),
    (["yes", "no"], ["c", "not in", ["no"]], "c is yes"), (["yes", "no"], ["c", "in", ["no"]], "c is no"),
    ([True, False], ["c_False", "<=", 0.5], "c is True"), ([True, False], ["c_True", "<=", 0.5], "c is False"),
    ([0, 1], ["c", "<=", 0.5], "c = 0"), ([0, 1], ["c", ">", 0.5], "c = 1"), ([1, 2], ["c", "<", 2], "c = 1"),
    # A third value, or a missing one, and "not no" is no longer "yes".
    (["yes", "no", "unknown"], ["c_no", "<=", 0.5], "c is not no"),
    (["yes", "no", "unknown"], ["c", "not in", ["no"]], "c is not no"),
    (["yes", "no", None], ["c_no", "<=", 0.5], "c is not no"),
    ([0, 1, 2], ["c", "<=", 0.5], "c <= 0"), ([0, 1, None], ["c", "<=", 0.5], "c <= 0"),
])
def test_a_condition_on_a_column_with_two_values_names_the_one_it_asks_for(values, when, text):
    assert _wording(values).rule([when]) == text


@pytest.mark.parametrize("whole", [True, False])
@pytest.mark.parametrize("value", [
    53.5, 53.0, 2014.0, 1138.1, 9999.0, 10000.0, 21045.5, 2001.5, 1234567.875, 6305000000.0, 0.0031826, 5.123456789,
    3.12e-5, -7565.5, 1e-35, -1e-35, 0.0, 0.5, 999.96])
def test_a_bound_reads_as_the_library_prints_it(value, whole):
    """The page showed 1138.1 as "1,138", another number, and "> 53" as ">= 54"."""
    from parleml_mli.rules.antecedent import Antecedent, ColumnReader, clauses_text
    from parleml_mli.rules.operators import Operator

    values = np.array([[1.0], [2.0], [3.0]]) if whole else np.array([[1.25], [2.0], [3.5]])
    wording, reader = _wording(list(values[:, 0])), ColumnReader(values)
    single = [[(op, value)] for op in (Operator.GT, Operator.GE, Operator.LT, Operator.LE)]
    for bounds in [*single, [(Operator.GT, value - 7000.5), (Operator.LE, value + 7000.25)]]:
        [printed] = clauses_text([reader.described(Antecedent("c", op, bound, 0)) for op, bound in bounds])
        said = wording.rule([["c", op.value, bound] for op, bound in bounds])
        assert f"({said})" == printed and "," not in said


@pytest.mark.parametrize(("rows", "value", "text"), [
    ([331.38, 2.5], 331.3666, "331.37"), ([331.39, 331.41], 331.3666, "331.37"), ([10.5, 900.5], 331.3666, "331.4")])
def test_a_bound_has_the_digits_its_rows_need(rows, value, text):
    """"> 331.4" would leave out the row at 331.38 that "> 331.3666" takes."""
    from parleml_mli.rules.antecedent import Antecedent, ColumnReader, clauses_text
    from parleml_mli.rules.operators import Operator

    values = np.array([[row] for row in rows])
    [printed] = clauses_text([ColumnReader(values).described(Antecedent("c", Operator.GT, value, 0))])
    assert _wording([*rows, 0.25]).rule([["c", ">", value]]) == f"c > {text}"
    assert printed == f"(c > {text})"


def test_the_loss_of_each_condition_is_the_loss_of_the_list_written_without_it():
    rng = np.random.default_rng(0)
    rows = pd.DataFrame(rng.integers(0, 6, (300, 4)).astype(float), columns=list("abcd"))
    model = rows["a"].to_numpy() + rows["b"].to_numpy() > 5
    rules = [([[c, str(rng.choice([">", "<="])), float(rng.integers(0, 6)) + 0.5]
               for c in rng.choice(list("abcd"), rng.integers(1, 4), replace=False)], int(rng.integers(0, 2)))
             for _ in range(12)]
    full = reading.agreement(reading.decide(_list(*rules), rows), model)
    by_hand = []
    for i, (when, then) in enumerate(rules):
        for gone in range(len(when)):
            rest = when[:gone] + when[gone + 1:]
            shorter = _list(*rules[:i], *([(rest, then)] if rest else []), *rules[i + 1:])
            by_hand.append(full - reading.agreement(reading.decide(shorter, rows), model))
    assert reading.losses(_list(*rules), rows, model) == pytest.approx(by_hand)


def test_naming_at_another_cut_changes_the_classes_and_not_the_rules():
    listed = _list(([["a", ">", 4.5]], 1))
    scores = np.where(np.arange(10) >= 5, 0.4, 0.1)
    assert reading.named_at(listed, 0.5, X, scores)["rules"][0] == {"when": [["a", ">", 4.5]], "then": 0}
    assert reading.named_at(listed, 0.3, X, scores)["rules"][0]["then"] == 1


def test_kappa_is_zero_for_a_list_that_always_says_the_same():
    assert reading.kappa(np.zeros(10, dtype=bool), MODEL) == 0
    assert reading.kappa(MODEL, MODEL) == 1


def test_te2rules_text_is_read_as_bounds():
    import rules_side_by_side as side

    assert side.query_bounds("a <= 3.5 & b_x > -1e-05 & c>=2") == [["a", "<=", 3.5], ["b_x", ">", -1e-05],
                                                                  ["c", ">=", 2.0]]
    with pytest.raises(ValueError, match="cannot read"):
        side.query_bounds("a in [1, 2]")


def test_the_tree_is_the_smallest_with_as_many_conditions():
    import rules_side_by_side as side

    rng = np.random.default_rng(0)
    rows = pd.DataFrame(rng.normal(size=(2000, 3)), columns=list("abc"))
    scores = 1 / (1 + np.exp(-(rows["a"] + rows["b"] * rows["c"]).to_numpy()))
    tree = side.tree_list(rows, scores, 0.5, conditions=9)
    assert reading.conditions(tree) >= 9
    assert reading.conditions(side.tree_of(rows, scores, 0.5, tree["splits"])) < 9
    assert (reading.deciding(tree, rows) < len(tree["rules"])).all()      # every row is in a leaf


def test_missing_numbers_and_categories_are_read():
    rows = pd.DataFrame({"n": [1.0, np.nan, 9.0], "c": pd.Categorical(["x", "y", None])})

    def said(bound):
        return reading.decide({"rules": [{"when": [bound], "then": 1}], "otherwise": 0}, rows).tolist()

    assert said(["n", "<=", 5, True]) == [True, True, False]
    assert said(["n", "<=", 5]) == [True, False, False]
    # A missing number meets two bounds on one side only when it meets both.
    assert reading.merged([["n", ">", 0, True], ["n", ">", 0.5]]) == [[["n", ">", 0.5]]]
    assert said(["c", "in", ["x", None]]) == [True, False, True]
    assert said(["c", "not in", ["x"]]) == [False, True, True]


def test_the_verdict_on_a_rule_asks_what_the_rule_is_there_for():
    rows, y = pd.DataFrame({"a": np.arange(100.0)}), (np.arange(100) >= 80).astype(int)
    listed = {"rules": [{"when": [["a", ">", 79.5]], "then": 1}, {"when": [["a", ">", 49.5]], "then": 1},
                        {"when": [["a", ">", 30.5]], "then": 0}], "otherwise": 0}
    # 20 of 20 of the class; 0 of 30, by a list made where they were of it; and 19 rows of the other class, with none of
    # the class among the rows below them either, so nothing is set apart.
    made = np.ones(100, dtype=int)
    assert reading.verdicts(listed, rows, made, rows, y) == ["holds_up", "does_not_hold_up", "too_few_rows"]
    assert reading.verdicts(listed, rows, y, rows, y) == ["holds_up", "too_few_rows", "does_not_hold_up"]
    assert reading.shares(["holds_up", "too_few_rows"]) == {
        "holds_up": 0.5, "does_not_hold_up": 0.0, "too_few_rows": 0.5}
    # Alone, every rule reaches down from the 20 rows of the class and holds all of them.
    assert reading.alone(listed, rows, y)["found"] == 1.0
    assert reading.verdicts({**listed, "rules": listed["rules"][:2]}, rows, y, rows, y, side_by_side=True) == [
        "holds_up", "holds_up"]


def test_a_rule_of_the_other_class_is_judged_against_the_rows_below_it():
    """The class is more frequent in the rule's rows than in the table, and rarer than in the rows it leaves."""
    rows = pd.DataFrame({"a": np.repeat([0.0, 1.0, 2.0], [800, 100, 100])})
    y = np.concatenate([np.zeros(800), np.arange(100) < 30, np.arange(100) < 70]).astype(int)
    listed = {"rules": [{"when": [["a", "<=", 0.5]], "then": 0}, {"when": [["a", "<=", 1.5]], "then": 0}],
              "otherwise": 1}
    assert reading.verdicts(listed, rows, y, rows, y) == ["holds_up", "holds_up"]
    turned = np.concatenate([np.zeros(800), np.arange(100) < 70, np.arange(100) < 30]).astype(int)
    assert reading.verdicts(listed, rows, turned, rows, turned) == ["holds_up", "does_not_hold_up"]


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("method", [side.OURS, side.SEQUENTIAL, side.SHARPEST, side.INDEPENDENT])
def test_the_verdicts_are_the_status_the_library_prints(method, seed):
    """On three tables with a class of about a tenth, a quarter and a half: every kind of list parleml-mli makes."""
    pytest.importorskip("parleml_mli")
    lightgbm = pytest.importorskip("lightgbm")
    from parleml_mli.config import RulesConfig, RulesHoldoutConfig
    from parleml_mli.rules import extract_rules

    rng = np.random.default_rng(seed)
    rows = pd.DataFrame(rng.normal(size=(3000, 4)), columns=list("abcd"))
    lean = rows["a"] + rows["b"] * (rows["c"] > 0) + rng.normal(scale=1.2, size=3000)
    y = (lean > np.quantile(lean, [0.9, 0.75, 0.5][seed])).to_numpy().astype(int)
    made, held = slice(0, 1800), slice(1800, None)
    model = lightgbm.LGBMClassifier(n_estimators=20, num_leaves=8, n_jobs=1, verbose=-1, random_state=0)
    model.fit(rows[made], y[made])
    chooses, options = np.arange(1200) < 600, dict(side.METHODS[method])
    if method != side.OURS:                        # the rules that did not hold up too, so that every verdict is met
        options["holdout"] = RulesHoldoutConfig(keep="all")
    found = extract_rules(model=model, X=rows[made], y=y[made], X_test=rows[held].reset_index(drop=True),
                          y_test=y[held], chooses=chooses, positive_class=1, random_state=0,
                          config=RulesConfig(**options))
    listed = {"rules": [{"when": [side._bound(a) for a in rule.antecedents], "then": int(rule.predicted_class)}
                        for rule in found.rules if rule.antecedents],
              "otherwise": next((int(r.predicted_class) for r in found.rules if not r.antecedents), 0)}
    assert listed["rules"]
    until = 2400 if method == side.OURS else 1800
    said = reading.verdicts(listed, rows[:until], y[:until], rows[2400:], y[2400:],
                            side_by_side=method == side.INDEPENDENT)
    assert said == [rule.holds_up for rule in found.rules if rule.antecedents]


def test_the_ideas_shown_are_the_first_rule_of_each_with_its_lift_and_verdict():
    import rules_examples as examples

    rows, y = pd.DataFrame({"a": np.arange(100.0)}), (np.arange(100) >= 80).astype(int)
    listed = {"method": side.INDEPENDENT, "rules": [{"when": [["a", ">", 79.5]], "then": 1, "idea": 1},
                                                    {"when": [["a", ">", 89.5]], "then": 1, "idea": 1},
                                                    {"when": [["a", "<=", 49.5]], "then": 1, "idea": 2}]}

    class Plain:
        def rule(self, when):
            return " and ".join(f"{c} {op} {value}" for c, op, value in when)

    said = ["holds_up", "holds_up", "too_few_rows"]
    _, shown = examples.ideas(listed, Plain(), rows, y, ("yes", "no"), {}, said)
    assert [rule["if"] for rule in shown["rules"]] == ["a > 79.5", "a <= 49.5"]
    # 20 of 100 rows are of the class: all 20 of the first rule's are, and none of the second's 50.
    assert [(rule["lift"], rule["verdict"]) for rule in shown["rules"]] == [
        (5.0, "holds_up"), (0.0, "too_few_rows")]
    assert shown["ideas"] == 2


def test_every_cell_of_the_spectrum_is_a_model_that_can_be_built():
    import rules_spectrum as spectrum

    units = {unit for _, _, unit in spectrum.cells() if unit.table == spectrum.TABLES[0]}
    assert len({unit.key for unit in units}) == len(units)
    assert all(hasattr(spectrum.side.build(unit, [], 1), "fit") for unit in units)


def test_a_condition_that_only_parts_sure_from_unsure_keeps_the_score():
    # Both rules name the class, so rule 1 changes no decision; it parts the rows of score 0.9 from those of 0.6.
    rows, scores = pd.DataFrame({"a": np.arange(100.0)}), np.repeat([0.1, 0.6, 0.9], [40, 30, 30])
    listed = _list(([["a", ">", 69.5]], 1), ([["a", ">", 39.5]], 1))
    model = scores >= 0.5
    assert reading.explained(listed, rows, scores, rows, scores) == pytest.approx(1)
    assert reading.removable(listed, rows, model, 0.001) == 0.5
    assert reading.removable_keeping_score(listed, rows, scores, rows, scores, model, 0.001, 0.001) == 0


def test_the_score_after_a_drop_is_that_of_the_shorter_list():
    rng = np.random.default_rng(3)
    rows = pd.DataFrame(rng.random((300, 3)), columns=list("abc"))
    scores = rows["a"].to_numpy() * 0.6 + rng.random(300) * 0.4
    listed = _list(*(([[c, op, float(rng.random())] for c, op in (("a", ">"), ("b", "<="))][:1 + k % 2], k % 2)
                     for k in range(6)))
    after = list(reading._places_after(listed, rows))
    at = 0
    for i, rule in enumerate(listed["rules"]):
        for gone in range(len(rule["when"])):
            rest = [b for j, b in enumerate(rule["when"]) if j != gone]
            shorter = {**listed, "rules": [r if j != i else {**r, "when": rest} for j, r in enumerate(listed["rules"])
                                           if j != i or rest]}
            now = reading.explained(shorter, rows, scores, rows, scores)
            assert reading._explained(after[at], scores, after[at], scores, 7) == pytest.approx(now)
            at += 1
    assert at == len(after)


def test_a_bound_is_the_models_own_when_the_model_cuts_that_column_there():
    from rules_side_by_side import cuts_of_model

    listed = _list(([["a", ">", 1.5], ["a", "<=", 4.0]], 1), ([["b", ">", 1.5]], 1))
    assert cuts_of_model(listed, {"a": np.array([1.5, 3.0])}) == (1, 3)


@pytest.mark.parametrize("family", ["lightgbm", "xgboost", "catboost"])
def test_the_splits_of_each_booster_are_read(family):
    import rules_side_by_side as side

    rng = np.random.default_rng(0)
    rows = pd.DataFrame(rng.random((400, 2)), columns=["a", "b"])
    model = side.build(side.Unit("t", 0, family, "one-hot", "small"), [], 1).fit(rows, (rows["a"] > 0.5).astype(int))
    splits = side.splits_of(model, family)
    assert np.abs(splits["a"] - 0.5).min() < 0.02


def test_the_comparison_counts_tables_and_lists_without_a_rule():
    import rules_side_by_side as side

    lists = (("x", "ours", 2, 0.6), ("x", "other", 9, 0.5), ("y", "ours", 0, 0.0), ("y", "other", 4, 0.3),
             ("z", "ours", 1, 0.4))
    frame = pd.DataFrame(lists, columns=["table", "method", "rules", "f1"]).assign(split=0, family="lightgbm",
                                                                                   outcome="ok")
    found = side.comparison(frame, ("ours", "other"), ["rules", "f1"], {"f1": 0.01})
    assert (found["models"], found["tables"], found["empty"]) == (2, 2, {"ours": 1})
    assert found["counts"]["other", "f1"] == (1, 0, 1)


def _computes(method, model_path, table, form, link, minutes):
    side.stop_after(minutes, link, threading.Lock(), look=0.05)
    while True:
        sum(range(10_000))


def _waits(method, model_path, table, form, link, minutes):
    side.stop_after(minutes, link, threading.Lock(), look=0.05)
    time.sleep(1.5)
    link.send({"outcome": "ok"})


def _sleeps(method, model_path, table, form, link, minutes):
    side.stop_after(minutes, link, threading.Lock(), look=0.05)
    time.sleep(600)


def _asked(monkeypatch, work, minutes, backstop=10_000):  # room for the process to start on a busy machine
    monkeypatch.setattr(side, "_work", work)
    monkeypatch.setattr(side, "BACKSTOP", backstop)
    return side.within(minutes, "any", None, None, "one-hot")


def test_a_method_is_stopped_at_its_processor_time(monkeypatch):
    answer = _asked(monkeypatch, _computes, 0.02)
    assert answer["outcome"] == "did not finish in 0.02 processor minutes"
    assert answer["processor_seconds"] >= 1.2 and answer["seconds"] > 0


def test_time_spent_waiting_does_not_count(monkeypatch):
    # 1.5 seconds on the clock, against a limit of 1.2 seconds of the processor.
    assert _asked(monkeypatch, _waits, 0.02) == {"outcome": "ok"}


def test_a_method_that_never_answers_is_ended_by_the_clock(monkeypatch):
    assert _asked(monkeypatch, _sleeps, 0.001, backstop=100)["outcome"] == "did not finish in 0.1 minutes"


def test_a_peer_that_did_not_finish_is_asked_once_more_and_no_more(tmp_path):
    story, results = pytest.importorskip("rules_story"), side.Results(tmp_path)
    late, done, ours = (side.Unit("t", 0, family) for family in ("xgboost", "lightgbm", "catboost"))
    results.write(late, "RuleCOSI+", {"outcome": side.unfinished(10)})
    results.write(done, "RuleCOSI+", {"outcome": "ok", "rules": []})
    results.write(ours, side.OURS, {"outcome": side.unfinished(10)})
    assert story.ask_again(results) == 1
    assert results.read(late, "RuleCOSI+") is None and results.read(done, "RuleCOSI+") and results.read(ours, side.OURS)
    results.write(late, "RuleCOSI+", {"outcome": side.unfinished(10)})
    assert story.ask_again(results) == 0


def test_fresh_lists_take_fresh_trees_and_leave_the_peers(tmp_path):
    story, results, unit = pytest.importorskip("rules_story"), side.Results(tmp_path), side.Unit("t", 0, "xgboost")
    for method in (side.OURS, side.TREE, side.PICTURE, "RuleCOSI+"):
        results.write(unit, method, {"outcome": "ok", "rules": []})
    assert story.start_afresh(results) == 3
    assert results.read(unit, "RuleCOSI+") is not None
    assert all(results.read(unit, method) is None for method in (side.OURS, side.TREE, side.PICTURE))
