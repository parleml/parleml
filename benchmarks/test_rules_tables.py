# SPDX-License-Identifier: MIT
"""Tests of ``rules_tables.py`` and ``rules_report.py``: the measures on lists made by hand, the units of a split,
the checks' readings of a table, the report's comparisons, ranks and counts, and one small model through
parleml-mli's lists."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import rule_baselines as baselines
import rules_report
import rules_tables

HERE = Path(__file__).resolve().parent


def _list(train: list[list[int]], test: list[list[int]], conditions: list[int]) -> baselines.RuleList:
    return baselines.RuleList("by hand", [f"rule {i}" for i in range(len(train))], np.asarray(train, dtype=bool),
                              np.asarray(test, dtype=bool), conditions)


def test_information_is_one_for_a_split_that_separates_the_classes_and_zero_for_one_that_does_not():
    y = np.array([1, 1, 0, 0])
    assert baselines.information(np.array([1, 1, 0, 0], dtype=bool), y) == pytest.approx(1.0)
    assert baselines.information(np.array([1, 0, 1, 0], dtype=bool), y) == pytest.approx(0.0)
    assert baselines.information(np.array([0, 0, 0, 0], dtype=bool), y) == pytest.approx(0.0)
    assert baselines.information(np.array([1, 0, 1, 0], dtype=bool), np.ones(4)) == 0.0     # one class: nothing to tell


def test_the_model_is_read_at_the_share_of_the_class_a_list_finds():
    y = np.array([1, 0, 1, 1, 0, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])            # the four positives at ranks 1, 3, 4, 6
    precisions = baselines.model_precisions(scores, y)
    assert len(precisions) == 100
    assert precisions[24] == 1.0 and precisions[49] == pytest.approx(2 / 3)
    assert precisions[74] == 0.75 and precisions[99] == pytest.approx(4 / 6)
    assert baselines.model_at(precisions, 0.5) == pytest.approx(2 / 3)
    assert 2 / 3 < baselines.model_at(precisions, 0.505) < 0.75            # the line between two hundredths
    assert np.isnan(baselines.model_at(precisions, 0.0)) and np.isnan(baselines.model_at([], 0.5))
    assert baselines.model_precisions(scores, np.zeros(8)) == []


def test_a_lists_precision_is_set_against_the_model_at_the_share_the_list_finds():
    keys = {"table": "t", "fold": 0, "check": "main", "form": "one-hot", "kind": "list"}
    falling = " ".join(f"{1 - share / 200:.4f}" for share in range(1, 101))    # 0.995 at 1%, 0.75 at half, 0.5 at all
    models = pd.DataFrame([{"table": "t", "fold": 0, "check": "main", "family": "lightgbm", "form": "one-hot",
                            "size": "default", "precision_at_found": falling}])
    rows = []
    for method, family, found, precision in (("one broad rule", "lightgbm", 0.80, 0.62),
                                             ("twelve small rules", "lightgbm", 0.50, 0.70),
                                             ("a list of another model", "xgboost", 0.50, 0.70)):
        size = "default"
        rows += [{**keys, "family": family, "size": size, "method": method, "measure": "needed50_precision",
                  "value": precision},
                 {**keys, "family": family, "size": size, "method": method, "measure": "needed50_found",
                  "value": found}]
    rows.append({**keys, "family": "lightgbm", "size": "default", "method": "one broad rule", "measure": "precision",
                 "value": 0.62})                                    # no share found: nothing to set it against
    frame = rules_report._precision_less_model(pd.DataFrame(rows), models, "default")
    less = frame[frame["measure"] == "needed50_less_model"].set_index("method")["value"]
    # The broad rule is less precise (0.62 against 0.70) and still the nearer to the model where it stands.
    assert less["one broad rule"] == pytest.approx(0.62 - 0.60)
    assert less["twelve small rules"] == pytest.approx(0.70 - 0.75)
    assert "a list of another model" not in less.index                        # its model gave no curve
    assert not (frame["measure"] == "precision_less_model").any()
    assert len(rules_report._precision_less_model(pd.DataFrame(rows), models.drop(columns="precision_at_found"),
                                                  "default")) == len(rows)


def test_needed_counts_the_rules_and_conditions_read_until_the_share_is_found():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    one = _list([[1, 0, 0, 0, 0, 0, 0, 0]] * 3,
                [[1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 1, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0, 0]], [2, 3, 1])
    assert baselines.needed(one, y, 0.25) == {"rules": 1, "conditions": 2, "precision": 1.0, "found": 0.25}
    half = baselines.needed(one, y, 0.50)
    assert (half["rules"], half["conditions"], half["precision"]) == (2, 5, pytest.approx(2 / 3))
    broad = _list([[1] * 8], [[1, 1, 1, 0, 1, 0, 0, 0]], [1])
    assert baselines.needed(broad, y, 0.50) == {"rules": 1, "conditions": 1, "precision": 0.75, "found": 0.75}
    assert baselines.needed(one, y, 0.75)["rules"] == 3
    assert baselines.needed(one, y, 1.0) is None                # the whole list finds three of the four
    assert baselines.adds(one, y) == pytest.approx([0.25, 0.25, 0.25])


def test_a_list_ranks_a_row_by_the_first_rule_that_flags_it_with_ties_as_scikit_learn_reads_them():
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    # The first rule flags rows 0 and 3, the second rows 0, 1 and 2 (row 0 is the first rule's), none the last four.
    one = _list([[1] * 8] * 2, [[1, 0, 0, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0]], [1, 1])
    found = baselines.ranking(one, y)
    # A third of the class at a precision of 1/2, then the other two thirds at 3/4: the ties of a rule are one step.
    assert found["average_precision"] == pytest.approx(1 / 3 * 1 / 2 + 2 / 3 * 3 / 4)
    assert found["average_precision_gain"] == pytest.approx(found["average_precision"] - 3 / 8)
    rng = np.random.default_rng(0)
    y, flags = rng.random(500) < 0.1, rng.random((7, 500)) < 0.08
    score = np.where(flags.any(axis=0), -flags.argmax(axis=0), -7)
    found = baselines.ranking(_list(flags, flags, [1] * 7), y.astype(int))
    assert found["average_precision"] == pytest.approx(average_precision_score(y, score))
    assert found["list_auc"] == pytest.approx(roc_auc_score(y, score))


def test_a_list_without_a_rule_is_a_random_ranking_and_a_perfect_one_scores_one():
    y = np.array([1, 0, 0, 0])
    none = baselines.RuleList("by hand", [], np.zeros((0, 4), dtype=bool), np.zeros((0, 4), dtype=bool), [])
    assert baselines.ranking(none, y) == {"average_precision": 0.25, "average_precision_gain": 0.0, "list_auc": 0.5}
    assert rules_tables.measure_list(none, y, y, []) == {"rules": 0, **baselines.ranking(none, y)}
    assert baselines.ranking(_list([[1, 0, 0, 0]], [[1, 0, 0, 0]], [1]), y)["average_precision"] == 1.0
    assert baselines.ranking(_list([[1, 0, 0, 0]], [[1, 0, 0, 0]], [1]), np.zeros(4)) == {}      # one class only


def test_told_reads_only_the_whole_rules_that_fit_in_the_conditions():
    y = np.array([1, 1, 0, 0])
    one = _list([[1, 0, 0, 0], [0, 1, 0, 0]], [[1, 0, 0, 0], [0, 1, 0, 0]], [20, 20])
    told = baselines.told(one, y)
    assert told[10] == 0.0                                      # the first rule alone is longer
    assert 0.0 < told[30] < 1.0                                 # one rule
    assert told[100] == pytest.approx(1.0)                      # both rules separate the classes


def test_shared_rows_is_zero_for_rules_apart_and_one_for_the_same_rule_twice():
    assert baselines.shared_rows(np.array([[1, 1, 0, 0], [0, 0, 1, 1]])) == 0.0
    assert baselines.shared_rows(np.array([[1, 1, 0, 0], [1, 1, 0, 0]])) == 1.0
    assert np.isnan(baselines.shared_rows(np.array([[1, 1, 0, 0]])))


def test_kept_measures_the_same_rules_on_the_training_and_on_the_held_out_rows():
    y_train, y_test = np.array([1, 1, 0, 0, 0, 0]), np.array([1, 0, 0, 0])
    one = _list([[1, 0, 0, 0, 0, 0], [0, 1, 1, 0, 0, 0]], [[1, 1, 0, 0], [0, 0, 1, 0]], [1, 1])
    found = baselines.kept(one, y_train, y_test)                # one training row is half the two positives
    assert (found["rules"], found["precision_train"], found["precision_test"]) == (1, 1.0, 0.5)
    assert found["points"] == pytest.approx(-50.0)
    assert baselines.kept(_list([[0] * 6], [[0] * 4], [1]), y_train, y_test) is None


def test_best_ten_measures_each_rule_by_itself_and_says_how_different_the_ten_are():
    y_train = np.array([1] * 10 + [0] * 10)
    y_test = np.array([1] * 5 + [0] * 5)
    train = np.zeros((2, 20), dtype=bool)
    train[0, :8], train[1, 6:10] = True, True                   # both rules: every training row positive
    one = baselines.most_precise_first("by hand", ["age > 3 and pay <= 2", "age <= 1"], train,
                                       np.array([[1, 1, 1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 1, 1, 1, 0, 0]],
                                                dtype=bool), [2, 1], y_train)
    found = baselines.best_ten(one, y_train, y_test, ["age", "pay", "city"])
    assert found["rules"] == 2 and found["measured"] == 2
    assert found["lift_weakest"] == pytest.approx(0.25 / 0.5)   # the second rule: one of four rows is positive
    assert found["promise_kept"] == 1                           # the first rule only
    assert (found["shared_rows"], found["columns"]) == (0.0, 2)
    assert found["together"] == pytest.approx(4 / 5)
    assert baselines.separate(one, y_train, y_test) == 1        # the second shares too many training rows


def test_decided_scores_a_readable_model_and_its_agreement_with_the_model_it_retells():
    y = np.array([1, 1, 0, 0])
    model = baselines.ReadableModel("by hand", np.zeros(4, dtype=int), np.array([1, 0, 0, 0]), 3, 5, [])
    found = baselines.decided(model, y, np.array([1, 1, 0, 0]))
    assert found["f1"] == pytest.approx(2 / 3)
    assert found["balanced_accuracy"] == pytest.approx(0.75)
    assert (found["rules"], found["conditions"], found["agreement"]) == (3, 5, 0.75)
    assert "redu" not in found and "uniq" not in found and "apply_us_per_row" not in found


def test_a_method_that_scores_is_also_read_as_a_scoring_model():
    y = np.array([1, 1, 0, 0, 0, 0])
    perfect = baselines.scored(np.array([0.9, 0.8, 0.3, 0.2, 0.1, 0.1]), y)
    assert perfect["auc"] == 1.0 and perfect["f1_at_share"] == 1.0 and perfect["log_loss"] < 0.3
    # Flagging as many rows as the class holds (two): one of the two highest scores is a positive.
    half = baselines.scored(np.array([0.9, 0.1, 0.8, 0.2, 0.1, 0.1]), y)
    assert half["f1_at_share"] == 0.5 and 0.5 < half["auc"] < 1.0
    # A score of exactly 0 for a positive row does not make the log loss infinite.
    assert np.isfinite(baselines.scored(np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]), y)["log_loss"])
    assert baselines.scored(np.array([0.5, 0.5]), np.array([0, 0])) == {}
    model = baselines.ReadableModel("by hand", np.zeros(6, dtype=int), (y == 1).astype(int), 2, 3, [],
                                    scores_test=np.array([0.9, 0.8, 0.3, 0.2, 0.1, 0.1]))
    assert baselines.decided(model, y)["auc"] == 1.0
    assert "auc" not in baselines.decided(baselines.ReadableModel("by hand", np.zeros(6, dtype=int), y, 2, 3, []), y)


def test_a_list_read_from_the_top_scores_a_row_by_its_deciding_rules_share_of_the_class():
    class Rule:
        def __init__(self, column):
            self.column = column

        def evaluate(self, rows):
            return rows[:, self.column] > 0

    # Training rows: rule 0 decides rows 0 to 2 (two positives), rule 1 rows 3 and 4 (none), row 5 matches none.
    train = np.array([[1, 0], [1, 1], [1, 0], [0, 1], [0, 1], [0, 0]], dtype=float)
    y_train = np.array([1, 1, 0, 0, 0, 1])
    test = np.array([[1, 1], [0, 1], [0, 0]], dtype=float)
    scores = rules_tables._first_match_scores([Rule(0), Rule(1)], train, test, y_train)
    np.testing.assert_allclose(scores, [(2 + 1) / (3 + 2), (0 + 1) / (2 + 2), 0.5])


def test_decided_gives_the_articles_measures_of_a_list_beside_the_model_it_retells():
    texts = ["a > 1 and b <= 2 => 1", "(a > 1) and c > 0 => 0", f"{baselines.NO_CONDITION[1]} => 0"]
    model = baselines.ReadableModel("by hand", np.zeros(4, dtype=int), np.array([1, 0, 0, 0]), 3, 4, texts, 0.002)
    found = baselines.decided(model, np.array([1, 1, 0, 0]), leaves=12)
    assert found["redu"] == pytest.approx(1 - 3 / 12)           # three rules where the trees read as twelve
    assert found["uniq"] == pytest.approx(3 / 4)                # "a > 1" is written twice
    assert found["apply_us_per_row"] == pytest.approx(500.0)
    assert baselines.uniqueness([baselines.NO_CONDITION[0]]) is None
    # A list can decide every row and still say nothing of the class but "what is left".
    assert baselines.class_rules(["a > 1 and b <= 2 => 1", "c > 0 => 0", "else => 1"]) == 1
    assert baselines.class_rules(["a > 1 => 0", f"{baselines.NO_CONDITION[1]} => 1"]) == 0


def test_same_rows_compares_the_rows_two_runs_flag():
    assert baselines.same_rows(np.array([1, 1, 0]), np.array([0, 1, 1])) == pytest.approx(1 / 3)
    assert baselines.same_rows(np.zeros(3), np.zeros(3)) == 1.0


def test_the_units_of_a_split_run_the_checks_on_fold_zero_with_the_two_models_every_library_reads():
    found = list(rules_tables.units("t", 0, ["lightgbm", "catboost"], rules_tables.CHECKS))
    main = [u for u in found if u.check == "main"]
    assert main[0].family == "-"                                # the lists that need no model come first
    assert {(u.family, u.form, u.size) for u in main if u.family == "catboost"} == {
        ("catboost", form, size) for form in rules_tables.FORMS for size in rules_tables.SIZES}
    small = list(rules_tables.units("t", 0, ["gradient_boosting"], ("main",), ("small",)))
    assert [(u.family, u.form, u.size) for u in small] == [("-", "one-hot", "-"),
                                                          ("gradient_boosting", "one-hot", "small")]
    noise = [u for u in found if u.check == "noise"]
    assert [(u.family, u.form, u.size) for u in noise] == [("-", "one-hot", "-"), ("lightgbm", "one-hot", "default")]
    # An extra setting has parleml-mli's lists on every fold, for every model, and reads the measurement's model.
    later = list(rules_tables.units("t", 1, ["lightgbm"], rules_tables.CHECKS))
    assert {u.check for u in later} == {"main", *baselines.SETTINGS}
    for name in baselines.SETTINGS:
        assert [(u.family, u.form, u.size) for u in found if u.check == name] == [
            ("lightgbm", "one-hot", "default"), ("catboost", "one-hot", "default")]
        unit = next(u for u in later if u.check == name)
        assert unit.model_key == "t__fold1__main__lightgbm__one-hot__default" != unit.key
    assert not list(rules_tables.units("t", 0, ["lightgbm"], baselines.SETTINGS, ("small",)))
    assert len({u.key for u in found}) == len(found)


def _table() -> rules_tables.Table:
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=1600), "b": rng.normal(size=1600), "c": rng.normal(size=1600)})
    y = ((X["a"] > 0.3) & (X["b"] < 0.5)).to_numpy().astype(int)

    def rows(first: int, last: int) -> dict[str, pd.DataFrame]:
        return {form: X.iloc[first:last].reset_index(drop=True) for form in rules_tables.FORMS}

    return rules_tables.Table("by hand", 0, rows(0, 800), rows(800, 1200), rows(1200, 1600), y[:800], y[800:1200],
                              y[1200:], [])


def test_a_method_that_tests_no_rule_is_handed_the_choosing_rows_as_training_rows():
    table = _table()
    given = table.given()
    assert len(given.y_train) == 1200 == len(given.train["one-hot"]) and given.test is table.test
    assert np.array_equal(given.y_train[800:], table.y_choose)


def test_the_checks_shuffle_the_labels_or_take_four_fifths_of_the_training_rows():
    table = _table()
    assert all(rules_tables.checked(table, check) is table for check in ("main", *baselines.SETTINGS))
    noise = rules_tables.checked(table, "noise")
    assert noise.y_train.sum() == table.y_train.sum() and not np.array_equal(noise.y_train, table.y_train)
    assert not np.array_equal(noise.y_choose, table.y_choose) and not np.array_equal(noise.y_test, table.y_test)
    assert noise.train["one-hot"] is table.train["one-hot"]
    first, second = rules_tables.checked(table, "resample0"), rules_tables.checked(table, "resample1")
    assert len(first.y_train) == 640 == len(first.train["one-hot"]) and len(first.y_test) == len(table.y_test)
    assert first.choose is table.choose                         # the same rows judge every resample
    assert not first.train["one-hot"].equals(second.train["one-hot"])


def test_column_names_become_python_names_each_once():
    assert rules_tables._names(["a b", "a_b", "1st", "ok"]) == ["a_b", "a_b_", "c_1st", "ok"]


def test_the_suite_holds_the_binary_tables_of_tabarena24_as_that_suite_pins_them():
    suite = json.loads((HERE / "suites" / "rules16.json").read_text(encoding="utf-8"))
    pinned = {e["name"]: e for e in json.loads((HERE / "suites" / "tabarena24.json").read_text("utf-8"))["datasets"]}
    assert len(suite["datasets"]) == 16
    for entry in suite["datasets"][:-1]:
        assert entry == pinned[entry["name"]]
    assert suite["datasets"][-1]["split"]["seeds"] == [0, 1, 2]


def test_the_file_for_the_site_has_a_row_per_number_and_no_comma_in_its_text():
    table = pd.DataFrame({"family": ["lightgbm"], "method": ["RuleCOSI+"], "gave": [0], "agreement": [np.nan],
                          "why_not": ["ValueError: could not convert, string\nto float"], "share": [0.25]})
    rows = rules_report.facts("gave", table, part="all-class")
    assert list(rows.columns) == ["section", *rules_report.SITE_KEYS, "field", "value"]
    assert set(rows["field"]) == {"gave", "why_not", "share"}                # an empty cell gives no row
    assert (rows["part"] == "all-class").all() and (rows["against"] == "").all()
    found = dict(zip(rows["field"], rows["value"], strict=True))
    assert found == {"gave": "0", "share": "0.25", "why_not": "ValueError: could not convert; string to float"}
    assert rules_report.facts("gave", pd.DataFrame()).empty


def test_the_articles_ground_suite_names_its_openml_tables_and_says_how_it_is_run():
    suite = json.loads((HERE / "suites" / "rulecosi_uci.json").read_text(encoding="utf-8"))
    run = suite["run"]
    assert set(run["families"]) <= set(rules_tables.FAMILIES) and set(run["checks"]) <= set(rules_tables.CHECKS)
    assert run["sizes"] == ["small"]                            # the list that decides every row, and no other
    names = [entry["name"] for entry in suite["datasets"]]
    assert len(names) == len(set(names)) == 29
    for entry in suite["datasets"]:
        assert isinstance(entry["openml_id"], int) and entry["target"] and entry["positive"]
        assert entry["target"] not in entry.get("drop", [])
        assert len(entry["split"]["seeds"]) == len(run["folds"]) and entry["split"]["choosing_share"] == 0


def test_the_report_compares_per_table_and_takes_another_method_at_its_best_size():
    rows = []
    for table, ours, shallow, deep in (("t1", 0.80, 0.70, 0.75), ("t2", 0.60, 0.70, 0.595), ("t3", 0.90, 0.5, 0.6)):
        for method, value in (("parleml-mli all-class", ours), ("tree on the labels depth 3", shallow),
                              ("tree on the labels depth 4", deep)):
            for fold in (0, 1):
                rows.append({"table": table, "fold": fold, "check": "main", "family": "lightgbm", "form": "one-hot",
                             "size": "small", "method": method, "kind": "model", "measure": "f1", "value": value})
    found = rules_report.compare(pd.DataFrame(rows), "parleml-mli all-class", "f1", "model").iloc[0]
    assert (found["against"], found["ahead"], found["level"], found["behind"]) == ("tree on the labels", 2, 0, 1)
    assert found["median_gain"] == pytest.approx(0.05)          # t1: 0.80 against the deeper tree's 0.75
    assert (found["worst_table"], found["may_say"]) == ("t2", "level")   # three tables: no test, so no "ahead"


def test_each_size_of_a_method_is_compared_on_f1_and_on_length_together():
    # The longer RuleFit has the F1 and the shorter one the length: at the best size per measure the method would
    # show 0.80 beside 20 conditions, which no list of it has.
    sizes = {"parleml-mli all-class": (0.80, 30.0), "rulefit 30 rules": (0.70, 20.0),
             "rulefit 100 rules": (0.80, 200.0), "RuleCOSI+": (0.80, 40.0)}
    rows = [{"table": table, "fold": 0, "check": "main", "family": "lightgbm", "form": "one-hot", "size": "small",
             "method": method, "kind": "model", "measure": measure, "value": value}
            for table in ("t1", "t2", "t3") for method, pair in sizes.items()
            for measure, value in zip(("f1", "conditions"), pair, strict=True)]
    found = rules_report.at_each_size(pd.DataFrame(rows), "parleml-mli all-class", "model").set_index("against")
    assert sorted(found.index) == ["rulefit 100 rules", "rulefit 30 rules"]       # RuleCOSI+ has one size
    long, short = found.loc["rulefit 100 rules"], found.loc["rulefit 30 rules"]
    assert (long["f1_level"], long["conditions_ahead"], long["conditions_other"]) == (3, 3, 200.0)
    assert (short["f1_ahead"], short["conditions_behind"], short["conditions_ours"]) == (3, 3, 30.0)
    assert (long["f1_other"], short["f1_other"]) == pytest.approx((0.80, 0.70))


def test_a_list_that_never_finds_the_share_counts_as_needing_more_rules_than_any_list_that_does():
    base = {"table": "t1", "fold": 0, "check": "main", "family": "lightgbm", "form": "one-hot", "size": "default",
            "kind": "list"}
    rows = [{**base, "method": "parleml-mli sequential", "measure": "rules", "value": 5.0},
            {**base, "method": "parleml-mli sequential", "measure": "needed50_rules", "value": 3.0},
            {**base, "method": "RIPPER", "measure": "rules", "value": 2.0}]
    found = rules_report.compare(pd.DataFrame(rows), "parleml-mli sequential", "needed50_rules", "list").iloc[0]
    assert (found["against"], found["ahead"], found["behind"]) == ("RIPPER", 1, 0)


def test_stability_is_the_mean_over_the_pairs_of_resampled_runs():
    def packed(rows: list[int]) -> str:
        return np.packbits(np.asarray(rows, dtype=bool)).tobytes().hex()

    flags = {("t", 0, f"resample{i}", "xgboost", "one-hot", "default", "RIPPER"): packed(rows)
             for i, rows in enumerate(([1, 1, 0, 0], [1, 1, 0, 0], [1, 0, 0, 0]))}
    flags[("t", 0, "main", "xgboost", "one-hot", "default", "RIPPER")] = packed([0, 0, 1, 1])     # not a resample
    found = rules_report.stability(flags).iloc[0]
    assert found["runs"] == 3 and found["same_rows"] == pytest.approx((1.0 + 0.5 + 0.5) / 3)


def _unit_file(folder: Path, outcome: str, rules: float | None) -> None:
    folder.mkdir(parents=True)
    method = {"method": "ruleopt RUX", "seconds": 1.0, "outcome": outcome,
              "list": {} if rules is None else {"rules": rules}, "flagged_ten": "f0"}
    (folder / "t__fold0__resample0__lightgbm__one-hot__default.json").write_text(json.dumps({
        "table": "t", "fold": 0, "check": "resample0", "family": "lightgbm", "form": "one-hot", "size": "default",
        "methods": [method]}), encoding="utf-8")


def test_a_library_run_again_in_its_own_environment_counts_once_by_the_run_that_gave_a_list(tmp_path):
    _unit_file(tmp_path / "units" / "libraries", "ValueError: Buffer dtype mismatch", None)
    _unit_file(tmp_path / "units" / "libraries-ruleopt-rux", "ok", 7.0)
    measures, outcomes, _, flags = rules_report.read(tmp_path)
    assert outcomes["outcome"].tolist() == ["ok"] and measures["value"].tolist() == [7.0]
    assert list(flags) == [("t", 0, "resample0", "lightgbm", "one-hot", "default", "ruleopt RUX")]


def _small_run(out: Path) -> None:
    """A run of two units: a model with two lists on a table named ``NA``, and a resampled run whose packed rows
    are all digits, the two texts a careless reading of a file would turn into something else."""
    keys = {"table": "NA", "fold": 0, "family": "lightgbm", "form": "one-hot", "size": "default"}
    (out / "units" / "ours").mkdir(parents=True)
    (out / "units" / "ours" / "main.json").write_text(json.dumps({
        **keys, "check": "main", "train_s": 1.5, "rows_test": 400, "base_rate": 0.2,
        "model": {"auc": 0.9, "f1": 1 / 3, "leaves": 31},
        "methods": [{"method": "parleml-mli sequential", "seconds": 0.1 + 0.2, "outcome": "ok",
                     "list": {"rules": 3, "precision": 2 / 3}},
                    {"method": "RIPPER", "seconds": 2.0, "outcome": "ValueError: no rule, none", "list": {},
                     "budget_stop": "stopped after 10 minutes"}]}), encoding="utf-8")
    (out / "units" / "ours" / "resample0.json").write_text(json.dumps({
        **keys, "check": "resample0",
        "methods": [{"method": "RIPPER", "seconds": 1.0, "outcome": "ok", "list": {"rules": 2},
                     "flagged_ten": "0012"}]}), encoding="utf-8")
    (out / "run.ours.json").write_text(json.dumps({"suite": "small", "versions": {"pandas": "2"}}), encoding="utf-8")


def test_the_files_to_publish_give_back_the_run_they_were_written_from(tmp_path):
    run, folder = tmp_path / "run", tmp_path / "published"
    _small_run(run)
    measures, outcomes, models, flags = rules_report.read(run)
    frames = {"measures": measures, "outcomes": outcomes, "models": models,
              "flags": pd.DataFrame([(*key, packed) for key, packed in flags.items()],
                                    columns=[*rules_report.FLAG_KEYS, "packed"])}
    rules_report.publish(folder, run, frames, "the report\n")
    assert sorted(p.name for p in folder.iterdir()) == ["flags.csv.gz", "measures.csv.gz", "models.csv",
                                                        "outcomes.csv", "report.txt", "run.ours.json"]
    again = rules_report.read(folder)                           # no unit files there: read from the four files
    for was, now in zip((measures, outcomes, models), again[:3], strict=True):
        pd.testing.assert_frame_equal(was.reset_index(drop=True).astype(object).where(was.notna().to_numpy(), np.nan),
                                      now.astype(object).where(now.notna(), np.nan))
    assert again[3] == flags == {("NA", 0, "resample0", "lightgbm", "one-hot", "default", "RIPPER"): "0012"}
    assert again[0]["value"].tolist() == measures["value"].tolist()          # to the last digit
    packed = (folder / "measures.csv.gz").read_bytes()
    rules_report.write(folder, frames, rules_report.PACKED)
    assert (folder / "measures.csv.gz").read_bytes() == packed               # the same numbers, the same file


@pytest.mark.parametrize("suite", ["rules16", "rulecosi_uci"])
def test_the_published_results_give_their_own_report_and_site_file(suite, tmp_path, capsys):
    folder = HERE / "published" / suite
    if not (folder / "measures.csv.gz").exists():
        pytest.skip(f"published/{suite} holds no results in this checkout")
    kept = {name: (folder / name).read_bytes() for name in ("report.txt", f"mli-rules-eval-{suite}.csv")}
    for path in folder.iterdir():
        (tmp_path / path.name).write_bytes(path.read_bytes())
    assert rules_report.main([str(tmp_path), "--site", str(tmp_path)]) == 0
    capsys.readouterr()
    assert {name: (tmp_path / name).read_bytes() for name in kept} == kept


def test_results_that_name_the_home_folder_are_not_published(tmp_path):
    run = tmp_path / "run"
    _small_run(run)
    measures, outcomes, models, _ = rules_report.read(run)
    outcomes.loc[outcomes.index[0], "outcome"] = f"FileNotFoundError: {Path.home() / 'models' / 'm.joblib'}"
    frames = {"measures": measures, "outcomes": outcomes, "models": models, "flags": pd.DataFrame()}
    with pytest.raises(SystemExit, match=r"outcomes\.csv names the folder"):
        rules_report.publish(tmp_path / "published", run, frames, "the report\n")
    assert not (tmp_path / "published").exists()
    with pytest.raises(SystemExit, match=r"neither the units of a run nor measures\.csv"):
        rules_report.read(tmp_path / "published")


def test_the_second_pass_runs_the_libraries_named_and_only_where_they_have_work(tmp_path):
    table = _table()
    unit = next(u for u in rules_tables.units("by hand", 0, ["lightgbm"], ("main",)) if u.family == "-")
    assert rules_tables._run_libraries(unit, table, tmp_path, minutes=1, only=["RuleCOSI+"]) is None   # reads a model
    with_model = next(u for u in rules_tables.units("by hand", 0, ["lightgbm"], ("main",)) if u.family != "-")
    assert rules_tables._run_libraries(with_model, table, tmp_path, minutes=1, only=["RuleCOSI+"]) is None  # no model


def test_parleml_mli_lists_of_a_small_model_come_back_measured(tmp_path):
    pytest.importorskip("parleml_mli")
    lightgbm = pytest.importorskip("lightgbm")
    import joblib

    table = _table()
    X, X_test = table.train["one-hot"], table.test["one-hot"]
    model = lightgbm.LGBMClassifier(n_estimators=20, max_depth=3, num_leaves=8, verbose=-1, random_state=0)
    joblib.dump(model.fit(X, table.y_train), tmp_path / "model.joblib")
    assert rules_tables._leaves(model) == sum(t["num_leaves"] for t in model.booster_.dump_model()["tree_info"])
    found = rules_tables._ours("sequential", str(tmp_path / "model.joblib"), X, table.y_train,
                               table.choose["one-hot"], table.y_choose, X_test, table.y_test, True)
    one = found["target"]
    assert one.train.shape == (len(one.texts), 800) and one.test.shape == (len(one.texts), 400)
    assert len(found["status"]) == len(one.texts) > 0
    # The choosing rows judged every rule found and are no test row: the list holds the rules they let through.
    assert found["choice"]["n_rows"] == 400 and found["choice"]["n_holds_up"] == len(one.texts)
    assert len(found["judged"]) == found["choice"]["n_found"] == len(found["judged_rows"])
    record = rules_tables._method("parleml-mli sequential", found, "", 1.0, table, list(X.columns),
                                  np.asarray(model.predict(X_test)), keep_flags=True)
    assert record["outcome"] == "ok" and record["list"]["rules"] == len(one.texts)
    assert record["list"]["needed25_rules"] >= 1 and "flagged_ten" in record
    assert sum(record["list"][f"status_{v}"] for v in rules_tables.VERDICTS) == len(one.texts)
    assert record["list"]["choice_found"] == found["choice"]["n_found"]
    assert record["list"]["judged_holds_up_measured"] <= len(one.texts)
    assert record["list"]["average_precision"] > table.y_test.mean() and record["list"]["bar_catches"] >= 3
    # The permissive setting is raised to the class share of the training rows, whatever it is called with.
    loose = rules_tables._ours("sequential", str(tmp_path / "model.joblib"), X, table.y_train,
                               table.choose["one-hot"], table.y_choose, X_test, table.y_test, False,
                               baselines.SETTINGS["permissive"])
    assert loose["bars"]["precision"] == pytest.approx(table.y_train.mean()) and "judged" not in loose
    assert loose["bars"]["precision"] <= found["bars"]["precision"]
    given = table.given()
    whole = rules_tables._ours("all_class", str(tmp_path / "model.joblib"), given.train["one-hot"], given.y_train,
                               None, None, X_test, table.y_test, False)["model"]
    assert set(np.unique(whole.decides_test)) <= {0, 1} and whole.rules >= 1 and whole.apply_s is not None
    assert all(" => " in text for text in whole.texts) and baselines.uniqueness(whole.texts) is not None
    json.dumps(record)                                          # a unit's file is plain JSON


def test_the_report_counts_the_tables_on_which_a_list_keeps_the_models_quality():
    keys = {"fold": 0, "check": "main", "form": "one-hot", "kind": "model", "measure": "f1"}
    lists = pd.DataFrame([{**keys, "table": table, "family": "lightgbm", "size": "small", "method": method,
                           "value": value}
                          for table, ours, tree in (("t1", 0.70, 0.60), ("t2", 0.50, 0.58), ("t3", 0.66, 0.66))
                          for method, value in (("parleml-mli all-class", ours),
                                                ("tree on the labels depth 3", tree))])
    models = pd.DataFrame([{"table": table, "fold": 0, "check": "main", "family": "lightgbm", "form": "one-hot",
                            "size": "small", "f1": 0.60} for table in ("t1", "t2", "t3")])
    found = rules_report.kept_quality(rules_report._less_model(lists, models, "small")).set_index("method")
    ours, tree = found.loc["parleml-mli all-class"], found.loc["tree on the labels"]
    assert (ours["tables"], ours["kept"], ours["at_least"]) == (3, 2, 2)     # 0.50 is 0.10 under the model
    assert (tree["kept"], tree["at_least"]) == (3, 2) and tree["worst_less"] == pytest.approx(-0.02)


def test_the_report_ranks_the_methods_per_table_and_corrects_the_comparisons_with_ours():
    rng = np.random.default_rng(0)
    keys = {"fold": 0, "check": "main", "family": "lightgbm", "form": "one-hot", "size": "small", "kind": "model",
            "measure": "f1"}
    rows = [{**keys, "table": f"t{i}", "method": method, "value": base + 0.001 * rng.random()}
            for i in range(8)
            for method, base in (("parleml-mli all-class", 0.7), ("RuleCOSI+", 0.6), ("SIRUS", 0.5))]
    rows += [{**keys, "table": "t0", "method": "RIPPER", "value": 0.9}]      # a list on one table of eight
    found = rules_report.ranked(pd.DataFrame(rows), "parleml-mli all-class", "f1", "model").set_index("method")
    assert found["average_rank"].to_dict() == {"parleml-mli all-class": 1.0, "RuleCOSI+": 2.0, "SIRUS": 3.0}
    assert (found["tables"] == 8).all() and (found["left_out"] == "RIPPER").all()
    assert found["friedman_p"].iloc[0] < 0.01 and np.isnan(found.loc["parleml-mli all-class", "holm_p_against_ours"])
    assert found.loc["RuleCOSI+", "holm_p_against_ours"] == pytest.approx(2 * 0.0078125)
    assert rules_report._holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_the_report_says_which_method_gave_a_list_for_which_form_and_why_not():
    keys = {"table": "t", "fold": 0, "check": "main", "family": "lightgbm", "size": "small", "seconds": 1.0,
            "budget_stop": None}
    outcomes = pd.DataFrame([
        {**keys, "form": "one-hot", "method": "RuleCOSI+", "outcome": "ok"},
        {**keys, "form": "columns", "method": "RuleCOSI+", "outcome": "ValueError: could not convert string"},
        {**keys, "form": "columns", "method": "parleml-mli all-class", "outcome": "ok"},
        {**keys, "form": "columns", "fold": 1, "method": "parleml-mli all-class", "outcome": "ok"}])
    measures = pd.DataFrame([{**{k: keys[k] for k in ("table", "fold", "check", "family", "size")},
                              "form": "columns", "method": "parleml-mli all-class", "kind": "model",
                              "measure": "agreement", "value": 0.9}])
    found = rules_report.gave(outcomes, measures).set_index(["form", "method"])
    assert found.loc[("one-hot", "RuleCOSI+"), ["runs", "gave"]].tolist() == [1, 1]
    assert found.loc[("columns", "RuleCOSI+"), "why_not"].startswith("ValueError")
    assert found.loc[("columns", "parleml-mli all-class"), ["runs", "gave", "agreement"]].tolist() == [1, 1, 0.9]


def test_the_first_pass_reads_a_saved_model_when_told_to_and_trains_one_otherwise(tmp_path, monkeypatch):
    pytest.importorskip("lightgbm")
    import joblib
    from sklearn.tree import DecisionTreeClassifier

    table = _table()
    unit = next(u for u in rules_tables.units("by hand", 0, ["lightgbm"], ("main",))
                if (u.form, u.size) == ("one-hot", "small"))
    monkeypatch.setattr(rules_tables, "_in_time",
                        lambda kind, jobs, minutes: [(None, "not run in this test", 0.0) for _ in jobs])
    path = tmp_path / "models" / f"{unit.key}.joblib"
    path.parent.mkdir()
    joblib.dump(DecisionTreeClassifier(max_depth=2, random_state=0).fit(table.train["one-hot"], table.y_train), path)
    # Told to, the pass measures on the model the folder holds: nothing is trained and the file is as it was.
    record = rules_tables._run_ours(unit, table, tmp_path, threads=1, minutes=1, saved=True)
    assert "train_s" not in record and "model" in record
    assert type(joblib.load(path)).__name__ == "DecisionTreeClassifier"
    assert [m["outcome"] for m in record["methods"]] == ["not run in this test"]
    # Otherwise the model is trained and saved over it, as in a first run.
    record = rules_tables._run_ours(unit, table, tmp_path, threads=1, minutes=1)
    assert "train_s" in record and type(joblib.load(path)).__name__ == "LGBMClassifier"


def test_an_extra_setting_reads_the_measurements_model_and_holds_only_parleml_mlis_lists(tmp_path, monkeypatch):
    pytest.importorskip("lightgbm")
    table, asked = _table(), []

    def answers(kind, jobs, minutes):
        asked.extend((kind, job) for job in jobs)
        return [(None, "not run in this test", 0.0) for _ in jobs]

    monkeypatch.setattr(rules_tables, "_in_time", answers)
    main, strict = (next(u for u in rules_tables.units("by hand", 0, ["lightgbm"], (check,))
                         if (u.family, u.form, u.size) == ("lightgbm", "one-hot", "default"))
                    for check in ("main", "strict"))
    rules_tables._run_ours(main, table, tmp_path, threads=1, minutes=1)
    asked.clear()
    record = rules_tables._run_ours(strict, table, tmp_path, threads=1, minutes=1)
    assert "train_s" not in record and [path.stem for path in (tmp_path / "models").iterdir()] == [main.key]
    assert [m["method"] for m in record["methods"]] == list(rules_tables.OURS)
    assert [(kind, job[-1]) for kind, job in asked] == [("ours", baselines.SETTINGS["strict"])] * 2
    assert rules_tables._run_libraries(strict, table, tmp_path, minutes=1) is None


KEYS = {"fold": 0, "check": "main", "family": "lightgbm", "form": "one-hot", "size": "default"}


def _lists(table: str, method: str, check: str = "main", **measured: float) -> list[dict]:
    return [{**KEYS, "check": check, "table": table, "method": method, "kind": "list", "measure": measure,
             "value": float(value)} for measure, value in measured.items()]


def _models(**shares: float) -> pd.DataFrame:
    return pd.DataFrame([{**KEYS, "table": table, "base_rate": share, "average_precision": 0.5,
                          "precision_at_found": " ".join(["0.8"] * 100)} for table, share in shares.items()])


def test_a_count_of_rules_gets_no_verdict():
    rows = [row for i in range(8) for row in (
        *_lists(f"t{i}", "parleml-mli independent", separate=20 + i, average_precision=0.6 + i / 100),
        *_lists(f"t{i}", "SIRUS", separate=3, average_precision=0.4))]
    counted, ranked = (rules_report.compare(pd.DataFrame(rows), "parleml-mli independent", measure, "list").iloc[0]
                       for measure in ("separate", "average_precision"))
    assert (counted["ahead"], counted["may_say"]) == (8, rules_report.NO_VERDICT)
    assert (ranked["ahead"], ranked["may_say"]) == (8, "ahead")
    for measure in rules_report.COUNTS:
        assert "at the default settings" in rules_report.MEASURES[measure][2]


def test_the_report_reads_a_ranking_against_the_class_share_and_the_model_by_how_rare_the_class_is():
    models = _models(rare=0.02, common=0.4)
    rows = [*_lists("rare", "tree on the labels depth 3", average_precision=0.1, average_precision_gain=0.08),
            *_lists("rare", "tree on the labels depth 4", average_precision=0.2, average_precision_gain=0.18),
            *_lists("rare", "RIPPER", average_precision=0.3, average_precision_gain=0.28),
            *_lists("common", "RIPPER", average_precision=0.45, average_precision_gain=0.05)]
    ranks = rules_report.rankings(rules_report._of_model(pd.DataFrame(rows), models, "default"), models)
    grouped = rules_report.by_class_share(ranks).set_index(["group", "method"])
    tree, ripper = grouped.loc[("under 10%", "tree on the labels")], grouped.loc[("under 10%", "RIPPER")]
    assert tree["average_precision"] == 0.2 and tree["average_precision_of_model"] == pytest.approx(0.4)
    assert (ripper["tables"], ripper["class_share"], ripper["model_average_precision"]) == (1, 0.02, 0.5)
    assert grouped.loc[("all", "RIPPER"), "tables"] == 2 and ("10% to 25%", "RIPPER") not in grouped.index
    assert grouped.loc[("all", "RIPPER"), "average_precision"] == pytest.approx(0.375)


def test_a_list_that_does_not_reach_a_share_is_counted_and_has_no_precision_there():
    frame = pd.DataFrame([
        *_lists("t1", "RIPPER", rules=2, needed25_precision=0.9, needed25_found=0.3),
        *_lists("t2", "RIPPER", rules=1, needed25_precision=0.7, needed25_found=0.3, needed50_precision=0.6,
                needed50_found=0.5),
        *_lists("t3", "RIPPER", rules=0)])
    models = _models(t1=0.05, t2=0.1, t3=0.1)
    grouped = rules_report.at_shares(rules_report._precision_less_model(frame, models, "default"),
                                     rules_report._class_shares(models)).set_index("group")
    assert grouped["lists"].to_dict() == {"under 10%": 1, "10% to 25%": 2, "all": 3}
    found = grouped.loc["all"]
    assert found[["lists", "reach25", "reach50", "reach75"]].tolist() == [3, 2, 1, 0]
    assert found["precision25"] == pytest.approx(0.8) and found["less_model25"] == pytest.approx(0.0)
    assert found["precision50"] == 0.6 and np.isnan(found["precision75"])


def test_the_three_settings_are_read_on_the_models_all_of_them_ran_on():
    ours = "parleml-mli sequential"
    rows = [*_lists("rare", ours, rules=4, found=0.6, precision=0.3, status_holds_up=3, bar_precision=0.2,
                    average_precision=0.25),
            *_lists("rare", ours, "strict", rules=0, bar_precision=0.5, average_precision=0.1),
            *_lists("rare", ours, "permissive", rules=6, found=0.9, precision=0.2, status_holds_up=3,
                    bar_precision=0.1, average_precision=0.3),
            *_lists("elsewhere", ours, rules=9, found=1.0)]                  # the defaults alone: not compared
    models = _models(rare=0.1, elsewhere=0.1)
    found = rules_report.at_settings(pd.DataFrame(rows), models)
    assert found["setting"].tolist() == ["defaults", "strict", "permissive"] * 2          # its group, then all
    default, strict, loose = (row for _, row in found[found["group"] == "all"].iterrows())
    assert (default["tables"], default["rules"], default["holds_up"], strict["with_a_rule"]) == (1, 4, 0.75, 0)
    assert strict["found"] == 0.0 and np.isnan(strict["precision"])           # it lists nothing: no precision
    assert (default["bar_above_default"], strict["bar_above_default"], loose["bar_above_default"]) == (0, 1, 0)
    assert np.isnan(loose["average_precision"]) and np.isnan(loose["average_precision_of_model"])   # no ranking
    alone = pd.DataFrame(rows).replace({"method": {ours: "parleml-mli independent"}})
    assert rules_report.at_settings(alone, models)["average_precision_of_model"].iloc[-1] == pytest.approx(0.6)
    assert rules_report.at_settings(pd.DataFrame(rows[:8]), models).empty     # a run without the two settings


def test_a_run_recorded_without_the_ranking_still_gives_its_report(tmp_path, capsys):
    _small_run(tmp_path)
    assert rules_report.main([str(tmp_path), "--site", str(tmp_path)]) == 0
    assert rules_report.NOT_A_RANKING in capsys.readouterr().out
    site = pd.read_csv(tmp_path / "mli-rules-eval-small.csv")
    assert not {"ranking", "ranking_compare", "settings"} & set(site["section"])


def test_every_method_gives_one_kind_of_list_about_a_class():
    import rule_libraries

    named = [*rules_tables.OURS, *rule_libraries.LIBRARIES, "tree on the labels", "surrogate tree", "rulefit"]
    kinds = [*rules_report.FROM_THE_TOP, *rules_report.BY_THEMSELVES]
    assert sorted(named) == sorted(kinds) and len(set(kinds)) == len(kinds)


def test_the_report_ranks_independent_rules_and_never_a_list_read_from_the_top(tmp_path, capsys):
    out, unit = tmp_path / "run", {**KEYS, "table": "t"}
    (out / "units" / "ours").mkdir(parents=True)
    listed = {"rules": 2, "found": 0.6, "precision": 0.5, "average_precision": 0.4, "average_precision_gain": 0.3,
              "list_auc": 0.7, "needed25_rules": 1, "needed25_precision": 0.6, "needed25_found": 0.3}
    methods = [{"method": name, "seconds": 1.0, "outcome": "ok", "list": listed}
               for name in ("parleml-mli sequential", "parleml-mli independent", "RIPPER", "skope-rules")]
    model = {"auc": 0.9, "f1": 0.4, "average_precision": 0.5, "precision_at_found": " ".join(["0.8"] * 100)}
    (out / "units" / "ours" / "main.json").write_text(json.dumps(
        {**unit, "rows_test": 100, "base_rate": 0.1, "model": model, "methods": methods}), encoding="utf-8")
    (out / "run.ours.json").write_text(json.dumps({"suite": "kinds"}), encoding="utf-8")
    assert rules_report.main([str(out), "--site", str(out)]) == 0
    capsys.readouterr()
    site = pd.read_csv(out / "mli-rules-eval-kinds.csv", keep_default_na=False)
    top, alone = {"parleml-mli sequential", "RIPPER"}, {"parleml-mli independent", "skope-rules"}
    ranking, against = site[site["section"] == "ranking"], site[site["section"] == "ranking_compare"]
    assert set(ranking["method"]) == alone and set(ranking["part"]) == {"independent"}
    assert (set(against["method"]), set(against["against"])) == ({"parleml-mli independent"}, {"skope-rules"})
    for part, methods in (("sequential", top), ("independent", alone)):
        assert set(site[(site["section"] == "at_share") & (site["part"] == part)]["method"]) == methods
    ranked = site[(site["section"] == "compare") & site["measure"].isin(rules_report.RANKING)]
    assert set(ranked["part"]) == {"independent"} and set(ranked["against"]) == {"skope-rules"}
    assert not (site[site["section"] == "means"]["field"].isin(rules_report.RANKING)).any()
