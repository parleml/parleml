# SPDX-License-Identifier: MIT
"""Checks of the run that explains plain models (``explain_models.py``) and of the rule lists it compares with
(``rule_baselines.py``), on values worked by hand, and on one small model through parleml-mli where it is installed:
``python -m pytest test_explain.py``."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import explain_models
import rule_baselines as baselines

SUITE = Path(__file__).resolve().parent / "suites" / "explain1.json"


def test_a_list_is_read_from_the_top_and_a_row_two_rules_flag_counts_once() -> None:
    y = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    flags = np.array([[1, 1, 0, 0, 0, 0, 0, 0],            # 2 rows, both positive
                      [0, 1, 1, 0, 0, 0, 0, 0],            # one new row, a negative
                      [0, 0, 0, 0, 1, 1, 1, 1]], dtype=bool)
    points = baselines.curve(flags, y)
    assert points["rules"].tolist() == [1, 2, 3]
    assert points["coverage"].tolist() == [2 / 8, 3 / 8, 7 / 8]
    assert points["precision"].tolist() == [1.0, 2 / 3, 3 / 7]
    assert points["recall"].tolist() == [2 / 3, 2 / 3, 1.0]


def test_equal_coverage_reads_a_list_at_exactly_that_share_of_the_rows() -> None:
    # 1,000 rows, 100 positives. Rule 1 flags 20 rows with 18 positives, rule 2 adds 30 rows with 17, rule 3 adds
    # 150 rows with 35.
    points = pd.DataFrame({"rules": [1, 2, 3], "coverage": [0.02, 0.05, 0.20], "precision": [0.9, 0.7, 0.35],
                           "recall": [0.18, 0.35, 0.70]})
    at_rule = baselines.at_coverage(points, 0.05)                       # exactly the first two rules
    assert at_rule == pytest.approx({"rules": 2, "coverage": 0.05, "precision": 0.7, "recall": 0.35})
    # 100 rows: the 50 of the first two rules (35 positives) and 50 of rule 3's 150 new rows, a third of its 35
    between = baselines.at_coverage(points, 0.10)
    assert between["rules"] == 3 and between["coverage"] == 0.10
    assert between["precision"] == pytest.approx((35 + 35 / 3) / 100)
    assert between["recall"] == pytest.approx((35 + 35 / 3) / 100)
    # 10 rows: half of the first rule's rows, at its precision
    assert baselines.at_coverage(points, 0.01) == pytest.approx(
        {"rules": 1, "coverage": 0.01, "precision": 0.9, "recall": 0.09})
    assert baselines.at_coverage(points, 0.25) is None                  # the list ends at 20% of the rows
    assert baselines.at_coverage(points.iloc[:0], 0.01) is None


def test_the_model_reference_is_the_highest_scores() -> None:
    y = np.array([0, 1, 0, 1, 0, 0, 0, 0, 0, 0])
    scores = np.array([0.1, 0.9, 0.8, 0.7, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1])
    found = baselines.model_reference(scores, y, 0.2)        # the two highest: a positive and a negative
    assert found == {"rules": 0, "coverage": 0.2, "precision": 0.5, "recall": 0.5}


def test_the_lower_bound_puts_a_rule_of_many_rows_before_a_perfect_rule_of_three() -> None:
    low = baselines.wilson_lower(np.array([3, 90, 0]), np.array([3, 100, 0]))
    assert low[1] > low[0] > 0 and low[2] == 0.0
    assert low[1] == pytest.approx(0.8256, abs=1e-3)         # the Wilson interval of 90 of 100 at 95%


def test_a_tree_baseline_gives_one_rule_per_leaf_with_its_path_and_orders_them_on_the_training_rows() -> None:
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=600), "b": rng.normal(size=600)})
    y = ((X["a"] > 0.5) & (X["b"] > 0)).astype(int).to_numpy()
    listed = baselines.tree_rules("tree on the labels", X.iloc[:400], y[:400], y[:400], X.iloc[400:], depth=2,
                                  seed=0, classify=True)
    assert listed.method == "tree on the labels depth 2"
    assert listed.train.shape == (len(listed.texts), 400) and listed.test.shape == (len(listed.texts), 200)
    assert listed.train.sum(axis=0).tolist() == [1] * 400            # every row is in exactly one leaf
    assert "a > " in listed.texts[0] and "b > " in listed.texts[0] and listed.conditions[0] == 2
    precision = [(row & (y[:400] == 1)).sum() / row.sum() for row in listed.train]
    assert precision[0] == max(precision)


def test_the_suite_names_the_table_its_licence_and_a_pinned_file() -> None:
    suite = json.loads(SUITE.read_text(encoding="utf-8"))
    (entry,) = suite["datasets"]
    assert entry["licence"] and entry["origin"]
    assert all(len(f["sha256"]) == 64 for f in entry["files"])
    assert entry["target"] in entry["columns"] and set(entry["drop"]) <= set(entry["columns"])


def test_the_one_hot_form_has_python_names_and_both_forms_share_their_rows(tmp_path: Path,
                                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    raw = pd.DataFrame({"V1": [30.0, 41.0, 52.0, 63.0] * 10, "V2": pd.Categorical(["blue-collar", "self.emp"] * 20),
                        "V3": [5.0] * 40, "Class": pd.Categorical(["1", "1", "2", "1", "1"] * 8)})
    path = tmp_path / "toy.pq"
    raw.to_parquet(path)
    entry = {"name": "toy", "files": [{"url": "https://example.invalid/toy.pq", "format": "parquet", "sha256": "0"}],
             "columns": ["age", "job", "leak", "y"], "target": "y", "positive": "2", "drop": ["leak"],
             "split": {"held_out": 0.25, "seed": 0}}
    monkeypatch.setattr(explain_models.role_tables, "files", lambda entry, cache: {entry["files"][0]["url"]: path})
    table = explain_models.load(entry, tmp_path)
    assert list(table.train["columns"].columns) == ["age", "job"] and table.categorical == ["job"]
    assert list(table.train["one-hot"].columns) == ["age", "job_blue_collar", "job_self_emp"]
    # 10 held-out rows, parted by class into 5 choosing rows and 5 test rows
    assert (len(table.y_train), len(table.y_choose), len(table.y_test)) == (30, 5, 5)
    assert table.y_train.mean() == table.y_choose.mean() == table.y_test.mean() == 0.2    # stratified on the target
    assert (table.train["columns"]["age"] == table.train["one-hot"]["age"]).all()
    given = table.given()                                  # what a baseline is fitted on: training and choosing rows
    assert len(given.y_train) == len(given.train["one-hot"]) == 35 and given.test is table.test


def _toy_table(rows: int = 1200) -> explain_models.Table:
    """A table of two numeric columns and a category, a positive class of about a fifth, split and parted as
    :func:`explain_models.load` does it (70% training rows, the held-out rows halved by class)."""
    from sklearn.model_selection import train_test_split

    import rules_tables

    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"a": rng.normal(size=rows), "b": rng.normal(size=rows),
                          "kind": pd.Categorical(rng.choice(["x", "y", "z"], size=rows))})
    y = (((frame["a"] > 0.6) & (frame["b"] > -0.5)) | ((frame["kind"] == "z") & (frame["b"] > 1.0))).to_numpy()
    y = (y ^ (rng.random(rows) < 0.05)).astype(int)
    one_hot = pd.get_dummies(frame, columns=["kind"], dtype=float)
    train_idx, held_idx = train_test_split(np.arange(rows), test_size=0.3, stratify=y, random_state=0)
    choose_idx, test_idx = rules_tables.part_held_out(held_idx, y)
    forms = {"columns": frame, "one-hot": one_hot}

    def part(of: np.ndarray) -> dict[str, pd.DataFrame]:
        return {k: f.iloc[of].reset_index(drop=True) for k, f in forms.items()}

    return explain_models.Table("toy", 0, part(train_idx), part(choose_idx), part(test_idx), y[train_idx],
                                y[choose_idx], y[test_idx], ["kind"])


def test_our_lists_are_chosen_on_the_choosing_rows_and_every_held_out_number_is_on_the_test_rows(
        tmp_path: Path) -> None:
    # Design 1 handed parleml-mli every held-out row, so its lists were measured partly on the rows that chose them,
    # and built the error tree and permutation importance on the training rows: each assert below failed there.
    pytest.importorskip("parleml_mli")
    pytest.importorskip("imodels")
    table = _toy_table()
    frames = explain_models.explain("decision_tree", table, tmp_path, threads=1)
    n_train, n_test = len(table.y_train), len(table.y_test)
    model = frames["models"].iloc[0]
    assert (model["rows_choose"], model["rows_test"]) == (len(table.y_choose), n_test)
    assert model["sequential_rules"] > 0
    # The library's own Test numbers of a list (its curve) are those the script reads off the test rows by itself.
    ours = frames["curves"][frames["curves"]["method"] == "parleml-mli sequential"]
    assert np.allclose(ours["coverage_test"] * n_test, np.round(ours["coverage_test"] * n_test))
    lists = frames["lists"].set_index("method")
    whole = ours.iloc[-1]
    assert whole["coverage_test"] == pytest.approx(lists.loc["parleml-mli sequential", "coverage_test"])
    assert whole["precision_test"] == pytest.approx(lists.loc["parleml-mli sequential", "precision_test"])
    # The rules' own Test rows: within the test rows, never more.
    rules = frames["rules"][frames["rules"]["method"] == "sequential"]
    assert rules["n_covered_holdout"].max() <= n_test
    # A baseline is fitted on the training and the choosing rows and read on the test rows.
    tree = frames["curves"][frames["curves"]["method"] == "tree on the labels depth 3"]
    assert tree["coverage_train"].iloc[-1] == pytest.approx(1.0)          # its leaves cover every row it was fitted on
    flagged = frames["baseline_rules"][frames["baseline_rules"]["method"] == "tree on the labels depth 3"]
    assert flagged["rows_train"].sum() == n_train + len(table.y_choose) and flagged["rows_test"].sum() == n_test
    # Permutation importance and the error tree read the test rows; the surrogate is grown on the training rows.
    assert model["importance_rows"] == f"test rows ({n_test:,})"
    assert model["error_tree_rows"] == f"test rows ({n_test:,})"
    assert model["surrogate_rows"] == f"training rows ({n_train:,})"


def test_a_folder_of_another_design_is_refused(tmp_path: Path) -> None:
    (tmp_path / "run.json").write_text(json.dumps({"suite": "explain1", "rows_test": 13564}), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"design 1.*not read"):
        explain_models.recorded(tmp_path)
    with pytest.raises(SystemExit, match="design 1"):
        explain_models.main(["--rule-libraries", "--out", str(tmp_path), "--suite", str(SUITE)])
    (tmp_path / "run.json").write_text(json.dumps({"design": explain_models.DESIGN}), encoding="utf-8")
    assert explain_models.recorded(tmp_path)["design"] == explain_models.DESIGN


def test_every_family_names_a_form_of_the_table() -> None:
    assert len(explain_models.FAMILIES) == 9
    assert {family.frame for family in explain_models.FAMILIES.values()} == {"columns", "one-hot"}


def test_any_rules_are_read_most_precise_first_and_a_rule_of_no_training_row_is_left_out() -> None:
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    train = np.array([[1, 1, 0, 1, 1, 0, 0, 0],       # 2 of 4
                      [0, 0, 0, 0, 0, 0, 0, 0],       # flags no training row
                      [1, 1, 1, 0, 0, 0, 0, 0]], dtype=bool)   # 3 of 3
    test = np.array([[1, 0], [1, 1], [0, 1]], dtype=bool)
    listed = baselines.most_precise_first("ours", ["half", "none", "all"], train, test, [2, 1, 3], y)
    assert listed.texts == ["all", "half"] and listed.conditions == [3, 2]
    assert listed.test.tolist() == [[False, True], [True, False]]


def _two_blocks() -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(1500, 4)), columns=["a", "b", "c", "d"])
    y = (((X["a"] > 0.5) & (X["b"] < 0.2)) | (X["c"] > 1.5)).astype(int).to_numpy()
    return X, y


def test_skope_rules_gives_rules_for_the_positive_class_with_the_rows_each_flags() -> None:
    pytest.importorskip("imodels")
    X, y = _two_blocks()
    build, reads_model = baselines.LIBRARIES["skope-rules"]
    listed = build(None, X.iloc[:1000], y[:1000], X.iloc[1000:], seed=0)
    assert not reads_model and listed.method == "skope-rules" and listed.texts
    assert listed.train.shape == (len(listed.texts), 1000) and listed.test.shape == (len(listed.texts), 500)
    first = X.iloc[:1000].eval(listed.texts[0]).to_numpy()
    assert np.array_equal(first, listed.train[0]) and y[:1000][first].mean() > 0.8


def test_rulecosi_is_read_first_rule_wins_and_only_its_rules_for_the_positive_class_are_kept() -> None:
    pytest.importorskip("rulecosi")
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    X, y = _two_blocks()
    build, reads_model = baselines.LIBRARIES["RuleCOSI+"]
    assert reads_model
    for model in (RandomForestClassifier(n_estimators=20, max_depth=4, random_state=0),
                  GradientBoostingClassifier(n_estimators=20, random_state=0)):
        listed = build(model.fit(X.iloc[:1000], y[:1000]), X.iloc[:1000], y[:1000], X.iloc[1000:], seed=0)
        assert listed.method == "RuleCOSI+" and listed.texts
        assert listed.train.sum(axis=0).max() == 1               # a row belongs to one rule: the first that covers it
        flagged = listed.test.any(axis=0)
        assert y[1000:][flagged].mean() > 0.8 and flagged.mean() < 0.5
    with pytest.raises(baselines.NotApplicable, match="does not read a LogisticRegression"):
        build(LogisticRegression().fit(X, y), X, y, X, seed=0)
    wide = X.assign(kind=pd.Categorical(np.where(X["d"] > 0, "x", "y")))
    with pytest.raises(baselines.NotApplicable, match="numeric columns only"):
        build(RandomForestClassifier(n_estimators=3).fit(X, y), wide, y, wide, seed=0)


def test_a_library_pass_replaces_its_own_earlier_rows_and_leaves_the_others(tmp_path: Path) -> None:
    path = tmp_path / "comparison.csv"
    pd.DataFrame({"family": ["rf", "rf", "gb"], "method": ["RuleCOSI+", "rulefit 30 rules", "RuleCOSI+"],
                  "precision": [0.1, 0.2, 0.3]}).to_csv(path, index=False)
    new = pd.DataFrame({"family": ["rf"], "method": ["RuleCOSI+"], "precision": [0.9]})
    explain_models._replace(path, new, "rf", ["RuleCOSI+", "skope-rules"])
    after = pd.read_csv(path)
    assert sorted(zip(after["family"], after["method"], after["precision"], strict=True)) == [
        ("gb", "RuleCOSI+", 0.3), ("rf", "RuleCOSI+", 0.9), ("rf", "rulefit 30 rules", 0.2)]


def test_a_report_without_seconds_has_no_time_and_keeps_the_rest() -> None:
    pytest.importorskip("matplotlib")
    import explain_report

    family = next(iter(explain_models.FAMILIES))
    models = pd.DataFrame([{
        "family": family, "label": "A model", "reads": "columns", "columns": 3, "rows_train": 10, "rows_choose": 5,
        "rows_test": 5, "positives_test": 2, "auc": 0.8, "profile_s": 4.0, "rules_s": 3.0, "explanations_s": 2.0,
        "error_tree_s": 1.0, "train_s": 9.0, "explain_s": 10.0}])
    libraries = pd.DataFrame([{"family": family, "library": "RuleCOSI+", "reads": "the fitted model", "rules": 4,
                               "seconds": 12.0, "note": ""}])
    tables = {"models": models, "libraries": libraries, "comparison": pd.DataFrame(), "curves": pd.DataFrame()}
    bare = explain_report.without_seconds(tables)
    timed = explain_report.models_table(models)
    assert [c for c in timed if c.endswith(", s")] == [f"{step}, s" for step in explain_report.STEPS.values()]
    assert list(explain_report.models_table(bare["models"])) == [c for c in timed if not c.endswith(", s")]
    assert "seconds" in explain_report.libraries_table(libraries)
    assert "seconds" not in explain_report.libraries_table(bare["libraries"])
    site = explain_report.site_tables(bare, [family])["mli-results.csv"].iloc[0]
    assert site["auc"] == 0.8 and all(site[key] == "" for key in (*explain_report.STEPS, "train_s"))


def _three_rules() -> tuple[baselines.RuleList, np.ndarray, np.ndarray]:
    """Ten training and ten held-out rows, four positives each, and three rules: two that say "positive" (all of
    one's training rows and two of the other's three are positive) and one that describes the negatives."""
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    flags = np.array([[1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
                      [0, 1, 1, 0, 1, 0, 0, 0, 0, 0],
                      [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]], dtype=bool)
    return baselines.RuleList("three", ["a > 1", "b > 1", "c > 1"], flags, flags.copy(), [1, 1, 1]), y, y.copy()


def test_what_a_list_is_about_counts_only_the_rules_that_say_the_positive_class() -> None:
    one, y, y_test = _three_rules()
    found = baselines.about(one, y, y_test)
    assert (found["rules"], found["target_rules"]) == (3, 2)
    # together the two target rules flag rows 0, 1, 2 and 4: four of ten rows, three of them positive, of four
    assert found["coverage_test"] == pytest.approx(0.4)
    assert found["precision_test"] == pytest.approx(0.75)
    assert found["recall_test"] == pytest.approx(0.75)
    # they share row 1 of the four rows either flags
    assert found["shared_rows"] == pytest.approx(0.25)
    leaves = baselines.RuleList("leaves", one.texts[::2], one.train[::2], one.test[::2], [1, 1])
    alone = baselines.about(leaves, y, y_test)
    assert alone["target_rules"] == 1 and np.isnan(alone["shared_rows"])       # one target rule has no pair


def test_a_row_per_rule_has_its_rows_and_its_precision_on_both_sets() -> None:
    one, y, y_test = _three_rules()
    rows = baselines.rule_rows(one, y, y_test)
    assert list(rows["rank"]) == [1, 2, 3] and list(rows["text"]) == one.texts
    assert list(rows["rows_train"]) == [2, 3, 5]
    assert list(rows["precision_test"]) == pytest.approx([1.0, 2 / 3, 0.0])


def test_the_rules_apart_are_the_most_precise_ones_that_share_few_rows() -> None:
    y = np.array([1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0])
    flags = np.zeros((4, 12), dtype=bool)
    flags[0, :4] = True                      # four rows, all positive: the most precise
    flags[1, :5] = True                      # the same rows and a negative one: shares four of five rows with it
    flags[2, 5:8] = True                     # other rows, two of three positive
    flags[3, 8:] = True                      # negatives only
    one = baselines.RuleList("r", ["a", "b", "c", "d"], flags, flags.copy(), [1, 1, 1, 1])
    assert baselines.apart(one, y, top=3).texts == ["a", "c", "d"]
    assert baselines.apart(one, y, top=2, shared=1.0).texts == ["a", "b"]     # nothing is too alike: the plain order


def _answers(send) -> None:
    send.send(("a list", ""))


def _never_ends(send) -> None:
    import time

    time.sleep(120)


def test_a_library_that_does_not_finish_is_stopped_and_recorded() -> None:
    assert explain_models._in_time(_answers, (), minutes=1.0) == ("a list", "")
    found, why = explain_models._in_time(_never_ends, (), minutes=0.05)
    assert found is None and why == "did not finish in 0.05 minutes and was stopped"


def test_a_step_the_family_lacks_keeps_the_librarys_message_and_any_other_failure_is_recorded_as_failed(
        capsys: pytest.CaptureFixture[str]) -> None:
    def lacks() -> None:
        raise RuntimeError("extract_rules: no rule list could be extracted (independent: TypeError: no trees)")

    def breaks() -> None:
        raise AttributeError("'RuleList' object has no attribute 'renamed'")

    assert explain_models._timed(lambda: 7, "toy: step")[::2] == (7, "")
    out, _, note = explain_models._timed(lacks, "toy: extract_rules", unavailable=(RuntimeError,))
    assert out is None and note == "RuntimeError: extract_rules: no rule list could be extracted (independent: " \
                                   "TypeError: no trees)"
    assert capsys.readouterr().err == ""
    out, _, note = explain_models._timed(breaks, "toy: extract_rules", unavailable=(RuntimeError,))
    assert out is None and note == "failed: AttributeError: 'RuleList' object has no attribute 'renamed'"
    assert "toy: extract_rules failed: AttributeError" in capsys.readouterr().err
    _, _, note = explain_models._timed(lacks, "toy: error tree")
    assert note.startswith("failed: RuntimeError: ")
