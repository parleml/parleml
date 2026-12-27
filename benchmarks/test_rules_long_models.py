# SPDX-License-Identifier: MIT
"""Checks of what ``rules_long_models.py`` reads of a model: the rounds it kept, its first rounds alone, and how two
decisions are set side by side. ``python -m pytest test_rules_long_models.py``."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import rules_long_models as long
import rules_side_by_side as side

FAMILIES = ("lightgbm", "xgboost", "catboost")


@pytest.fixture(scope="module")
def rows():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(600, 3)), columns=["a", "b", "c"])
    return X, (X["a"] + X["b"] ** 2 + rng.normal(size=600) > 1).to_numpy().astype(int)


@pytest.fixture(scope="module", params=FAMILIES)
def stopped(request, rows):
    """A model of each library whose training was ended early, and its family."""
    unit = side.Unit("t", 0, request.param, shape="rate-0.3")
    model, held = long.trained(unit, *rows, threads=1)
    assert held == 120                                                    # a fifth of the training rows
    return model, request.param


def test_the_rounds_kept_are_those_the_model_predicts_with(stopped, rows):
    model, family = stopped
    kept = long.rounds_kept(model, family)
    assert 0 < kept < long.ROUNDS
    np.testing.assert_allclose(long.scores_after(model, family, rows[0], kept), model.predict_proba(rows[0])[:, 1])
    assert np.abs(long.scores_after(model, family, rows[0], 1) - model.predict_proba(rows[0])[:, 1]).max() > 0.01
    assert long.learning_rate(model, family) == pytest.approx(0.3)


@pytest.mark.parametrize("family", FAMILIES)
def test_a_model_nothing_ends_early_keeps_every_round(family, rows):
    model, held = long.trained(side.Unit("t", 0, family), *rows, threads=1)
    assert (long.rounds_kept(model, family), held) == (long.FIRST, 0)


def test_the_settings_changed_are_the_rounds_and_the_rate():
    assert long.changed(side.Unit("t", 0, "xgboost")) == {}
    assert long.changed(side.Unit("t", 0, "xgboost", shape="rate-0.03")) == {"n_estimators": 5000,
                                                                            "learning_rate": 0.03}
    assert long.changed(side.Unit("t", 0, "catboost", shape="rounds-1000")) == {"iterations": 1000}


def test_the_first_rounds_beside_the_model():
    # Right order, but no score has reached the cut yet: nothing is named at the cut, and all of it at an equal number.
    first, model = np.array([0.2, 0.3, 0.1, 0.4]), np.array([False, True, False, True])
    said = long.beside(first, model, 0.5)
    assert (said["agreement"], said["agreement_equal_number"]) == (0.5, 1)
    assert (said["named"], said["named_by_model"]) == (0, 0.5)
    assert said["kappa"] == 0                                             # naming no row agrees by chance alone
    assert long.beside(first, model, 0.25)["agreement"] == 1


def test_only_catboost_has_a_model_of_1000_rounds():
    shapes = {family: [u.shape for u in long.units(["t"], [family], [0.1])] for family in FAMILIES}
    assert shapes == {"lightgbm": ["default", "rate-0.1"], "xgboost": ["default", "rate-0.1"],
                      "catboost": ["default", "rate-0.1", "rounds-1000"]}


@pytest.mark.parametrize(("differ", "outcome", "asked", "made"), [
    (3, "ok", False, False), (4, "ok", False, True), (0, "ok", True, True), (0, "stopped", False, True)])
def test_every_round_is_read_where_the_first_do_not_speak_for_the_model(tmp_path, monkeypatch, differ, outcome, asked,
                                                                       made):
    # A hundred rows, all of them named by the model; its first rounds miss ``differ`` of them.
    results, unit = long.Results(tmp_path), side.Unit("t", 0, "xgboost", shape="rate-0.1")
    monkeypatch.setattr(long, "fit", lambda *_: None)
    monkeypatch.setattr(side, "within", lambda _, method, *__: {"outcome": outcome, "threshold": 0.4, "method": method})
    for path in (results.about(unit), results.scores(unit)):
        path.parent.mkdir(parents=True, exist_ok=True)
    results.about(unit).write_text('{"rounds_kept": 101}', encoding="utf-8")
    np.savez(results.scores(unit), first=np.r_[np.zeros(differ), np.ones(100 - differ)], test=np.ones(100),
             test_decides=np.ones(100, dtype=bool))
    long.run_ours(results, unit, None, 1, 1, asked)
    assert results.read(unit, side.OURS) is not None
    assert (results.read(unit, long.EVERY) is not None) == made


def test_the_list_of_every_round_is_asked_for_by_name():
    assert side.METHODS[long.EVERY] == {**side.METHODS[side.OURS], "max_trees": None}
