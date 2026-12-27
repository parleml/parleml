# SPDX-License-Identifier: MIT
"""Tests of ``archetype_tables.py``: the agreement of two groupings, the site's rows from measured ones, and one
small model through both groupings of parleml-mli."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import archetype_tables


def test_agreement_is_one_for_the_same_grouping_under_other_names_and_near_zero_for_an_unrelated_one():
    first = np.array([0, 0, 0, 1, 1, 1, -1, -1])
    assert archetype_tables.agreement(first, np.array([5, 5, 5, 2, 2, 2, 9, 9])) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    assert abs(archetype_tables.agreement(rng.integers(0, 3, 600), rng.integers(0, 3, 600))) < 0.05


def _measured(table: str, fold: int, grouping: str, archetypes: int, cover: float, purity: float, repeat: float
              ) -> dict[str, object]:
    return {"table": table, "fold": fold, "grouping": grouping, "rows_train": 800, "class_rows": 200 + fold,
            "rows_test": 200, "class_rows_test": 50, "archetypes": archetypes, "in_no_archetype": 0.1,
            "cover": cover, "purity": purity, "repeat": repeat, "seconds": 1.0}


def test_the_sites_rows_average_the_folds_and_keep_a_grouping_that_found_nothing_as_none():
    few, dense = archetype_tables.GROUPINGS
    measured = pd.DataFrame([
        _measured("one_table", 0, few, 4, 0.60, 0.90, 0.80), _measured("one_table", 1, few, 6, 0.70, 0.80, 0.60),
        _measured("one_table", 0, dense, 30, 0.40, 0.95, 0.30), _measured("one_table", 1, dense, 40, 0.20, 0.85, 0.50),
        _measured("nothing", 0, few, 3, 0.30, 0.50, 0.60), _measured("nothing", 0, dense, 0, 0.0, np.nan, np.nan),
        _measured("half_run", 0, few, 3, 0.30, 0.50, 0.60),
    ])
    site = archetype_tables.site_rows(measured).set_index("table")
    assert list(site.index) == ["one_table", "nothing"]                 # a table without both groupings is left out
    one = site.loc["one_table"]
    assert (one["title"], one["class_rows"], one["archetypes"], one["dense_archetypes"]) == ("one table", 200, 5, 35)
    assert one[["cover", "purity", "repeat"]].tolist() == pytest.approx([0.65, 0.85, 0.70])
    assert one[["dense_cover", "dense_purity", "dense_repeat"]].tolist() == pytest.approx([0.30, 0.90, 0.40])
    nothing = site.loc["nothing"]
    assert nothing["dense_archetypes"] == 0 and nothing["dense_cover"] == 0.0
    assert np.isnan(nothing["dense_purity"]) and np.isnan(nothing["dense_repeat"])


@pytest.mark.parametrize("grouping", archetype_tables.GROUPINGS)
def test_a_small_model_is_measured_by_each_grouping(grouping: str):
    pytest.importorskip("parleml_mli")
    from lightgbm import LGBMClassifier
    from sklearn.datasets import make_classification

    X, y = make_classification(n_samples=900, n_features=8, n_informative=5, weights=[0.7], random_state=0)
    X = pd.DataFrame(X, columns=[f"c{i}" for i in range(8)])
    model = LGBMClassifier(n_estimators=30, random_state=0, n_jobs=1, verbose=-1).fit(X.iloc[:700], y[:700])
    row = archetype_tables.measure(model, grouping, X.iloc[:700].reset_index(drop=True), y[:700],
                                   X.iloc[700:].reset_index(drop=True), y[700:], threads=1)
    assert row["grouping"] == grouping and row["class_rows"] == int(y[:700].sum())
    assert 0.0 <= row["cover"] <= 1.0 and 0.0 <= row["in_no_archetype"] <= 1.0
    if grouping == archetype_tables.GROUPINGS[0]:
        assert 1 <= row["archetypes"] <= 12 and 0.0 <= row["purity"] <= 1.0 and -1.0 <= row["repeat"] <= 1.0
