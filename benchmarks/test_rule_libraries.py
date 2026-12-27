# SPDX-License-Identifier: MIT
"""Checks of the rule libraries' adapters (``rule_libraries.py``) on a small table where the class depends on two
columns: every library that is installed gives its rules in the common shape, ordered the same way, and a model that
decides every row when it is one. ``python -m pytest test_rule_libraries.py``."""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
import pytest

import rule_baselines as baselines
import rule_libraries

#: The import name of each library's module, for skipping a library that is not installed.
MODULES = {"RuleCOSI+": "rulecosi", "TE2Rules": "te2rules", "ruleopt RUX": "ruleopt", "skope-rules": "imodels",
           "SIRUS": "sirus", "RIPPER": "wittgenstein", "pysubgroup": "pysubgroup"}


def _xgboost_major() -> int:
    try:
        import xgboost
    except ImportError:
        return 0
    return int(xgboost.__version__.split(".")[0])


#: Libraries known not to run here (on every model when the model is None), with the reason.
BROKEN = {("ruleopt RUX", None): (sys.platform == "win32",
                                  "ruleopt 1.2.1 stops on Windows with NumPy 2 in its compiled solver: Buffer dtype "
                                  "mismatch, expected 'long' but got 'long long'"),
          ("TE2Rules", "xgboost"): (_xgboost_major() >= 3,
                                    "te2rules 1.0.2 reads XGBoost's base_score as a plain number; XGBoost 3 stores "
                                    "it as a list ('[2.3E-1]'): ValueError")}
#: The models each model-reading library is tried on (TE2Rules does not read LightGBM).
READS = {"RuleCOSI+": ("xgboost", "lightgbm", "sklearn"), "TE2Rules": ("xgboost", "sklearn"),
         "ruleopt RUX": ("xgboost", "lightgbm", "sklearn")}


def _table(rows: int = 1500, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(rows, 6)), columns=[f"x{i}" for i in range(6)])
    y = ((X["x0"] > 0.5) & (X["x1"] < 0.3)) | (X["x0"] > 1.5)
    noise = rng.random(rows) < 0.05
    return X, (y.to_numpy() ^ noise).astype(int)


@pytest.fixture(scope="module")
def split() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    X, y = _table()
    return X.iloc[:1000], y[:1000], X.iloc[1000:].reset_index(drop=True), y[1000:]


def _model(kind: str, X: pd.DataFrame, y: np.ndarray) -> object:
    if kind == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=20, max_depth=3, random_state=0, n_jobs=1).fit(X, y)
    if kind == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=20, max_depth=3, random_state=0, n_jobs=1, verbose=-1).fit(X, y)
    from sklearn.ensemble import GradientBoostingClassifier
    return GradientBoostingClassifier(n_estimators=20, max_depth=3, random_state=0).fit(X, y)


def _cases() -> list:
    out = []
    for label in rule_libraries.LIBRARIES:
        for kind in READS.get(label, (None,)):
            broken, reason = BROKEN.get((label, kind), BROKEN.get((label, None), (False, "")))
            marks = [pytest.mark.xfail(reason=reason, strict=False)] if broken else []
            out.append(pytest.param(label, kind, marks=marks, id=f"{label}-{kind or 'own fit'}"))
    return out


def _check_list(one: baselines.RuleList, y_train: np.ndarray, rows_train: int, rows_test: int) -> None:
    assert one.train.dtype == bool and one.test.dtype == bool
    assert one.train.shape == (len(one.texts), rows_train) and one.test.shape == (len(one.texts), rows_test)
    assert len(one.conditions) == len(one.texts) and all(c >= 0 for c in one.conditions)
    hits, rows = (one.train & (y_train == 1)).sum(axis=1), one.train.sum(axis=1)
    low = baselines.wilson_lower(hits, rows)
    assert np.all(np.diff(low) <= 1e-12), "the list is ordered by the lower bound of its training precision"
    assert len(one.texts) > 0 and np.max(hits / np.maximum(rows, 1)) > y_train.mean()


def _check_model(model: baselines.ReadableModel, rows_train: int, rows_test: int) -> None:
    assert model.decides_train.shape == (rows_train,) and model.decides_test.shape == (rows_test,)
    assert set(np.unique(model.decides_train)) <= {0, 1} and set(np.unique(model.decides_test)) <= {0, 1}
    assert model.rules >= 1 and model.conditions >= 0 and len(model.texts) >= 1


@pytest.mark.parametrize(("label", "kind"), _cases())
def test_a_library_gives_its_rules_in_the_common_shape(label: str, kind: str | None, split) -> None:
    pytest.importorskip(MODULES[label])
    X_train, y_train, X_test, y_test = split
    library = rule_libraries.LIBRARIES[label]
    model = _model(kind, X_train, y_train) if library.reads_model else None
    start = time.perf_counter()
    given = library.give(model, X_train, y_train, X_test, seed=0)
    print(f"{label} on {kind or 'its own fit'}: {time.perf_counter() - start:.1f} s")
    assert isinstance(given, rule_libraries.Given)
    assert given.target is not None or given.model is not None
    if given.target is not None:
        _check_list(given.target, y_train, len(X_train), len(X_test))
    if given.model is not None:
        _check_model(given.model, len(X_train), len(X_test))
        assert (given.model.decides_test == y_test).mean() > 0.7, "the rules decide this easy table well"


def test_ripper_rules_are_the_rows_its_own_predict_flags(split) -> None:
    pytest.importorskip("wittgenstein")
    X_train, y_train, X_test, _ = split
    given = rule_libraries.ripper_rules(None, X_train, y_train, X_test, seed=0)
    assert np.array_equal(given.target.train.any(axis=0), given.model.decides_train == 1)
    assert np.array_equal(given.target.test.any(axis=0), given.model.decides_test == 1)


def test_a_library_that_is_not_installed_is_not_applicable(monkeypatch, split) -> None:
    import builtins

    real = builtins.__import__

    def refuse(name: str, *args, **kwargs):
        if name.startswith("wittgenstein"):
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    X_train, y_train, X_test, _ = split
    with pytest.raises(baselines.NotApplicable, match="pip install wittgenstein"):
        rule_libraries.ripper_rules(None, X_train, y_train, X_test, seed=0)


def test_versions_names_every_package() -> None:
    found = rule_libraries.versions()
    assert set(found) == {one.package for one in rule_libraries.LIBRARIES.values()}
    assert all(isinstance(v, str) and v for v in found.values())


def test_on_category_columns_each_model_reading_library_answers_for_itself() -> None:
    from xgboost import XGBClassifier

    X, y = _table(rows=1500, seed=1)
    rng = np.random.default_rng(1)
    colour = rng.choice(["red", "blue", "green"], len(X))
    X = X.assign(colour=pd.Categorical(colour))
    y = (y.astype(bool) | ((colour == "red") & (X["x2"].to_numpy() > 1.0))).astype(int)
    X_train, y_train, X_test = X.iloc[:1000], y[:1000], X.iloc[1000:].reset_index(drop=True)
    model = XGBClassifier(n_estimators=20, max_depth=3, enable_categorical=True, tree_method="hist", random_state=0,
                          n_jobs=1).fit(X_train, y_train)
    for label, library in rule_libraries.LIBRARIES.items():
        if not library.reads_model:
            continue
        try:
            given = library.give(model, X_train, y_train, X_test, seed=0)
        except baselines.NotApplicable as exc:
            if "not installed" in str(exc):
                print(f"{label}: not installed")
                continue
            raise AssertionError(f"{label} was refused on the library's behalf: {exc}") from exc
        except Exception as exc:  # the library's own answer is what is recorded
            first = (str(exc).splitlines() or [""])[0]
            print(f"{label} on category columns: {type(exc).__name__}: {first}")
            continue
        assert isinstance(given, rule_libraries.Given)
        texts = (given.target.texts if given.target is not None else []) + (given.model.texts if given.model else [])
        on_colour = [text for text in texts if "colour" in text]
        print(f"{label} on category columns: returned rules; with the category column: {on_colour[:3]}")
