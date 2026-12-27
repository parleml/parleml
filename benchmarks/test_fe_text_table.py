# SPDX-License-Identifier: MIT
"""Checks of one family's table over chosen tables, without fitting a model:
``python -m pytest test_fe_text_table.py``."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pytest

import fe_text_table
from recording import records


def _fit(dataset: str, arm: str, fold: int, score: float, columns: int, roster: str = "lightgbm") -> dict[str, Any]:
    return {"dataset": dataset, "arm": arm, "fold": fold, "roster": roster, "metric": "auc", "score": score,
            "rows_train": 100 if dataset == "small" else 900, "columns": {"LightGBM": {"mean": columns}}}


def _run() -> list[dict[str, Any]]:
    out = []
    for dataset in ("large", "small"):
        for fold, lift in ((0, 0.02), (1, -0.01)):
            out += [_fit(dataset, "autogluon", fold, 0.80, 10), _fit(dataset, "autogluon-prep", fold, 0.81, 500),
                    _fit(dataset, "parleml-fe", fold, 0.80 + lift, 30)]
    return [*out, _fit("large", "parleml-fe", 0, 0.99, 3, roster="linear")]


def test_a_table_has_one_line_per_table_smallest_first_with_the_folds_ahead_counted() -> None:
    table = fe_text_table.rows(fe_text_table.of_family(_run(), "lightgbm"), ("large", "small"))
    assert [line["dataset"] for line in table] == ["small", "large"] and list(table[0]) == fe_text_table.FIELDS
    line = table[0]
    assert (line["folds"], line["autogluon"], line["parleml"]) == (2, "0.8000", "0.8050")
    assert (line["ahead_autogluon"], line["ahead_tabprep"]) == (1, 1)
    # The mean of the two folds' reductions of 1 - AUC: 10% lower in one, 5% higher in the other.
    assert line["vs_autogluon_pct"] == "2.50"
    assert (line["cols_autogluon"], line["cols_tabprep"], line["cols_parleml"]) == ("10", "500", "30")


def test_a_table_without_every_arm_on_every_fold_a_failed_fit_and_an_unknown_table_are_refused() -> None:
    run = fe_text_table.of_family(_run(), "lightgbm")
    one_missing = [r for r in run if (r["dataset"], r["fold"], r["arm"]) != ("small", 1, "autogluon-prep")]
    with pytest.raises(ValueError, match="small: no fit for"):
        fe_text_table.rows(one_missing, ("small",))
    failed = [{**r, "score": None, "error": "MemoryError"} if (r["dataset"], r["fold"]) == ("small", 0) else r
              for r in run]
    with pytest.raises(ValueError, match=r"small fold 0 .* failed: MemoryError"):
        fe_text_table.rows(failed, ("small",))
    assert len(fe_text_table.rows(failed, ("large",))) == 1          # a failure on a table not asked for is no matter
    with pytest.raises(ValueError, match="does not hold: absent"):
        fe_text_table.rows(run, ("large", "absent"))


def test_a_results_file_packed_with_gzip_reads_as_the_plain_one(tmp_path: Path) -> None:
    lines = "".join(json.dumps(record) + "\n" for record in _run())
    plain, packed = tmp_path / "run.jsonl", tmp_path / "run.jsonl.gz"
    plain.write_text(lines, encoding="utf-8")
    packed.write_bytes(gzip.compress(lines.encode("utf-8")))
    assert list(records(packed)) == list(records(plain)) == _run()
    out = tmp_path / "table.csv"
    assert fe_text_table.main([str(packed), "--tables", "small,large", "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").splitlines()[1].startswith("small,auc,100,2,")
