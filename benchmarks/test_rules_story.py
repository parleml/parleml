# SPDX-License-Identifier: MIT
"""Checks of the rows ``rules_story.py`` writes for the long models. ``python -m pytest test_rules_story.py``."""
from __future__ import annotations

import json
from types import ModuleType
from typing import Any

import pytest

import rules_side_by_side as side
import rules_story as story


def _listed(rules: int, conditions: int, by_share: float, at_half: float, read: int) -> dict[str, Any]:
    return {"outcome": "ok", "rounds_read": read, "rules": rules, "conditions": conditions,
            "agreement_threshold": by_share, "agreement_half": at_half, "processor_seconds": 2.0}


def _model(rounds: int, first: tuple[int, int, float, float], every: tuple[int, int, float, float] | None = None,
           shape: str = story.SLOW, table: str = "t") -> dict[str, Any]:
    lists = {"default": _listed(*first, read=min(rounds, 100))}
    if every:
        lists["every_round"] = _listed(*every, read=rounds)
    return {"table": table, "shape": shape, "rounds_kept": rounds, "learning_rate": 0.01, "build": "b", "lists": lists}


def _rows(records: list[dict[str, Any]]) -> dict[tuple[str, str, str], Any]:
    return {(row.get("part", ""), row.get("measure", ""), row["field"]): row["value"]
            for row in story.long_rows(records)}


def test_the_rows_are_means_over_the_slow_models_of_more_rounds_than_are_read():
    rows = _rows([
        _model(300, (2, 3, 0.90, 0.80), (4, 5, 0.94, 0.86)),
        _model(500, (4, 7, 0.98, 0.90), table="u"),                      # its first rounds speak for it: one list
        _model(100, (9, 9, 0.50, 0.50)),                                 # no more rounds than are read
        _model(900, (9, 9, 0.50, 0.50), (9, 9, 0.50, 0.50), shape="rate-0.1"),   # another kind of model
    ])
    assert [rows["", "", field] for field in ("learning_rate", "rounds_read", "build", "tables", "rounds_least",
                                               "rounds_most")] == [0.01, 100, "b", 2, 300, 500]
    assert (rows["first rounds", "", "models"], rows["first rounds", "", "gave"]) == (2, 2)
    assert (rows["first rounds", "rules", "mean"], rows["first rounds", "agreement_threshold", "mean"]) == (3, 0.94)
    # Every round was read for one of the two, so the two lists are set side by side on that one alone.
    assert (rows["every round", "", "models"], rows["first rounds, the same models", "", "models"]) == (1, 1)
    assert rows["first rounds, the same models", "agreement_half", "mean"] == 0.80
    assert (rows["every round", "conditions", "mean"], rows["every round", "agreement_half", "mean"]) == (5, 0.86)


def test_a_list_that_did_not_finish_is_counted_and_left_out_of_the_means():
    stopped = _model(400, (1, 1, 0.5, 0.5))
    stopped["lists"]["default"] = {"outcome": "did not finish in 10 minutes", "rounds_read": 100}
    rows = _rows([_model(300, (2, 3, 0.90, 0.80)), stopped])
    assert (rows["first rounds", "", "models"], rows["first rounds", "", "gave"]) == (2, 1)
    assert rows["first rounds", "rules", "mean"] == 2
    assert ("every round", "rules", "mean") not in rows                  # no model was read both ways


def test_no_slow_model_and_models_of_two_builds_stop_the_files():
    with pytest.raises(SystemExit, match=r"rules_story\.py ours"):
        story.long_rows([_model(100, (2, 3, 0.9, 0.8))])
    with pytest.raises(SystemExit, match="differ in their build"):
        story.long_rows([_model(300, (2, 3, 0.9, 0.8)), {**_model(300, (2, 3, 0.9, 0.8)), "build": "c"}])


def test_a_fresh_pass_sets_aside_the_long_models_own_list_too(tmp_path):
    lists = tmp_path / "lists"
    lists.mkdir()
    for name, method in (("a", side.OURS), ("b", f"{side.OURS}, every round"), ("c", "RuleCOSI+")):
        (lists / f"{name}.json").write_text(json.dumps({"method": method}), encoding="utf-8")
    assert story.start_afresh(side.Results(tmp_path), every=True) == 2
    assert [path.name for path in lists.glob("*.json")] == ["c.json"]


def test_the_story_runs_the_long_models_as_a_program_of_their_own():
    # rules_long_models.py adds a list to the methods of rules_side_by_side.py, whose passes make every method they
    # know. So the story never imports it.
    assert not any(isinstance(value, ModuleType) and value.__name__ == "rules_long_models"
                   for value in vars(story).values())
