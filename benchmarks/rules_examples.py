# SPDX-License-Identifier: MIT
"""The lists of ``rules_side_by_side.py`` as a reader sees them, one under the other for the same model.

    python rules_examples.py                             # the six models of EXAMPLES, as Markdown
    python rules_examples.py --only credit_card_clients_default:xgboost

For each model: parleml-mli's all-class list, a decision tree of the same size, the first rules of RuleCOSI+'s list,
and parleml-mli's two sequential lists, from the lists the run saved. Each rule stands with the test rows it decides and
how many of them are of the class; under each list stand its size, the two shares of
conditions that can go (``rules_side_by_side.py``), and how often it gives the model's answer. The data file also has
what each piece is worth: the agreement left without it (:func:`costs`), and a second file has the further models of
:data:`MORE`. Every list is
written by the same function, with the bounds as parleml-mli prints its own: whole-number columns with whole-number
bounds, no thousands separators, never fewer digits than the whole part and one decimal, and as many as decide every row
of the table as the exact bound does; a range as one condition, a
yes/no column of a category as "is" or "is not", and a column with two values by the value asked for.
"""
from __future__ import annotations

import argparse
import json
import operator
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import rule_reading as reading
import rules_side_by_side as side
import rules_tables as tables
import tabarena

#: The models shown: the table, the booster, what a row of the class is called and what any other row is.
EXAMPLES = {
    "E-CommereShippingData:lightgbm": ("on time", "late"),
    "credit_card_clients_default:xgboost": ("defaults", "pays"),
    "online_shoppers_intention:catboost": ("buys", "leaves"),
    "bank_marketing:lightgbm": ("subscribes", "does not"),
    "taiwanese_bankruptcy_prediction:lightgbm": ("bankrupt", "not bankrupt"),
    "Marketing_Campaign:gradient_boosting": ("accepts", "declines"),
}
#: Further models of one table, in ``examples-more.json``: a booster on the category columns as they are, and the two
#: models of scikit-learn that TE2Rules reads, at stock settings and with deeper trees.
MORE = {"online_shoppers_intention": ("buys", "leaves", (("catboost", "columns", "default"),
                                                         ("gradient_boosting", "one-hot", "default"),
                                                         ("random_forest", "one-hot", "default"),
                                                         ("gradient_boosting", "one-hot", "deep")))}
#: The lists shown of a booster and of scikit-learn's gradient boosting, the model TE2Rules reads.
SHOWN_LISTS = {True: (side.OURS, side.TREE, "RuleCOSI+", side.SEQUENTIAL, side.SHARPEST, side.INDEPENDENT),
               False: (side.SEQUENTIAL, side.SHARPEST, "TE2Rules")}
#: How many rules of a long list are printed.
SHOWN_RULES = 8
#: How many values of a set of categories are written out.
SHOWN_VALUES = 5


#: What each comparison of a bound means.
COMPARES = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le, "==": operator.eq}


def two_values(column: pd.Series) -> tuple[Any, ...]:
    """The two values of a column that has exactly two, in order, or nothing. A column with a missing value has none:
    "not no" is then "yes or missing", and is written as it is. The tables hold a missing category as its text."""
    if column.isna().any() or column.isin(["nan", "None", "<NA>", "NaT"]).any():
        return ()
    values = sorted(column.unique())
    return tuple(values) if len(values) == 2 else ()


def number(value: float, digits: int = 4) -> str:
    """A number of a condition as parleml-mli prints it: so many significant digits, but the whole part and its first
    decimal always, and no thousands separators (``1138.1``)."""
    if abs(value) >= 1e15:
        return f"{value:.{digits}g}"
    return str(int(value)) if value == int(value) else f"{value:.{max(digits, len(str(int(abs(value)))) + 1)}g}"


class Wording:
    """How the bounds of a table's columns are written for a reader. A condition on a column with two values names the
    one it asks for ("housing is yes", not "housing is not no"), in every method's list."""

    def __init__(self, table: tables.Table, form: str = "one-hot") -> None:
        X = table.given().train["one-hot"]
        #: Every row, in the form of the columns the lists were made on: a bound gets the digits these need.
        self.rows = pd.concat([table.given().train[form], table.test[form]], ignore_index=True)
        self.whole = {c for c in X.columns if np.allclose(X[c], X[c].round())}
        self.category: dict[str, tuple[str, str]] = {}
        parts = [part for part in (table.train, table.choose, table.test) if len(part["columns"])]
        #: The two values of a column that has two and is never missing: such a column is written by the value it has.
        self.two = {c: two for c in table.categorical
                    if (two := two_values(pd.concat([part["columns"][c].astype(object) for part in parts])))}
        self.two |= {c: two for c in X.columns
                     if c not in table.categorical and c in table.train["columns"].columns
                     and (two := two_values(pd.concat([part["columns"][c] for part in parts])))}
        columns = table.train["columns"]
        for c in table.categorical:
            for value in columns[c].cat.categories:
                name = tables._names([f"{c}_{value}"])[0]
                if name in X.columns:
                    self.category[name] = (c, str(value))

    def bound(self, column: str, op: str, value: float) -> tuple[str, bool]:
        """A bound as text and whether the value itself is inside it, as parleml-mli reads its own: in a column of whole
        numbers "> 53.5" is "> 53", and a bound next to zero (LightGBM writes 1e-35) is zero."""
        if op != "==" and 0 < abs(value) < 1e-30:
            return "0", (op in ("<", "<=")) == (value > 0)
        if op != "==" and column in self.whole and value != np.floor(value):
            return number(np.floor(value)), op in ("<", "<=")
        return self.digits(column, op, value), op in (">=", "<=")

    def digits(self, column: str, op: str, value: float) -> str:
        """The shortest text of a bound, of four digits or more, that puts every row on the side the exact one does."""
        if op in COMPARES and column in self.rows:
            rows = self.rows[column].to_numpy(float)
            for digits in range(4, 17):
                text = number(value, digits)
                if np.array_equal(COMPARES[op](rows, float(text)), COMPARES[op](rows, value)):
                    return text
            return number(value, 17)
        return number(value)

    def condition(self, bounds: Sequence[Any]) -> str:
        column = bounds[0][0]
        if bounds[0][1] in ("in", "not in"):
            two = self.two.get(column, ())
            left = [v for v in two if all((str(v) in map(str, b[2])) == (b[1] == "in") for b in bounds)]
            if len(left) == 1:
                return f"{column} is {left[0]}"
            return " and ".join(self.among(*bound[:3]) for bound in bounds)
        if column in self.category:
            of, value = self.category[column]
            yes = bounds[0][1] in (">", ">=") or (bounds[0][1] == "==" and bounds[0][2] == 1)
            if not yes and of in self.two:
                return f"{of} is {next(str(v) for v in self.two[of] if str(v) != value)}"
            return f"{of} is {'' if yes else 'not '}{value}"
        if column in self.two:
            left = [v for v in self.two[column] if all(COMPARES[b[1]](v, b[2]) for b in bounds)]
            if len(left) == 1:
                return f"{column} = {self.bound(column, '==', left[0])[0]}"
        written = {op[0]: self.bound(c, op, value) for c, op, value, *_ in bounds}
        if "=" in written:
            return f"{column} = {written['='][0]}"
        low, high = written.get(">"), written.get("<")
        if low and high:
            if low == high and low[1]:
                return f"{column} = {low[0]}"
            return f"{low[0]} {'<=' if low[1] else '<'} {column} {'<=' if high[1] else '<'} {high[0]}"
        return f"{column} {'>=' if low[1] else '>'} {low[0]}" if low else \
            f"{column} {'<=' if high[1] else '<'} {high[0]}" if high else column

    @staticmethod
    def among(column: str, op: str, values: Sequence[Any]) -> str:
        """A set of categories: one value as "is", more as "in", the first ones and how many more there are."""
        named, missing = [str(value) for value in values if value is not None], None in values
        if not named:
            return f"{column} is {'' if op == 'in' else 'not '}missing"
        if len(named) == 1:
            text = f"{column} is {'' if op == 'in' else 'not '}{named[0]}"
        else:
            more = len(named) - SHOWN_VALUES
            listed = ", ".join(named) if more <= 1 else f"{', '.join(named[:SHOWN_VALUES])} and {more} more"
            text = f"{column} {op} {{{listed}}}"
        return f"{text}{(' or missing' if op == 'in' else ' and not missing') if missing else ''}"

    def rule(self, when: Sequence[Any]) -> str:
        return " and ".join(self.condition(condition) for condition in reading.merged(when))


def as_data(listed: dict[str, Any], wording: Wording, X: pd.DataFrame, y: np.ndarray, words: tuple[str, str],
            m: dict[str, float], said: Sequence[str]) -> dict[str, Any]:
    """The list as plain data: its first rules as text with the test rows each decides and the verdict on it, and its
    measures."""
    place, n, rules = reading.deciding(listed, X), len(listed["rules"]), []
    for i in [*range(min(n, SHOWN_RULES)), n]:
        rows = place == i
        if i == n and not rows.any() and listed["method"] in (side.TREE, side.PICTURE):
            continue
        says = listed["rules"][i]["then"] if i < n else listed["otherwise"]
        rules.append({"if": wording.rule(listed["rules"][i]["when"]) if i < n else None,
                      "then": words[0] if says else words[1], "rows": int(rows.sum()),
                      "of_class": round(float(np.mean(y[rows] == 1)), 4) if rows.any() else None,
                      **({"verdict": said[i]} if i < n else {})})
    return {"method": listed["method"], "outcome": "ok", "rules": rules, "more": max(n - SHOWN_RULES, 0),
            **({"sql": listed["sql"]} if "sql" in listed else {}),
            "measures": {k: round(float(v), 5) for k, v in m.items()
                         if v == v and not k.startswith(("rows_", "removable_threshold", "removable_half"))}}


def costs(listed: dict[str, Any], X: pd.DataFrame, model: np.ndarray) -> dict[str, Any]:
    """What the pieces of a list are worth: its agreement with the decisions ``model`` on the rows ``X``, the same
    without each rule and without each condition, and how many conditions can go at once, for less than one point of
    agreement (``at_one_point``) and without any loss (``at_zero``)."""
    whole = reading.agreement(reading.decide(listed, X), model)
    out: dict[str, Any] = {"agreement": round(whole, 5)}
    if len(listed["rules"]) <= SHOWN_RULES:
        lost = iter(reading.losses(listed, X, model))
        out["without_condition"] = [[round(whole - float(next(lost)), 5) for _ in reading.merged(rule["when"])]
                                    for rule in listed["rules"]]
        out["without_rule"] = [round(reading.agreement(reading.decide(
            {**listed, "rules": [*listed["rules"][:i], *listed["rules"][i + 1:]]}, X), model), 5)
            for i in range(len(listed["rules"]))]
    for name, tolerance in (("at_one_point", side.TOGETHER), ("at_zero", 1e-9)):
        gone, left = reading.dropped_together(listed, X, model, tolerance)
        out[name] = {"conditions": reading.conditions(listed), "can_go": gone, "agreement": round(left, 5)}
    return out


def ideas(listed: dict[str, Any], wording: Wording, X: pd.DataFrame, y: np.ndarray, words: tuple[str, str],
          m: dict[str, float], said: Sequence[str], shown: int = 5) -> tuple[str, dict[str, Any]]:
    """The independent list as it is read: the first rule of each of its first ideas, each rule with all the rows it
    matches, how many times as frequent the class is there as in all rows (its lift), and the verdict on it, tested
    with all the others (``rule_reading.verdicts``). As Markdown and as data."""
    first = {rule.get("idea", i): rule for i, rule in reversed(list(enumerate(listed["rules"])))}
    verdict = {rule.get("idea", i): said[i] for i, rule in reversed(list(enumerate(listed["rules"])))}
    order = list(dict.fromkeys(rule.get("idea", i) for i, rule in enumerate(listed["rules"])))
    rules, lines = [], [f"| idea | if | then | test rows | {words[0]} | lift | |", "|---|---|---|---|---|---|---|"]
    for number, idea in enumerate(order[:shown], 1):
        rows = reading.decide({"rules": [{**first[idea], "then": 1}], "otherwise": 0}, X)
        share = round(float(np.mean(y[rows] == 1)), 4) if rows.any() else None
        lift = None if share is None else round(share / float(np.mean(y == 1)), 3)
        rules.append({"if": wording.rule(first[idea]["when"]), "then": words[0], "rows": int(rows.sum()),
                      "of_class": share, "lift": lift, "verdict": verdict[idea]})
        lines.append(f"| {number} | {rules[-1]['if']} | {words[0]} | {rows.sum():,} | "
                     f"{'–' if share is None else f'{100 * share:.0f}%'} | {'–' if lift is None else f'{lift:.1f}'} | "
                     f"{verdict[idea].replace('_', ' ')} |")
    size = (f"{counted(len(listed['rules']), 'rule')} on {counted(len(order), 'idea')}; the best rule of the first "
            f"{len(rules)} is shown.")
    return "\n".join([*lines, "", size]), {
        "method": listed["method"], "outcome": "ok", "rules": rules, "ideas": len(order),
        "measures": {k: round(float(v), 5) for k, v in m.items() if not k.startswith("rows_")}}


def counted(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def printed(listed: dict[str, Any], wording: Wording, X: pd.DataFrame, y: np.ndarray, words: tuple[str, str]) -> str:
    """The list as a table, its first :data:`SHOWN_RULES` rules when it is long."""
    place, n = reading.deciding(listed, X), len(listed["rules"])
    lines = [f"| # | if | then | test rows | {words[0]} |", "|---|---|---|---|---|"]
    for i in range(n + 1):
        if SHOWN_RULES <= i < n:
            if i == SHOWN_RULES:
                lines.append(f"| … | *{n - i} more rules* | | | |")
            continue
        rows = place == i
        if i == n and not rows.any() and listed["method"] in (side.TREE, side.PICTURE):
            continue                                                  # every row is in a leaf
        says = listed["rules"][i]["then"] if i < n else listed["otherwise"]
        text = wording.rule(listed["rules"][i]["when"]) if i < n else "**otherwise**"
        rows, share = rows.sum(), f"{100 * np.mean(y[rows] == 1):.0f}%" if rows.any() else "–"
        lines.append(f"| {i + 1 if i < n else ''} | {text} | {words[0] if says else words[1]} "
                     f"| {rows:,} | {share} |")
    return "\n".join(lines)


def under(listed: dict[str, Any], m: dict[str, float]) -> str:
    """The line under a list."""
    size = f"{counted(int(m['rules']), 'rule')}, {counted(int(m['conditions']), 'condition')}"
    if listed["method"] in (side.TREE, side.PICTURE):
        size += f" ({counted(listed['splits'], 'split')} when drawn as a tree)"
    if listed["method"] in side.ONE_CLASS:
        return (f"{size}. Gives the model's own decision on {100 * m['agreement_half']:.1f}% of rows. "
                f"Finds {100 * m['found']:.0f} of 100 cases, right on {100 * m['precision']:.0f} of 100 "
                f"rows it flags, F1 {m['f1']:.3f}.")
    threshold, half = m["agreement_threshold"], m["agreement_half"]
    return (f"{size}. {100 * m['removable_score_kept']:.0f}% of the conditions can each go without changing the "
            f"decisions or blurring the model's score, {100 * m['removable']:.0f}% without changing the decisions. "
            f"It gives the model's "
            f"answer on {100 * threshold:.1f}% of rows at the naming threshold (kappa {m['kappa_threshold']:.2f}) "
            f"and on {100 * half:.1f}% at one half (kappa {m['kappa_half']:.2f}).")


def example(results: side.Results, entry: dict[str, Any], family: str, cache: Path, words: tuple[str, str],
            form: str = "one-hot", shape: str = "default") -> tuple[str, dict[str, Any]]:
    """One model's lists, on the first split, as Markdown and as data."""
    unit, table = side.Unit(entry["name"], 0, family, form, shape), tables.load(entry, 0, cache)
    X_given, X, y = table.given().train[form], table.test[form], table.y_test
    scores, wording, lists = np.load(results.scores(unit)), Wording(table, form), []
    # The naming threshold follows the class share alone, so any booster's all-class list of the table has it.
    ours = next((found for shape_ in (shape, "default") for family_ in (family, *side.BOOSTERS)
                 if (found := results.read(replace(unit, family=family_, shape=shape_), side.OURS))
                 and "threshold" in found), {})
    out = [f"## {entry['name']}, {side.family_label(family)}", "",
           f"{100 * y.mean():.1f}% of the {len(y):,} test rows are \"{words[0]}\". A list names \"{words[0]}\" from a "
           f"model score of {ours.get('threshold', 0.5):.2f}.", ""]
    for method in SHOWN_LISTS[family in side.BOOSTERS]:
        listed = results.read(unit, method)
        if method == side.INDEPENDENT and (listed is None or not listed.get("rules")):
            continue                                                  # made by rules_spectrum.py, on some tables
        out += [f"**{method}**", ""]
        if listed is None or "rules" not in listed:
            out += [listed["outcome"] if listed else "not run", ""]
            lists.append({"method": method, "outcome": listed["outcome"] if listed else "not run"})
            continue
        said = side.verdicts(listed, table)
        m = side.measure(listed, X_given, X, y, scores, ours["threshold"], said)
        if method == side.INDEPENDENT:
            text, as_ideas = ideas(listed, wording, X, y, words, m, said)
            out += [text, ""]
            lists.append(as_ideas)
            continue
        out += [printed(listed, wording, X, y, words), "", under(listed, m), ""]
        lists.append(as_data(listed, wording, X, y, words, m, said))
        if method not in side.ONE_CLASS:
            cut = ours["threshold"]
            as_read = reading.named_at(listed, cut, X_given, scores["given"]) if method == "RuleCOSI+" else listed
            lists[-1]["costs"] = costs(as_read, X, scores["test"] >= cut)
            if method in (side.OURS, "RuleCOSI+"):                     # and at the cut of the model's own predict,
                at_half = listed if method == "RuleCOSI+" else reading.named_at(listed, 0.5, X_given, scores["given"])
                lists[-1]["costs_half"] = costs(at_half, X, scores["test_decides"])    # which RuleCOSI+ is made for
    return "\n".join(out), {"table": entry["name"], "model": side.family_label(family),
                            **({} if (form, shape) == ("one-hot", "default") else {"form": form, "shape": shape}),
                            "words": list(words),
                            "test_rows": len(y), "class_share": round(float(y.mean()), 4),
                            "named_from": round(float(ours.get("threshold", 0.5)), 4), "lists": lists}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--only", default=None, help="models to print, as table:family, comma-separated")
    parser.add_argument("--out", default=str(side.HERE / "results" / "rules_side_by_side"))
    parser.add_argument("--cache", default=str(tabarena.DEFAULT_CACHE))
    args = parser.parse_args(argv)
    suite = json.loads((side.HERE / "suites" / "rules16.json").read_text(encoding="utf-8"))
    entries, results = {entry["name"]: entry for entry in suite["datasets"]}, side.Results(Path(args.out))
    texts, data = [], []
    for name in args.only.split(",") if args.only else EXAMPLES:
        table, family = name.split(":")
        one, as_json = example(results, entries[table], family, Path(args.cache),
                               EXAMPLES.get(name, ("of the class", "not")))
        texts.append(one)
        data.append(as_json)
    text = "\n".join(texts)
    (results.out / "examples.md").write_text(text, encoding="utf-8")
    (results.out / "examples.json").write_text(json.dumps(data, indent=1, allow_nan=False), encoding="utf-8")
    if not args.only:
        more = [example(results, entries[table], family, Path(args.cache), (yes, no), form, shape)[1]
                for table, (yes, no, models) in MORE.items() for family, form, shape in models]
        (results.out / "examples-more.json").write_text(json.dumps(more, indent=1, allow_nan=False), encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
