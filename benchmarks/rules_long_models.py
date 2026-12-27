# SPDX-License-Identifier: MIT
"""The rules of a long model: does parleml-mli's list stay short and close to the model when a booster has many rounds?

    pip install -r requirements-mli.txt
    python rules_long_models.py                   # the models, their first 100 rounds, and parleml-mli's lists
    python rules_long_models.py --shapes rate-0.01    # one kind of model alone: the slowest, which parleml.com quotes
    python rules_long_models.py --peers           # RuleCOSI+ on CatBoost's 1,000 rounds (requirements-rules.txt)
    python rules_long_models.py --report          # the tables, from either environment

Every model of ``rules_side_by_side.py`` has 100 trees. Of a longer booster parleml-mli reads the first 100 rounds
(``RulesConfig.max_trees``): the whole model scores the rows, and the conditions a list may use come from the trees of
those rounds. After ``t`` rounds at the learning rate ``r`` at most ``1 - (1 - r) ** t`` of an effect has been fitted:
for 100 rounds all of it at 0.1, 95% at 0.03 and 63% at 0.01. A slow model of many rounds is therefore where reading
the first 100 could lose something, and this run looks there.

**The models** are LightGBM, XGBoost and CatBoost as ``rules_tables.py`` builds them, on the first split of four of its
tables (:data:`TABLES`), one column per category value, with these settings changed and no other:

* ``default``: none. These are the models of ``rules_side_by_side.py``, 100 rounds each;
* ``rate-0.1``, ``rate-0.03``, ``rate-0.01`` (``--rates``): that learning rate and at most 5,000 rounds. A fifth of the
  training rows, drawn by class, is kept out of the fit. Training ends when their log loss has not improved for 200
  rounds, and the model predicts with the rounds up to its best one;
* ``rounds-1000``, CatBoost alone: its own default, 1,000 rounds on all the training rows at the learning rate it sets
  itself, and nothing ends them early.

``--shapes`` runs the kinds it names and no other.

**The first 100 rounds beside the whole model**, on the test rows: the AUC of each, the share of rows on which the two
decide alike (*agreement*) and the same beyond chance (*kappa*). They are read at the two cuts of
``rules_side_by_side.py``: the naming threshold and one half. After a few small steps every score is still close to the
class share, so at a fixed cut the first rounds of a slow model find hardly a row of the class, even where they put the
rows in the right order. *Equal number* takes that out: the cut of the first rounds is moved until they name as many
rows as the whole model does.

**The lists**: parleml-mli's all-class list as it comes. Where the first 100 rounds decide differently from the whole
model on more than 3 test rows in 100, at either cut, or where that list did not finish, the same list is made with
every round read too (``max_trees=None``); ``--every-round`` makes it for every model of more than 100 rounds. Rules,
conditions, agreement, kappa and the seconds are those of ``rules_side_by_side.py``, and so is the limit: ten minutes of
processor time for a list, in a process of its own.

Every model is one line of ``rules_long_models.jsonl``, with every number of the report, the versions that made it and,
for each list, whether it finished or what stopped it. A relaunch goes on where the last run stopped.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import rule_reading as reading
import rules_side_by_side as side
import rules_tables as tables
import tabarena
from recording import require_release

HERE = Path(__file__).resolve().parent
#: Four tables of ``rules16.json``, fixed before the run: the class is 3%, 15%, 22% and 40% of their rows.
TABLES = ("taiwanese_bankruptcy_prediction", "online_shoppers_intention", "credit_card_clients_default",
          "E-CommereShippingData")
RATES = (0.1, 0.03, 0.01)
#: The rounds parleml-mli reads of a longer model at its defaults.
FIRST = 100
#: A model stopped early: its most rounds, the rounds without improvement that end it, and the training rows that judge.
ROUNDS, PATIENCE, STOPPING_SHARE = 5_000, 200, 0.2
#: The rounds of CatBoost's own default.
LONG = 1_000
#: The share of test rows on which the first rounds may differ from the whole model before every round is read too.
FEW = 0.03
#: The all-class list of every round. The process that makes a list imports this script too and so knows it by its name.
EVERY = f"{side.OURS}, every round"
side.METHODS[EVERY] = {"method": "all_class", "max_trees": None}
#: The lists of a line: the name of each there and the method that gives it.
LISTS = {"default": side.OURS, "every_round": EVERY, "rulecosi": "RuleCOSI+"}
MEASURES = ("rules", "conditions", "agreement_threshold", "kappa_threshold", "agreement_half", "kappa_half")


class Results(side.Results):
    """The folder of a run, with a file beside each model that holds what its line says of the model itself."""

    def about(self, unit: side.Unit) -> Path:
        return self.model(unit).with_suffix(".json")


def units(names: Sequence[str], families: Sequence[str], rates: Sequence[float],
          only: Sequence[str] | None = None) -> list[side.Unit]:
    """The models of a run, a table after the other; ``only`` keeps the kinds it names."""
    shapes = ("default", *(f"rate-{rate:g}" for rate in rates), f"rounds-{LONG}")
    return [side.Unit(name, 0, family, shape=shape) for name in names for family in families for shape in shapes
            if (family == "catboost" or shape != f"rounds-{LONG}") and (only is None or shape in only)]


# ---- the models --------------------------------------------------------------------------------------------------

def stops_early(shape: str) -> bool:
    return shape.startswith("rate-")


def rate_asked(shape: str) -> float | None:
    return float(shape.removeprefix("rate-")) if stops_early(shape) else None


def rounds_asked(shape: str) -> int:
    return ROUNDS if stops_early(shape) else FIRST if shape == "default" else LONG


def changed(unit: side.Unit) -> dict[str, Any]:
    """The settings of the unit's model that ``rules_tables.py`` does not give it, by their name in its library."""
    if unit.shape == "default":
        return {}
    rounds, rate = "iterations" if unit.family == "catboost" else "n_estimators", rate_asked(unit.shape)
    return {rounds: rounds_asked(unit.shape), **({"learning_rate": rate} if rate else {})}


def trained(unit: side.Unit, X: pd.DataFrame, y: np.ndarray, threads: int) -> tuple[Any, int]:
    """The unit's model, and how many of the training rows were kept out of its fit to end it."""
    from sklearn.model_selection import train_test_split

    model = tables.FAMILIES[unit.family].build([], threads, tables.SEED, False)
    model.set_params(**changed(unit))
    if not stops_early(unit.shape):
        return model.fit(X, y), 0
    fit_on, judge = train_test_split(np.arange(len(y)), test_size=STOPPING_SHARE, stratify=y, random_state=tables.SEED)
    how: dict[str, Any] = {"eval_set": [(X.iloc[judge], y[judge])]}
    if unit.family == "lightgbm":
        import lightgbm

        how["callbacks"] = [lightgbm.early_stopping(PATIENCE, verbose=False)]
    elif unit.family == "xgboost":
        model.set_params(early_stopping_rounds=PATIENCE)
        how["verbose"] = False
    else:
        how["early_stopping_rounds"] = PATIENCE
    return model.fit(X.iloc[fit_on], y[fit_on], **how), len(judge)


def rounds_kept(model: Any, family: str) -> int:
    """The rounds the model predicts with: all of them, or those up to the best one when it was stopped early."""
    if family == "catboost":                          # it drops the rounds after its best one
        return int(model.tree_count_)
    if family == "xgboost":
        best = getattr(model, "best_iteration", None)
        return int(model.get_booster().num_boosted_rounds() if best is None else best + 1)
    return int(model.best_iteration_ if model.best_iteration_ > 0 else model.booster_.current_iteration())


def learning_rate(model: Any, family: str) -> float:
    """The learning rate the model was trained at, as its library tells it."""
    if family == "catboost":
        return float(model.learning_rate_)
    if family == "xgboost":
        said = json.loads(model.get_booster().save_config())["learner"]["gradient_booster"]["tree_train_param"]
        return round(float(said["learning_rate"]), 6)
    return float(model.get_params()["learning_rate"])


def scores_after(model: Any, family: str, X: pd.DataFrame, rounds: int) -> np.ndarray:
    """The model's score of the class with its first ``rounds`` rounds alone."""
    how: dict[str, Any] = {"lightgbm": {"num_iteration": rounds}, "xgboost": {"iteration_range": (0, rounds)},
                           "catboost": {"ntree_end": rounds}}[family]
    return np.asarray(model.predict_proba(X, **how))[:, 1]


def fit(results: Results, unit: side.Unit, table: tables.Table, threads: int) -> None:
    """The unit's model, trained on the training rows alone, its scores, and those of the test rows after its first
    rounds. What its line says of it is written last: where that file is, the model is there."""
    import joblib

    if results.about(unit).exists():
        return
    X, X_given, X_test = table.train[unit.form], table.given().train[unit.form], table.test[unit.form]
    started = time.perf_counter()
    model, held = trained(unit, X, table.y_train, threads)
    seconds, kept = round(time.perf_counter() - started, 1), rounds_kept(model, unit.family)
    joblib.dump(model, results.model(unit))
    np.savez_compressed(results.scores(unit), given=model.predict_proba(X_given)[:, 1],
                        test=model.predict_proba(X_test)[:, 1],
                        test_decides=np.ravel(model.predict(X_test)).astype(int) == 1,
                        first=scores_after(model, unit.family, X_test, min(FIRST, kept)))
    run = json.loads((results.out / "run.ours.json").read_text(encoding="utf-8"))
    results.about(unit).write_text(json.dumps({
        "table": unit.table, "split": unit.split, "class_share": float(np.mean(table.y_test)),
        "rows_train": len(table.y_train), "rows_kept_out": held, "rows_test": len(table.y_test),
        "family": unit.family, "shape": unit.shape, "learning_rate": learning_rate(model, unit.family),
        "rounds_asked": rounds_asked(unit.shape), "rounds_kept": kept, "fit_seconds": seconds,
        **{key: run[key] for key in ("threads", "build", "python", "machine", "versions") if key in run}}),
        encoding="utf-8")


def run_ours(results: Results, unit: side.Unit, table: tables.Table, minutes: float, threads: int,
             every_round: bool = False) -> None:
    """The unit's model, parleml-mli's list as it comes and, of a model whose first rounds do not speak for it, that of
    every round; ``every_round`` asks for that one of any model longer than the first rounds."""
    fit(results, unit, table, threads)
    if results.read(unit, side.OURS) is None:
        results.write(unit, side.OURS, side.within(minutes, side.OURS, results.model(unit), table, unit.form))
    longer = json.loads(results.about(unit).read_text(encoding="utf-8"))["rounds_kept"] > FIRST
    if longer and results.read(unit, EVERY) is None and (every_round or falls_short(results, unit)):
        results.write(unit, EVERY, side.within(minutes, EVERY, results.model(unit), table, unit.form))


def falls_short(results: Results, unit: side.Unit) -> bool:
    """Whether the first rounds differ from the whole model on more than a few rows, or gave no list."""
    listed = results.read(unit, side.OURS)
    if listed is None or listed["outcome"] != "ok" or "threshold" not in listed:
        return True
    said = at_both_cuts(np.load(results.scores(unit)), listed["threshold"])
    return any(one["agreement"] < 1 - FEW for one in said.values())


# ---- a line per model --------------------------------------------------------------------------------------------

def beside(first: np.ndarray, model: np.ndarray, cut: float) -> dict[str, float]:
    """What the scores ``first`` decide at ``cut`` beside the decisions of the whole ``model``: the agreement, the same
    beyond chance, and the agreement when they name as many rows as it does, the highest scores first."""
    as_many = np.zeros(len(first), dtype=bool)
    as_many[np.argsort(-first, kind="stable")[:int(model.sum())]] = True
    return {"agreement": reading.agreement(first >= cut, model), "kappa": float(reading.kappa(first >= cut, model)),
            "agreement_equal_number": reading.agreement(as_many, model), "named": float((first >= cut).mean()),
            "named_by_model": float(model.mean())}


def at_both_cuts(scores: Any, threshold: float) -> dict[str, dict[str, float]]:
    """The first rounds beside the whole model at the naming threshold and at one half."""
    return {"threshold": beside(scores["first"], scores["test"] >= threshold, threshold),
            "half": beside(scores["first"], scores["test_decides"], 0.5)}


def read_list(listed: dict[str, Any], table: tables.Table, scores: Any, threshold: float, read: int) -> dict[str, Any]:
    """A list as a line holds it: whether it finished or what stopped it, its measures, its time, and the rounds its
    method ``read`` of the model."""
    out = {"outcome": listed["outcome"], "rounds_read": read, **side.took(listed)}
    if listed["outcome"] == "ok":
        given = side.measure(listed, side.made_from(listed, table)[0], table.test[listed["form"]], table.y_test, scores,
                             threshold, side.verdicts(listed, table))
        # The library ends a search by itself after ten minutes on the clock, and says so here.
        out |= {**{key: given[key] for key in MEASURES}, "search_ended_early": listed.get("stopped")}
    return {key: None if isinstance(value, float) and np.isnan(value) else value for key, value in out.items()}


def lines(results: Results, entries: dict[str, Any], cache: Path) -> list[dict[str, Any]]:
    """Every model of the folder as one record of plain numbers; written to ``rules_long_models.jsonl``."""
    from sklearn.metrics import roc_auc_score

    models = [json.loads(path.read_text(encoding="utf-8")) for path in (results.out / "models").glob("*.json")]
    # A model may be older than its lists: what made the lists is what the last run says.
    path = results.out / "run.ours.json"
    run = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    made = {key: run[key] for key in ("build", "python", "machine", "versions") if key in run}
    out = []
    for name in sorted({model["table"] for model in models}, key=lambda n: TABLES.index(n) if n in TABLES else 99):
        table, here = tables.load(entries[name], 0, cache), [model for model in models if model["table"] == name]
        found = {side.Unit(name, 0, m["family"], shape=m["shape"]): m for m in here}
        lists = {unit: {key: results.read(unit, method) for key, method in LISTS.items()} for unit in found}
        # The naming threshold follows the class share of the rows alone, so it is one number per table.
        threshold = next((one["threshold"] for of in lists.values() for one in of.values()
                          if one and one.get("threshold")), None)
        if threshold is None:
            continue
        for unit in sorted(found, key=lambda u: (tables.FIRST.index(u.family), u.shape != "default",
                                                 not stops_early(u.shape), -(rate_asked(u.shape) or 0))):
            scores, kept = np.load(results.scores(unit)), found[unit]["rounds_kept"]
            first, whole = scores["first"], scores["test"]
            reads = {"default": min(kept, FIRST)}
            out.append({
                **found[unit], **made, "naming_threshold": threshold, "auc": float(roc_auc_score(table.y_test, whole)),
                "first_rounds": {"rounds": min(kept, FIRST), "auc": float(roc_auc_score(table.y_test, first)),
                                 **at_both_cuts(scores, threshold)},
                "lists": {key: read_list(one, table, scores, threshold, reads.get(key, kept))
                          for key, one in lists[unit].items() if one}})
    (results.out / "rules_long_models.jsonl").write_text(
        "".join(json.dumps(one) + "\n" for one in out), encoding="utf-8")
    return out


# ---- the report --------------------------------------------------------------------------------------------------

def _shares(*values: float | None) -> str:
    return " / ".join("–" if value is None else f"{100 * value:.1f}%" for value in values)


def _cells(one: dict[str, Any] | None) -> list[str]:
    """A list in the table: its rules and conditions, agreement and kappa at the two cuts, and its seconds."""
    if one is None:
        return ["–"] * 4
    seconds = f"{one['seconds'] or 0:.0f} ({one['processor_seconds'] or 0:.0f})"
    if one["outcome"] != "ok":
        return [one["outcome"].replace("|", "/"), "–", "–", seconds]
    return [f"{one['rules']}, {one['conditions']}", _shares(one["agreement_threshold"], one["agreement_half"]),
            f"{one['kappa_threshold']:.2f} / {one['kappa_half']:.2f}", seconds]


def _table(head: Sequence[str], body: Sequence[Sequence[str]]) -> str:
    return "\n".join(["| " + " | ".join(row) + " |" for row in (head, ["---"] * len(head), *body)])


def by_model(records: Sequence[dict[str, Any]]) -> str:
    """A row per model. Two numbers in a cell are the two cuts, the naming threshold and one half; seconds are on the
    clock, with those of the processor in brackets."""
    head = ["table", "model", "learning rate", "rounds kept", "first 100 rounds: agreement", "equal number",
            "AUC, first 100 / whole", "list: rules, conditions", "agreement", "kappa", "seconds",
            "every round read: rules, conditions", "agreement ", "kappa ", "seconds "]
    body = []
    for one in records:
        first, whole = one["first_rounds"], one["rounds_kept"] <= FIRST
        ended = {"default": "", f"rounds-{LONG}": ", not stopped early"}.get(one["shape"], ", stopped early")
        body.append([one["table"], tables.FAMILIES[one["family"]].label, f"{one['learning_rate']:.3g}",
                     f"{one['rounds_kept']:,}{ended}",
                     *(["the whole model"] * 2 if whole else [
                         _shares(first["threshold"][key], first["half"][key])
                         for key in ("agreement", "agreement_equal_number")]),
                     f"{first['auc']:.3f} / {one['auc']:.3f}", *_cells(one["lists"].get("default")),
                     *_cells(one["lists"].get("every_round"))])
    return _table(head, body)


def means(records: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Per kind of model, one row for each list: the means over its models. ``every_round`` has the models whose
    list was made from every round too, so ``default, the same models`` gives the default list's means over those."""
    rows = []
    for one in records:
        kind = one["shape"] if one["shape"] == "default" or stops_early(one["shape"]) else \
            f"{one['shape']}, {tables.FAMILIES[one['family']].label}"
        first = one["first_rounds"]
        shared = {"kind": kind, "rounds_kept": one["rounds_kept"], "auc": one["auc"], "auc_first": first["auc"],
                  **{f"first_{key}_{cut}": first[cut][key] for cut in ("threshold", "half")
                     for key in ("agreement", "agreement_equal_number")}}
        lists = {key: one["lists"].get(key) for key in ("default", "every_round")}
        for key, listed in lists.items():
            if listed and listed["outcome"] == "ok":
                measured = {**shared, **{m: listed[m] for m in (*MEASURES, "processor_seconds")}}
                rows.append({"list": key, **measured})
                if key == "default" and lists["every_round"] and lists["every_round"]["outcome"] == "ok":
                    rows.append({"list": "default, the same models", **measured})
    frame = pd.DataFrame(rows)
    order = {kind: place for place, kind in enumerate(dict.fromkeys(frame["kind"]))}
    out = frame.groupby(["kind", "list"]).agg(models=("rules", "size"), **{
        c: (c, "mean") for c in frame.columns if c not in ("kind", "list")})
    return out.reset_index().sort_values(["kind", "list"], key=lambda s: s.map(order) if s.name == "kind" else s,
                                         ignore_index=True)


def report(results: Results, records: Sequence[dict[str, Any]]) -> str:
    """The tables, as Markdown; written to ``report.md``."""
    if not records:
        return "Nothing is there yet."
    mean = means(records)
    head = ["models", "list", "how many", "rounds kept", "first 100 rounds: agreement", "equal number", "rules",
            "conditions", "agreement", "kappa", "processor seconds"]
    body = [[r["kind"], r["list"].replace("_", " "), str(r["models"]), f"{r['rounds_kept']:,.0f}",
             _shares(r["first_agreement_threshold"], r["first_agreement_half"]),
             _shares(r["first_agreement_equal_number_threshold"], r["first_agreement_equal_number_half"]),
             f"{r['rules']:.1f}", f"{r['conditions']:.1f}", _shares(r["agreement_threshold"], r["agreement_half"]),
             f"{r['kappa_threshold']:.2f} / {r['kappa_half']:.2f}", f"{r['processor_seconds']:.0f}"]
            for _, r in mean.iterrows()]
    peers = [f"- {one['table']}, {tables.FAMILIES[one['family']].label}, {one['rounds_kept']:,} rounds: "
             f"{one['lists']['rulecosi']['outcome']}" for one in records if "rulecosi" in one["lists"]]
    text = "\n".join([
        "# The rules of a long model", "",
        "Every number is defined in `rules_long_models.py`. Two numbers in a cell are the two cuts of the model's "
        "score: the naming threshold and one half. Seconds are on the clock, those of the processor in brackets.", "",
        "## Means over the models", "",
        _table(head, body), "", "## Every model", "", by_model(records), "", "## RuleCOSI+", "",
        *(peers or ["Not run."]), ""])
    (results.out / "report.md").write_text(text, encoding="utf-8")
    return text


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    step = parser.add_mutually_exclusive_group()
    step.add_argument("--peers", action="store_true", help="RuleCOSI+ on CatBoost's saved models of 1,000 rounds")
    step.add_argument("--report", action="store_true", help="measure every list of the folder and print the tables")
    parser.add_argument("--tables", default=None, help="the tables of rules16.json to run, comma-separated (default: "
                                                       f"{', '.join(TABLES)})")
    parser.add_argument("--families", default=None,
                        help=f"the models to run, of {', '.join(side.BOOSTERS)} (default: all)")
    parser.add_argument("--rates", default=None, help="the learning rates of the models stopped early, comma-separated "
                                                      f"(default: {','.join(f'{rate:g}' for rate in RATES)})")
    parser.add_argument("--shapes", default=None, help="the kinds of model to run, comma-separated, of default, "
                                                       f"rate-<a rate asked for> and rounds-{LONG} (default: all)")
    parser.add_argument("--every-round", action="store_true",
                        help="the list of every round for all the models of more than 100 rounds")
    parser.add_argument("--minutes", type=float, default=10.0, help="the processor minutes a list gets on one model")
    parser.add_argument("--threads", type=int, default=4, help="the threads each model trains with")
    parser.add_argument("--build", default="", help="a name for the build of parleml-mli, kept with the numbers")
    parser.add_argument("--out", default=str(HERE / "results" / "rules_long_models"))
    parser.add_argument("--cache", default=str(tabarena.DEFAULT_CACHE), help="where the tables are downloaded")
    args = parser.parse_args(argv)
    suite = json.loads((HERE / "suites" / "rules16.json").read_text(encoding="utf-8"))
    entries = {entry["name"]: entry for entry in suite["datasets"]}
    names = args.tables.split(",") if args.tables else list(TABLES)
    families = args.families.split(",") if args.families else list(side.BOOSTERS)
    rates = [float(rate) for rate in args.rates.split(",")] if args.rates else list(RATES)
    shapes = args.shapes.split(",") if args.shapes else None
    kinds = list(dict.fromkeys(unit.shape for unit in units(["-"], side.BOOSTERS, rates)))
    for asked, known in ((names, entries), (families, side.BOOSTERS), (shapes or [], kinds)):
        if set(asked) - set(known):
            parser.error(f"no {', '.join(sorted(set(asked) - set(known)))}; there are {', '.join(known)}")
    if not all(0 < rate <= 1 for rate in rates):
        parser.error("a learning rate is above 0 and at most 1")
    results, cache = Results(Path(args.out)), Path(args.cache)
    warnings.filterwarnings("ignore")
    if args.report:
        print(report(results, lines(results, entries, cache)))
        return 0
    if not args.peers:
        starts(results, args.minutes, args.threads, args.build)
    for name in names:
        table = tables.load(entries[name], 0, cache)
        for unit in units([name], families, rates, shapes):
            if not args.peers:
                run_ours(results, unit, table, args.minutes, args.threads, args.every_round)
            elif unit.family == "catboost" and unit.shape == f"rounds-{LONG}":
                side.run_peers(results, unit, table, args.minutes, ("RuleCOSI+",))
    lines(results, entries, cache)
    return 0


def starts(results: Results, minutes: float, threads: int, build: str) -> None:
    """Checks that the parleml-mli installed is one this script describes, and records the run's settings and versions
    in ``run.ours.json``, which every line repeats."""
    require_release("parleml-mli", "requirements-mli.txt", "rules_long_models.py")
    from parleml_mli.config import DEFAULT_RULE_MAX_TREES

    if DEFAULT_RULE_MAX_TREES != FIRST:
        raise SystemExit(f"rules_long_models.py describes a parleml-mli that reads the first {FIRST} rounds of a "
                         f"boosted model; this one reads {DEFAULT_RULE_MAX_TREES}")
    side.record_run(results, "ours", minutes, threads)
    if build:
        path = results.out / "run.ours.json"
        path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "build": build}, indent=2),
                        encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
