# SPDX-License-Identifier: MIT
"""The whole evaluation behind the rules page of parleml.com, a command per pass.

    python rules_story.py ours                    # the models, parleml-mli's lists, the trees (requirements-mli.txt)
    python rules_story.py peers                   # RuleCOSI+, TE2Rules, RIPPER on them (requirements-rules.txt)
    python rules_story.py peers --again           # each of their models that did not finish, once more, alone
    python rules_story.py files --site <folder>   # every report, and the files the page is built from

``ours`` runs ``rules_side_by_side.py``, the same with ``--chance``, and ``rules_spectrum.py``; ``peers`` runs the
first and the last with ``--peers``. ``ours`` then runs ``rules_long_models.py --shapes rate-0.01`` in the folder
``long-models`` of the run's: boosters trained at a learning rate of 0.01, which keep more rounds than parleml-mli reads
for the conditions of a list. A pass that is stopped goes on from the list it stopped at. ``ours --fresh`` makes
parleml-mli's lists again on the saved models, for another version of the library; the others' lists stay, since they
depend on the models alone. ``peers --again`` asks a method once more for each model it did not finish, and the second
answer stands; the first is kept in ``lists-first-try``. Run it with nothing else on the machine.

``files`` writes ``report.md``, ``spectrum.md``, ``examples.md`` and ``measures.csv`` into the results folder, and
``mli-rules-story.csv``, ``mli-rules-examples.json`` and ``mli-rules-more.json`` into ``--site``: every number of the
page is a row of the first, every list printed there is in the second, with what each of
its pieces is worth, and the third has the lists of further models of one of the tables. The long models are the
section ``long`` of the first.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

import pandas as pd

import rules_examples
import rules_side_by_side as side
import rules_spectrum as spectrum

KEYS = ["section", "part", "method", "against", "measure", "field", "value"]
MEASURES = ["rules", "conditions", "removable", "removable_score_kept", "removable_together", "agreement_threshold",
            "kappa_threshold", "agreement_half", "kappa_half", "found", "precision", "f1", "f1_model", "holds_up",
            "does_not_hold_up", "too_few_rows", "seconds", "processor_seconds", "ideas", "lift"]
LEVEL = {"agreement_threshold": 0.005, "agreement_half": 0.005, "kappa_threshold": 0.02, "kappa_half": 0.02,
         "f1": 0.01, "precision": 0.01, "found": 0.01}
#: The long models of the page: the kind of ``rules_long_models.py`` trained most slowly, in this folder of the run's.
SLOW, LONG = "rate-0.01", "long-models"
LONG_MEASURES = ("rules", "conditions", "agreement_threshold", "agreement_half", "processor_seconds")


def comparisons(frame: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, tuple[str, ...]]]:
    """The comparisons of ``rules_side_by_side.py``'s report: its rows and the methods, the first against the others."""
    frame = frame[(frame["form"] == "one-hot") & (frame["shape"] == "default") & ~frame["table"].str.contains("@")]
    boosters = frame[frame["family"].isin(side.BOOSTERS)]
    ripper = frame[frame["method"] == "RIPPER"]
    beside = pd.concat([boosters, *(ripper.assign(family=family) for family in side.BOOSTERS)], ignore_index=True)
    read = frame[frame["family"].isin(side.TE2RULES_READS)]
    return {"tree": (boosters, (side.OURS, side.TREE, side.PICTURE)),
            "rulecosi": (boosters, (side.OURS, side.TREE, "RuleCOSI+")),
            "te2rules balance": (read, (side.SEQUENTIAL, "TE2Rules")),
            "te2rules sharpest": (read, (side.SHARPEST, "TE2Rules")),
            "ripper balance": (beside, (side.SEQUENTIAL, "RIPPER")),
            "ripper sharpest": (beside, (side.SHARPEST, "RIPPER"))}


def rows_of(results: side.Results, frame: pd.DataFrame) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    def add(section: str, field: str, value: Any, **about: str) -> None:
        out.append({"section": section, "field": field, "value": value, **about})

    plain = frame[(frame["form"] == "one-hot") & (frame["shape"] == "default") & ~frame["table"].str.contains("@")]
    boosters = plain[plain["family"].isin(side.BOOSTERS)]
    add("run", "tables", plain["table"].nunique())
    add("run", "splits", plain["split"].nunique())
    add("run", "booster_models", boosters.groupby(["table", "split", "family"]).ngroups)
    add("run", "test_rows_least", int(plain["rows_test"].min()))
    add("run", "test_rows_most", int(plain["rows_test"].max()))
    for step in ("ours", "peers"):
        path = results.out / f"run.{step}.json"
        if path.exists():
            run = json.loads(path.read_text(encoding="utf-8"))
            add("run", f"minutes_{step}", run["minutes"])
            if run.get("build"):
                add("run", "build", run["build"], part=step)
            for package, version in run["versions"].items():
                if version:
                    add("run", "version", version, part=step, method=package)
    for part, (rows, methods) in comparisons(frame).items():
        found = side.comparison(rows, methods, MEASURES, LEVEL)
        if found is None:
            continue
        add("compare", "models", found["models"], part=part)
        add("compare", "tables", found["tables"], part=part)
        for method in methods:
            add("compare", "without_a_rule", found["empty"].get(method, 0), part=part, method=method)
            for measure in MEASURES:
                value = found["means"].loc[method, measure]
                if pd.notna(value):
                    add("compare", "mean", round(float(value), 5), part=part, method=method, measure=measure)
        for (table, method), means in side.by_table(side.together(rows, methods), ["agreement_threshold"]).iterrows():
            add("table", "mean", round(float(means["agreement_threshold"]), 5), part=f"{part}: {table}", method=method,
                measure="agreement_threshold")
        for (other, measure), counts in found["counts"].items():
            for field, value in zip(("higher", "level", "lower"), counts, strict=True):
                add("compare", field, value, part=part, method=methods[0], against=other, measure=measure)
    for (form, method, family), said in side.answers(results).items():
        add("gave", "models", sum(said.values()), part=form, method=method, against=family)
        add("gave", "gave", said["ok"], part=form, method=method, against=family)
        for text, n in said.most_common():
            if text != "ok":
                add("gave", "answer", n, part=form, method=method, against=family, measure=text)
    own = boosters[boosters["method"].isin(side.METHODS) & boosters["cuts"].notna()]
    add("cuts", "of_the_model", int(own["cuts_of_model"].sum()))
    add("cuts", "all", int(own["cuts"].sum()))
    shuffled = [json.loads(path.read_text(encoding="utf-8")) for path in (results.out / "lists").glob("*@shuffled__*")]
    for method in side.METHODS:
        here = [len(one["rules"]) for one in shuffled if one["method"] == method and one["outcome"] == "ok"]
        if here:
            add("shuffled", "lists", len(here), method=method)
            add("shuffled", "with_a_rule", sum(n > 0 for n in here), method=method)
    ours = boosters[boosters["method"].isin((side.SEQUENTIAL, side.SHARPEST)) & (boosters["outcome"] == "ok")]
    for method, of in ours.groupby("method"):
        add("sequential", "lists", len(of), method=str(method))
        add("sequential", "without_a_rule", int((of["rules"] == 0).sum()), method=str(method))
        add("sequential", "one_condition", int((of["conditions"] == 1).sum()), method=str(method))
        for table, empty in of[of["rules"] == 0].groupby("table"):
            add("sequential", "without_a_rule_on", len(empty), method=str(method), part=str(table))
    placed = spectrum.placed(frame)
    for (part, cell, method), of in placed.groupby(["part", "cell", "method"], sort=False):
        gave = of[(of["outcome"] == "ok") & (of["rules"] > 0)]
        about = {"part": f"{part}: {cell}", "method": method}
        add("spectrum", "models", len(of), **about)
        add("spectrum", "gave", len(gave), **about)
        for measure in MEASURES:
            if gave[measure].notna().any():
                add("spectrum", "mean", round(float(gave[measure].mean()), 5), measure=measure, **about)
    return out


def long_rows(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rows of the section ``long``, from the lines of ``rules_long_models.jsonl``: the models of the kind
    :data:`SLOW` that kept more rounds than parleml-mli reads. ``first rounds`` is the list as it comes, over all of
    them. ``every round`` is the list of every round, over the models it was made for, and ``first rounds, the same
    models`` is the list as it comes over those."""
    slow = [one for one in records
            if one["shape"] == SLOW and one["rounds_kept"] > one["lists"]["default"]["rounds_read"]]
    if not slow:
        raise SystemExit(f"no model of the kind {SLOW} with more rounds than are read: rules_story.py ours trains them")
    out: list[dict[str, Any]] = []

    def add(field: str, value: Any, **about: str) -> None:
        out.append({"section": "long", "field": field, "value": value, **about})

    def made(one: dict[str, Any], key: str) -> bool:
        return key in one["lists"] and one["lists"][key]["outcome"] == "ok"

    # CatBoost tells its learning rate as a 32-bit number.
    for field, values in (("learning_rate", {round(one["learning_rate"], 6) for one in slow}),
                          ("rounds_read", {one["lists"]["default"]["rounds_read"] for one in slow}),
                          ("build", {one["build"] for one in slow if one.get("build")})):
        if len(values) > 1:
            raise SystemExit(f"the models of the kind {SLOW} differ in their {field}: {sorted(values)}")
        for value in values:
            add(field, value)
    add("tables", len({one["table"] for one in slow}))
    add("rounds_least", min(one["rounds_kept"] for one in slow))
    add("rounds_most", max(one["rounds_kept"] for one in slow))
    both = [one for one in slow if made(one, "default") and made(one, "every_round")]
    for part, models, key in (("first rounds", slow, "default"), ("first rounds, the same models", both, "default"),
                              ("every round", both, "every_round")):
        lists = [one["lists"][key] for one in models if made(one, key)]
        add("models", len(models), part=part)
        add("gave", len(lists), part=part)
        for measure in LONG_MEASURES if lists else ():
            add("mean", round(fmean(listed[measure] for listed in lists), 5), part=part, measure=measure)
    return out


def start_afresh(results: side.Results, every: bool = False) -> int:
    """Sets parleml-mli's lists aside, and with them the trees, whose length follows from them; their number.
    ``every`` takes each list that parleml-mli made, by whatever name: the long models have one of their own."""
    aside = results.out / f"lists-{time.strftime('%Y%m%d-%H%M%S')}"
    aside.mkdir()
    before = [path for path in (results.out / "lists").glob("*.json")
              if (method := json.loads(path.read_text(encoding="utf-8"))["method"]) in (
                  *side.METHODS, side.TREE, side.PICTURE) or (every and method.startswith(side.OURS))]
    for path in before:
        path.rename(aside / path.name)
    return len(before)


def long_models(results: side.Results, *asked: str) -> None:
    """``rules_long_models.py`` on the run's folder of long models, as a program of its own. It adds a list to those
    ``rules_side_by_side.py`` knows, and the passes here make every list they know."""
    subprocess.run([sys.executable, str(side.HERE / "rules_long_models.py"), "--out", str(results.out / LONG), *asked],
                   check=True)


def ours(results: side.Results, out: Sequence[str], splits: str, fresh: bool, build: str, threads: int) -> None:
    if fresh:
        slow = side.Results(results.out / LONG)
        aside = start_afresh(results) + (start_afresh(slow, every=True) if (slow.out / "lists").exists() else 0)
        print(f"{aside} earlier lists of parleml-mli, and the trees of their length, set aside", flush=True)
    side.main([*out, "--splits", splits])
    side.main([*out, "--chance"])
    spectrum.main(out)
    long_models(results, "--shapes", SLOW, "--threads", str(threads), *(("--build", build) if build else ()))
    if build:
        path = results.out / "run.ours.json"
        path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "build": build}, indent=2),
                        encoding="utf-8")


def files(results: side.Results, site: Path) -> None:
    side.main(["--report", "--out", str(results.out)])
    frame = pd.read_csv(results.out / "measures.csv")
    spectrum.report(results, frame)
    rules_examples.main(["--out", str(results.out)])
    rows = rows_of(results, frame)
    if not (results.out / LONG / "models").exists():
        raise SystemExit(f"{results.out / LONG} has no models: rules_story.py ours trains them")
    long_models(results, "--report")
    with (results.out / LONG / "rules_long_models.jsonl").open(encoding="utf-8") as lines:
        rows += long_rows([json.loads(line) for line in lines])
    site.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=KEYS).to_csv(site / "mli-rules-story.csv", index=False, lineterminator="\n")
    shutil.copyfile(results.out / "examples.json", site / "mli-rules-examples.json")
    shutil.copyfile(results.out / "examples-more.json", site / "mli-rules-more.json")
    print(f"{len(rows)} numbers in {site / 'mli-rules-story.csv'}")


def ask_again(results: side.Results) -> int:
    """Sets every peer's "did not finish" aside, so that the next pass asks it once more; the number set aside. One that
    was asked again before stays as it is."""
    first, moved = results.out / "lists-first-try", 0
    first.mkdir(exist_ok=True)
    for path in sorted((results.out / "lists").glob("*.json")):
        listed = json.loads(path.read_text(encoding="utf-8"))
        if (listed["method"] in side.LISTS and listed["outcome"].startswith("did not finish")
                and not (first / path.name).exists()):
            path.replace(first / path.name)
            moved += 1
    return moved


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("step", choices=("ours", "peers", "files"))
    parser.add_argument("--splits", default="0", help="the splits of the sixteen tables (default: 0; 0,1,2 for all)")
    parser.add_argument("--fresh", action="store_true", help="ours: make parleml-mli's lists again on the saved models")
    parser.add_argument("--again", action="store_true", help="peers: ask once more for each model that did not finish")
    parser.add_argument("--build", default="", help="ours: a name for the build of parleml-mli, kept with the numbers")
    parser.add_argument("--threads", type=int, default=4, help="the threads each model trains with")
    parser.add_argument("--out", default=str(side.HERE / "results" / "rules_side_by_side"), help="the run's folder")
    parser.add_argument("--site", default=None, help="files: the folder of the two files (default: the run's folder)")
    args = parser.parse_args(argv)
    results, out = side.Results(Path(args.out)), ["--out", args.out, "--threads", str(args.threads)]
    if args.step == "ours":
        ours(results, out, args.splits, args.fresh, args.build, args.threads)
    elif args.step == "peers":
        if args.again:
            print(f"{ask_again(results)} lists that did not finish are asked for once more", flush=True)
        side.main([*out, "--peers", "--splits", args.splits])
        spectrum.main([*out, "--peers"])
    else:
        files(results, Path(args.site or args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
