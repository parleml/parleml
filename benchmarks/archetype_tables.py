# SPDX-License-Identifier: MIT
"""The archetypes of parleml-mli on public tables: the default grouping beside the dense-core grouping.

    pip install -r requirements-mli.txt
    python archetype_tables.py                    # every table of the suite, fold 0
    python archetype_tables.py --report           # the tables as numbers, and the file the site builds from

An archetype is a group of the cases of one class that the model treats alike, with a boundary: a new case is in
the archetype when it falls inside. Archetypes are a reading aid, not a prediction, so what is measured here is
what a reader gets: how many groups there are to read, how much of the class they hold, how pure they are, and
whether the same groups come back when the class is drawn again.

**The two groupings.** ``a few groups`` is what ``explain_model`` gives with no setting changed: the rows of the
class compared by their SHAP values, a Ward tree over them cut into at most twelve groups, the number chosen by
the library. ``dense cores`` is ``ArchetypeConfig(method=GroupingMethod.HDBSCAN)``, the usual recipe for
grouping cases by a model's reasons: a reduction with UMAP, then HDBSCAN, which finds any number of dense groups
and leaves the cases between them in none. Both come from the same library, on the same model and rows.

**The tables.** ``suites/rules16.json``: the fifteen binary tables of TabArena-24 on TabArena's own folds, and the
bank's telephone campaign. The class the archetypes describe is the less frequent one. None of these tables was
used to design either grouping.

**The model.** LightGBM, untuned, at 100 trees, on the table with one column per category value
(``rules_tables.FAMILIES``), trained on every row that is not a test row.

**The measures**, each on rows the model and the archetypes never saw (the test rows of ``rules_tables.load``),
except the last:

``archetypes``
    How many groups the profile reports.
``cover``
    The share of the class's test rows that fall inside an archetype's boundary.
``purity``
    Of the test rows inside an archetype's boundary, the share that are of the class.
``repeat``
    The archetypes are found again three times, each on four fifths of the class's training rows drawn at random
    (the other rows stay). The adjusted Rand index between the first groups and the new ones on the rows both
    have, averaged: 1 is the same grouping, 0 is chance. Empty when the first run found no archetype.

Every run records the versions it had installed (``run.json``). A unit that is already in ``archetypes.csv`` is
not run again.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import rules_tables
import tabarena
from recording import require_release

HERE = Path(__file__).resolve().parent
SEED = rules_tables.SEED
#: The groupings, by the name the tables give them: the default, and the dense-core method asked for by name.
GROUPINGS = ("a few groups", "dense cores")
REFITS = 3
REFIT_SHARE = 0.8
FORM = "one-hot"
RECORDED = ("parleml-mli", "parleml-fe", "lightgbm", "scikit-learn", "scipy", "umap-learn", "shap", "numpy", "pandas")
COLUMNS = ("table", "fold", "grouping", "rows_train", "class_rows", "rows_test", "class_rows_test", "archetypes",
           "in_no_archetype", "cover", "purity", "repeat", "seconds")


def _config(grouping: str, threads: int) -> Any:
    from parleml_mli import ModelExplanationConfig
    from parleml_mli.config import RuntimeConfig

    try:
        from parleml_mli.config import ArchetypeConfig, GroupingMethod
    except ImportError as exc:
        raise SystemExit("archetype_tables.py needs a parleml-mli with ArchetypeConfig (0.9.2 or a later 0.9 "
                         "release): pip install -U -r requirements-mli.txt") from exc
    archetypes = ArchetypeConfig() if grouping == "a few groups" else ArchetypeConfig(method=GroupingMethod.HDBSCAN)
    return ModelExplanationConfig(archetypes=archetypes, runtime=RuntimeConfig(n_jobs=threads, verbose=False))


def agreement(first: np.ndarray, second: np.ndarray) -> float:
    """The adjusted Rand index of two groupings of the same rows; rows in no archetype count as one group."""
    from sklearn.metrics import adjusted_rand_score

    return float(adjusted_rand_score(first, second))


def measure(model: Any, grouping: str, X: pd.DataFrame, y: np.ndarray, X_test: pd.DataFrame, y_test: np.ndarray,
            *, threads: int, seed: int = SEED) -> dict[str, Any]:
    """The archetypes of the class ``y == 1`` of ``model`` by ``grouping``, measured as the module's text says."""
    from parleml_mli import explain_model

    mask = np.asarray(y) == 1
    labels_of = pd.Series(y)
    config = _config(grouping, threads)
    started = time.perf_counter()
    result = explain_model(model=model, X=X, y=labels_of, target_mask=mask, config=config)
    seconds = time.perf_counter() - started
    labels = np.asarray(result.labels_)
    inside = np.asarray(result.predict_archetype(X_test).labels) != -1
    of_class = np.asarray(y_test) == 1
    positives, others = np.flatnonzero(mask), np.flatnonzero(~mask)
    rng = np.random.default_rng(seed)
    repeats = []
    for _ in range(REFITS if len(set(labels[labels != -1].tolist())) else 0):
        drawn = np.sort(rng.choice(len(positives), size=int(REFIT_SHARE * len(positives)), replace=False))
        rows = np.sort(np.concatenate([others, positives[drawn]]))
        again = explain_model(model=model, X=X.iloc[rows].reset_index(drop=True),
                             y=labels_of.iloc[rows].reset_index(drop=True), target_mask=mask[rows], config=config)
        repeats.append(agreement(labels[drawn], np.asarray(again.labels_)))
    found = len(set(labels[labels != -1].tolist()))
    return {"grouping": grouping, "rows_train": len(X), "class_rows": int(mask.sum()),
            "rows_test": len(X_test), "class_rows_test": int(of_class.sum()), "archetypes": found,
            "in_no_archetype": float(np.mean(labels == -1)),
            "cover": float(inside[of_class].mean()) if of_class.any() else float("nan"),
            "purity": float(of_class[inside].mean()) if inside.any() else float("nan"),
            # with no archetype found there is no grouping to find again
            "repeat": float(np.mean(repeats)) if found else float("nan"), "seconds": round(seconds, 1)}


def run_table(table: rules_tables.Table, out: Path, *, threads: int, groupings: Sequence[str] = GROUPINGS) -> None:
    """Both groupings on one split of one table, appended to ``out/archetypes.csv``."""
    target = out / "archetypes.csv"
    done = pd.read_csv(target).to_dict("records") if target.exists() else []
    given = table.given()                        # every row that is not a test row trains the model
    X, y, X_test, y_test = given.train[FORM], given.y_train, table.test[FORM], table.y_test
    model = None
    for grouping in groupings:
        if any((r["table"], r["fold"], r["grouping"]) == (table.name, table.fold, grouping) for r in done):
            print(f"[{table.name} fold {table.fold}] {grouping}: already measured", flush=True)
            continue
        if model is None:
            model = rules_tables.FAMILIES["lightgbm"].build(table.categorical, threads, SEED, False).fit(X, y)
        row = {"table": table.name, "fold": table.fold,
               **measure(model, grouping, X, y, X_test, y_test, threads=threads)}
        done.append(row)
        pd.DataFrame(done)[list(COLUMNS)].to_csv(target, index=False)
        print(f"[{table.name} fold {table.fold}] {row}", flush=True)


def site_rows(measured: pd.DataFrame) -> pd.DataFrame:
    """A row per table for the site: each grouping's numbers averaged over the folds (the count as the median)."""
    rows = []
    for name, of_table in measured.groupby("table", sort=False):
        ours, dense = (of_table[of_table["grouping"] == grouping] for grouping in GROUPINGS)
        if ours.empty or dense.empty:
            continue
        row: dict[str, Any] = {"table": name, "title": str(name).replace("_", " "),
                               "class_rows": int(ours["class_rows"].median())}
        for prefix, part in (("", ours), ("dense_", dense)):
            row[f"{prefix}archetypes"] = round(float(part["archetypes"].median()))
            for column in ("cover", "purity", "repeat"):
                row[f"{prefix}{column}"] = round(float(part[column].mean()), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def report(out: Path) -> pd.DataFrame:
    """Print the tables as numbers and write ``out/mli-archetypes.csv``, the file the site builds from."""
    measured = pd.read_csv(out / "archetypes.csv")
    site = site_rows(measured)
    site.to_csv(out / "mli-archetypes.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.float_format", "{:.2f}".format)
    print(site.drop(columns=["title"]).to_string(index=False))
    numbers = site.drop(columns=["table", "title"]).median().round(2).to_dict()
    print(f"\nmedians over {len(site)} tables: {numbers}")
    ahead = int((site["cover"] > site["dense_cover"]).sum())
    print(f"a larger share of the class inside an archetype with a few groups: {ahead} of {len(site)} tables")
    return site


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--suite", default=str(HERE / "suites" / "rules16.json"))
    parser.add_argument("--out", default=None, help="the folder of results (default: results/archetypes-<suite>)")
    parser.add_argument("--cache", default=str(tabarena.DEFAULT_CACHE), help="where the tables are downloaded")
    parser.add_argument("--tables", default=None, help="the tables to run, comma-separated (default: all)")
    parser.add_argument("--folds", default="0", help="the folds to run, comma-separated (default: 0)")
    parser.add_argument("--threads", type=int, default=4, help="the threads the model and the library work with")
    parser.add_argument("--report", action="store_true", help="read the results and write the site's file")
    args = parser.parse_args(argv)
    suite = json.loads(Path(args.suite).read_text(encoding="utf-8"))
    out = Path(args.out) if args.out else HERE / "results" / f"archetypes-{suite['name']}"
    if args.report:
        report(out)
        return 0
    require_release("parleml-mli", "requirements-mli.txt", "archetype_tables.py")
    entries = {e["name"]: e for e in suite["datasets"]}
    tables = [n.strip() for n in args.tables.split(",")] if args.tables else list(entries)
    unknown = sorted(set(tables) - set(entries))
    if unknown:
        parser.error(f"the suite has no table {', '.join(unknown)}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps({
        "suite": suite["name"], "folds": args.folds, "threads": args.threads, "python": platform.python_version(),
        "machine": platform.platform(), "versions": rules_tables._versions(RECORDED)}, indent=1), encoding="utf-8")
    for name in tables:
        for fold in (int(f) for f in args.folds.split(",")):
            run_table(rules_tables.load(entries[name], fold, Path(args.cache)), out, threads=args.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
