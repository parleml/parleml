# SPDX-License-Identifier: MIT
"""parleml-mli's rule lists across the spectrum of models and tables: model families, shallow and deep trees, category
columns and missing numbers, and classes from half of the rows down to 0.3%.

    python rules_spectrum.py                  # the models and parleml-mli's lists (requirements-mli.txt)
    python rules_spectrum.py --peers          # RuleCOSI+ and TE2Rules on the same models (requirements-rules.txt)
    python rules_spectrum.py --report         # the tables: spectrum.md

``rules_side_by_side.py`` sets the lists beside other methods where those can be used. This run asks whether the lists
stay as clean and as close to the model elsewhere. It keeps to a few tables a cell and to the first split, one setting
for everything, and it shares the results folder of ``rules_side_by_side.py``: a model both need is made once.

The cells (:func:`cells`):

``family``
    Ten families of tree models: LightGBM, XGBoost and CatBoost, scikit-learn's gradient boosting, histogram gradient
    boosting, random forest, extra trees, bagged trees and AdaBoost, and one decision tree.
``shape``
    The same model with shallow trees (depth 3), at its default, and with deep trees (depth 10; LightGBM with 255
    leaves).
``form``
    The boosters on the table's own category columns, and on numbers of which some are missing.
``share``
    The bank's campaign table with the class thinned to 5%, 1% and 0.3% of the rows. The report also groups the sixteen
    tables of ``rules_side_by_side.py`` by their class share.

The first three are run on four tables (:data:`TABLES`), chosen for their class shares and not for a result. RuleCOSI+
and TE2Rules are given every model of ``form`` and ``share``, and those of the two tables of :data:`PEER_TABLES` in the
other cells, because one list can take them the whole ten minutes.

Every measure is that of ``rules_side_by_side.py``. *Hold up* is the share of a list's rules that hold up on
the test rows by the tests of parleml-mli's own Status, given to every method alike (``rule_reading.verdicts``); the
rest do not, or decide *too few rows* to say. In every table of the report the weakest cell stands first.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

import rules_side_by_side as side
import tabarena
from recording import require_release

#: A numbers table of 3%, and three with category columns: 15%, 25% (many missing values) and 40%.
TABLES = ("taiwanese_bankruptcy_prediction", "online_shoppers_intention",
          "HR_Analytics_Job_Change_of_Data_Scientists", "E-CommereShippingData")
PEER_TABLES = ("online_shoppers_intention", "E-CommereShippingData")
#: The table whose class is thinned, and the shares.
THINNED, SHARES = "bank_marketing", ("0.05", "0.01", "0.003")
ALL_FAMILIES = (*side.FAMILIES, *side.MORE_FAMILIES)
PEERS = ("RuleCOSI+", "TE2Rules")
LISTS = (side.OURS, side.SEQUENTIAL, side.SHARPEST, side.INDEPENDENT)


def cells(tables: Sequence[str] = TABLES) -> list[tuple[str, str, side.Unit]]:
    """Every model of the run with the part and the cell it belongs to."""
    out = [("family", side.family_label(family), side.Unit(name, 0, family)) for family in ALL_FAMILIES
           for name in tables]
    shaped = [(family, shape) for family in side.BOOSTERS for shape in ("shallow", "default", "deep")]
    # A random forest grows its trees to the end by default, and gradient boosting's default is depth 3.
    shaped += [("random_forest", "shallow"), ("random_forest", "default"), ("gradient_boosting", "default"),
               ("gradient_boosting", "deep")]
    out += [("shape", f"{side.family_label(family)}, {shape}", side.Unit(name, 0, family, shape=shape))
            for family, shape in shaped for name in tables]
    out += [("form", f"{side.family_label(family)}, {'category columns' if form == 'columns' else 'missing numbers'}",
             side.Unit(name, 0, family, form)) for form in ("columns", "missing") for family in side.BOOSTERS
            for name in tables]
    out += [("share", f"{100 * float(share):g}% of the rows, {side.family_label(family)}",
             side.Unit(f"{THINNED}@{share}", 0, family)) for share in SHARES for family in side.BOOSTERS]
    return out


def for_peers(part: str, unit: side.Unit) -> bool:
    return part in ("form", "share") or unit.table in PEER_TABLES


# ---- the report --------------------------------------------------------------------------------------------------

COLUMNS = {side.OURS: ["rules", "conditions", "removable", "removable_score_kept", "agreement_threshold",
                       "kappa_threshold", "agreement_half", "f1", "f1_model", "holds_up", "too_few_rows", "seconds"],
           side.SEQUENTIAL: ["rules", "conditions", "removable", "removable_score_kept", "agreement_half", "found",
                             "precision", "f1", "f1_model", "holds_up", "too_few_rows", "seconds"],
           side.INDEPENDENT: ["ideas", "rules", "conditions", "precision", "lift", "holds_up", "too_few_rows",
                              "seconds"]}
COLUMNS |= {"RuleCOSI+": COLUMNS[side.OURS], "TE2Rules": COLUMNS[side.SEQUENTIAL],
            side.SHARPEST: COLUMNS[side.SEQUENTIAL]}
#: The measure whose smallest value puts a cell first.
WEAKEST = {side.OURS: "kappa_threshold", "RuleCOSI+": "kappa_threshold", side.SEQUENTIAL: "f1", side.SHARPEST: "f1",
           "TE2Rules": "f1", side.INDEPENDENT: "holds_up"}


def cell_table(rows: pd.DataFrame, method: str) -> str:
    """One method over the cells of a part: on how many models it gave a list with a rule in it, and the means of its
    measures over those lists, the weakest cell first."""
    of = rows[rows["method"] == method]
    if of.empty:
        return "Not run.\n"
    lines = []
    for cell, there in of.groupby("cell", sort=False):
        gave = there[(there["outcome"] == "ok") & (there["rules"] > 0)]
        means = gave[COLUMNS[method]].mean()
        said = there.loc[there["outcome"] != "ok", "outcome"].str.slice(0, 60).value_counts()
        empty = int(((there["outcome"] == "ok") & (there["rules"] == 0)).sum())
        why = [f"{text} ({n})" for text, n in said.items()] + ([f"a list without a rule ({empty})"] if empty else [])
        weak = means[WEAKEST[method]]
        lines.append((weak if pd.notna(weak) else -1.0,
                      f"| {cell} | {len(gave)} of {len(there)} | " + " | ".join(
                          side._written(c, means[c]) for c in COLUMNS[method])
                      + f" | {'; '.join(why).replace('|', '/')} |"))
    head = f"| cell | gave a list | {' | '.join(side.SHOWN[c] for c in COLUMNS[method])} | otherwise |"
    return "\n".join([head, "|---" * (len(COLUMNS[method]) + 3) + "|", *(line for _, line in sorted(lines))]) + "\n"


def placed(frame: pd.DataFrame) -> pd.DataFrame:
    """The rows of ``measures.csv`` with the ``part`` and ``cell`` each belongs to; a model of two cells stands twice.
    ``band`` groups the default boosters of the sixteen tables by class share."""
    where = pd.DataFrame([{"part": part, "cell": cell, "table": u.table, "split": u.split, "family": u.family,
                           "form": u.form, "shape": u.shape} for part, cell, u in cells()])
    rows = where.merge(frame, on=["table", "split", "family", "form", "shape"])
    plain = frame[(frame["form"] == "one-hot") & (frame["shape"] == "default") & (frame["split"] == 0)
                  & frame["family"].isin(side.BOOSTERS) & ~frame["table"].str.contains("@")]
    bands = pd.cut(plain["class_share"], [0, 0.05, 0.15, 0.3, 0.51], right=False,
                   labels=["under 5%", "5% to 15%", "15% to 30%", "30% to 50%"])
    return pd.concat([rows, plain.assign(part="band", cell=bands.astype(str))], ignore_index=True)


def report(results: side.Results, frame: pd.DataFrame) -> str:
    """The tables, as Markdown; written to ``spectrum.md``."""
    rows = placed(frame)
    parts = {"family": "Model families", "shape": "Shallow and deep trees",
             "form": "Category columns and missing numbers", "band": "The sixteen tables by class share, the boosters",
             "share": f"{THINNED}, its class thinned"}
    out = ["# Across the spectrum", "", "Means over the lists of each cell; the weakest cell stands first. The "
           "measures are defined in `rules_side_by_side.py` and `rules_spectrum.py`.", ""]
    for part, title in parts.items():
        out += [f"## {title}", ""]
        for method in (*LISTS, *PEERS):
            if part == "band" and method in (side.INDEPENDENT, "TE2Rules"):
                continue                                                  # not run on all sixteen tables
            out += [f"**{method}**", "", cell_table(rows[rows["part"] == part], method)]
    text = "\n".join(out)
    (results.out / "spectrum.md").write_text(text, encoding="utf-8")
    return text


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    step = parser.add_mutually_exclusive_group()
    step.add_argument("--peers", action="store_true", help="RuleCOSI+ and TE2Rules on the saved models")
    step.add_argument("--report", action="store_true", help="measure the lists of the folder and print the tables")
    parser.add_argument("--parts", default="family,shape,form,share", help="the parts to run, comma-separated")
    parser.add_argument("--tables", default=None, help="only the models of these tables, comma-separated")
    parser.add_argument("--minutes", type=float, default=10.0, help="the processor minutes a method gets on one model")
    parser.add_argument("--threads", type=int, default=4, help="the threads each model trains with")
    parser.add_argument("--out", default=str(side.HERE / "results" / "rules_side_by_side"))
    parser.add_argument("--cache", default=str(tabarena.DEFAULT_CACHE))
    args = parser.parse_args(argv)
    suite = json.loads((side.HERE / "suites" / "rules16.json").read_text(encoding="utf-8"))
    entries, results, cache = {e["name"]: e for e in suite["datasets"]}, side.Results(Path(args.out)), Path(args.cache)
    if args.report:
        print(report(results, side.measured(results, entries, cache)))
        return 0
    if not args.peers:
        require_release("parleml-mli", "requirements-mli.txt", "rules_spectrum.py")
    side.record_run(results, "spectrum-peers" if args.peers else "spectrum-ours", args.minutes, args.threads)
    warnings.filterwarnings("ignore")
    wanted = [(part, unit) for part, _, unit in cells() if part in args.parts.split(",")
              and (not args.tables or unit.table in args.tables.split(","))]
    for name in dict.fromkeys(unit.table for _, unit in wanted):
        table = side.load(entries, name, 0, cache)
        for part, unit in wanted:
            if unit.table != name or (unit.form == "missing" and not table.train["missing"].isna().any(axis=None)) \
                    or (unit.form == "columns" and not table.categorical):
                continue
            if not args.peers:
                side.run_ours(results, unit, table, args.minutes, args.threads, LISTS)
            elif for_peers(part, unit):
                side.run_peers(results, unit, table, args.minutes, PEERS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
