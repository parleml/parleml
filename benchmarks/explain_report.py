# SPDX-License-Identifier: MIT
"""The tables and the browsable report of a run of ``explain_models.py``.

    python explain_report.py results/explain1

Prints two tables from the run's CSV files: what parleml-mli gave for each model family with the seconds each step
took (``models.csv``), and the rule lists against the baselines at equal coverage on the test rows
(``comparison.csv``). Then writes ``<results>/report/``: ``index.html`` with the same tables and the comparison's
curves, and a page per family drawn from its saved result (``<family>.result.joblib``) with parleml-mli's own figures:
the rules with their Train and Test numbers, the archetypes, the error tree, a tree of the model as parleml-mli draws
it (rows and positives in every leaf, coloured by them, categories by name), the surrogate tree, the strongest
columns' effects and the evaluation on the test rows. Every figure is the library's: this script only calls it and
lays the page out. ``--no-pages`` prints the tables alone, and ``--no-seconds`` leaves every time out, for a run that
shared its machine with other work: its seconds measure that work too.

A figure a family does not have is left out of its page, with the library's message where the run recorded one. The
tree drawings need Graphviz's ``dot`` on the path.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import rule_baselines as baselines
from explain_models import FAMILIES, recorded

__all__ = ["best_baselines", "comparison_table", "kept_table", "libraries_table", "main", "models_table",
           "site_examples", "site_tables", "without_seconds"]

#: The steps of ``models.csv``, as the table names them.
STEPS = {"profile_s": "archetypes and evaluation", "rules_s": "rules", "explanations_s": "explanations",
         "error_tree_s": "error tree"}
METHODS = {"independent": "independent target rules", "sequential": "sequential target rules"}
#: parleml-mli's rule lists in ``comparison.csv`` and ``curves.csv``, as the tables name them.
OURS = {"parleml-mli sequential": "parleml-mli: sequential target rules",
        "parleml-mli independent, most precise first": "parleml-mli: independent target rules, most precise first",
        "parleml-mli independent": "parleml-mli: independent target rules, in the order found"}
STYLE = """
body{font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:#1b1f24;margin:0;background:#fff}
main{max-width:1100px;margin:0 auto;padding:24px 20px 80px}
h1{font-size:26px;margin:8px 0 4px} h2{font-size:19px;margin:36px 0 8px;border-top:1px solid #e3e6ea;padding-top:20px}
p.lead{color:#4a5360;margin:4px 0 16px} nav a{margin-right:14px} a{color:#1557b0}
table{border-collapse:collapse;font-size:13.5px;margin:8px 0 16px}
th,td{padding:5px 10px;border-bottom:1px solid #e3e6ea;text-align:right;vertical-align:top}
th:first-child,td:first-child{text-align:left} th{font-weight:600;background:#f6f7f9}
td.text{text-align:left;font-family:ui-monospace,Consolas,monospace;font-size:12.5px;max-width:560px}
.note{color:#6a7482;font-size:13px} .tree{overflow:auto;border:1px solid #e3e6ea;padding:8px} .tree svg{max-width:none}
.ok{color:#17703a} .bad{color:#a8321f} .few{color:#6a7482}
"""


def _number(value: Any, digits: int = 3) -> str:
    return "–" if value is None or (isinstance(value, float) and np.isnan(value)) else f"{value:.{digits}f}"


def _count(value: Any) -> str:
    return "–" if pd.isna(value) else f"{int(value):,}"


def without_seconds(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """The run's ``tables`` with no time in them: the steps' seconds, the training's, the whole explanation's and the
    rule libraries'. The tables and pages made from them have no column and no sentence of seconds."""
    timed = {"models": [*STEPS, "train_s", "explain_s"], "libraries": ["seconds"]}
    return {name: frame.drop(columns=timed.get(name, []), errors="ignore") for name, frame in tables.items()}


def _ran(run: dict[str, Any]) -> str:
    """The versions a run recorded, the build of parleml-mli named beside its version."""
    return ", ".join(f"{k} {v}" + (f" (build {run['build']})" if k == "parleml-mli" and run.get("build") else "")
                     for k, v in run["versions"].items())


def models_table(models: pd.DataFrame) -> pd.DataFrame:
    """A row per family: the model's AUC on the test rows, what parleml-mli gave for it and, where the run has them,
    the seconds of each step."""
    rows = []
    for _, m in models.iterrows():
        row = {"model": m["label"], "AUC": _number(m["auc"]), "archetypes": _count(m.get("archetypes"))}
        for method, title in METHODS.items():
            n, held = m.get(f"{method}_rules"), m.get(f"{method}_holds_up")
            row[f"{title} (hold up / all)"] = "–" if pd.isna(n) else f"{int(held)} / {int(n)}"
        row["surrogate fidelity (rows the tree was not grown on)"] = _number(m.get("surrogate_fidelity_test"))
        worst, overall = m.get("worst_cohort_error_rate"), m.get("error_rate")
        row["worst segment's error rate (overall)"] = (
            "–" if pd.isna(worst) else f"{worst:.1%} ({overall:.1%})")
        row["tree drawings"] = "yes" if m.get("tree_drawings", 0) and not pd.isna(m.get("tree_drawings")) else "–"
        row["SHAP values"] = m.get("shap_values") if isinstance(m.get("shap_values"), str) else "–"
        for key, title in STEPS.items():
            if key in models:
                row[f"{title}, s"] = _number(m[key], 0)
        rows.append(row)
    return pd.DataFrame(rows)


def best_baselines(comparison: pd.DataFrame) -> pd.DataFrame:
    """``comparison.csv`` with each baseline kept at its best size: per family, coverage and kind of baseline (the
    surrogate tree, the tree on the labels, RuleFit), the size with the highest precision on the test rows. The
    choice is made on the test rows, in the baselines' favour."""
    frame = comparison.copy()
    frame["kind"] = frame["method"].str.replace(r" depth \d+$| \d+ rules$", "", regex=True)
    best = frame.sort_values("precision", ascending=False).groupby(["family", "at_coverage", "kind"], sort=False)
    return best.head(1).sort_values(["family", "at_coverage", "precision"], ascending=[True, True, False])


def comparison_table(comparison: pd.DataFrame, family: str) -> pd.DataFrame:
    """For one family, a row per method and a column per coverage: the precision on the test rows at that coverage, with
    the number of rules used."""
    best = best_baselines(comparison[comparison["family"] == family])
    cells: dict[str, dict[str, str]] = {}
    for _, row in best.iterrows():
        used = f" ({int(row['rules'])} rules)" if row["rules"] else ""
        cells.setdefault(row["kind"], {})[f"top {row['at_coverage']:.0%}"] = f"{row['precision']:.1%}{used}"
    order = sorted(cells, key=_rank)
    columns = [f"top {c:.0%}" for c in baselines.COVERAGES]
    return pd.DataFrame([{"rule list": OURS.get(kind, kind), **{c: cells[kind].get(c, "–") for c in columns}}
                         for kind in order])


def _rank(kind: str) -> tuple[int, str]:
    """The model's own scores first, then parleml-mli's lists, the rule libraries, and the plain baselines."""
    if kind.startswith("the model"):
        return 0, kind
    if kind in OURS:
        return 1, str(list(OURS).index(kind))
    return (2 if kind in baselines.LIBRARIES else 3), kind


def kept_table(curves: pd.DataFrame, comparison: pd.DataFrame, family: str, coverage: float = 0.05) -> pd.DataFrame:
    """For one family, what each rule list showed on the rows it was found on and what the same rules gave on the
    test rows. A list is read from the top until it flags ``coverage`` of the rows it was found on (parleml-mli's:
    the training rows; a baseline's: the training and the choosing rows); the row gives the precision of those rules
    there, on the test rows, and the difference in points. A baseline is shown at the size the comparison table shows
    for that coverage."""
    best = best_baselines(comparison[comparison["family"] == family])
    shown = best[np.isclose(best["at_coverage"], coverage)]
    mine = curves[curves["family"] == family]
    rows = []
    for method, kind in zip(shown["method"], shown["kind"], strict=True):
        points = mine[mine["method"] == method].sort_values("rules")
        reached = points[points["coverage_train"] >= coverage]
        if reached.empty:
            continue
        at = reached.iloc[0]
        rows.append({"rule list": OURS.get(kind, kind), "kind": kind, "rules": int(at["rules"]),
                     "precision, training rows": f"{at['precision_train']:.1%}",
                     "precision, test rows": f"{at['precision_test']:.1%}",
                     "difference, points": f"{100 * (at['precision_test'] - at['precision_train']):+.1f}"})
    rows.sort(key=lambda row: _rank(row.pop("kind")))
    return pd.DataFrame(rows)


def libraries_table(libraries: pd.DataFrame) -> pd.DataFrame:
    """``libraries.csv`` as a table: per model and rule library, what it read, the rules it gave for the positive
    class and its seconds, or why it gave none."""
    return pd.DataFrame([{
        "model": FAMILIES[row["family"]].label if row["family"] in FAMILIES else row["family"],
        "library": row["library"], "reads": row["reads"],
        "rules for the positive class": "–" if not row["rules"] else f"{int(row['rules'])}",
        **({"seconds": _number(row["seconds"], 0)} if "seconds" in libraries else {}),
        "note": row["note"] if isinstance(row["note"], str) else ""} for _, row in libraries.iterrows()])


def _slug(kind: str) -> str:
    """A rule list's kind as a key without spaces or commas: ``parleml_mli_sequential``, ``surrogate_tree``."""
    return re.sub(r"[^a-z0-9]+", "_", kind.lower()).strip("_")


def site_tables(tables: dict[str, pd.DataFrame], families: Sequence[str]) -> dict[str, pd.DataFrame]:
    """The run as three tables of plain numbers, no value holding a comma.

    ``mli-results.csv`` has a row per family: what the model is, what parleml-mli gave for it and the seconds of
    each step. ``mli-rules.csv`` has, per family, rule list and coverage, the precision of the list on the test rows and
    the rules it took (a baseline at its best size, as :func:`best_baselines` chooses it). ``mli-rules-kept.csv``
    has the rows of :func:`kept_table` as numbers: the same rules on the training and on the test rows."""
    models = tables["models"].set_index("family")
    results = []
    for family in families:
        m = models.loc[family]
        said = m.get("shap_values")
        shap = re.fullmatch(r"(\w+)(?:, ([\d,]+) of ([\d,]+) positive rows)?", said if isinstance(said, str) else "")
        row = {"family": family, "label": m["label"].split(" (")[0], "reads": m["reads"],
               "columns": int(m["columns"]), "rows_train": int(m["rows_train"]), "rows_choose": int(m["rows_choose"]),
               "rows_test": int(m["rows_test"]),
               "positives_test": int(m["positives_test"]), "auc": round(float(m["auc"]), 6),
               "archetypes": _whole(m.get("archetypes"))}
        for method in METHODS:
            for part in ("rules", "holds_up", "does_not_hold_up", "too_few_rows"):
                row[f"{method}_{part}"] = _whole(m.get(f"{method}_{part}"))
        row.update({
            "surrogate_fidelity_test": _rounded(m.get("surrogate_fidelity_test"), 6),
            "error_rate": _rounded(m.get("error_rate"), 6),
            "worst_cohort_error_rate": _rounded(m.get("worst_cohort_error_rate"), 6),
            "worst_cohort_rows": _rounded(m.get("worst_cohort_rows"), 6),
            "tree_drawings": _whole(m.get("tree_drawings")),
            "shap_method": shap.group(1) if shap else "",
            "shap_rows": (shap.group(2) or "").replace(",", "") if shap else "",
            "shap_rows_of": (shap.group(3) or "").replace(",", "") if shap else "",
            **{key: _rounded(m.get(key), 1) for key in (*STEPS, "train_s")}})
        results.append(row)

    best = best_baselines(tables["comparison"]) if len(tables["comparison"]) else pd.DataFrame()
    rules = [{"family": r.family, "list": _slug(r.kind), "coverage": r.at_coverage, "precision": round(r.precision, 6),
              "rules": int(r.rules)} for r in best.itertuples() if not pd.isna(r.precision)]
    kept = []
    for family in families:
        if not len(best) or not (best["family"] == family).any():
            continue
        mine = best[(best["family"] == family) & np.isclose(best["at_coverage"], 0.05)]
        curves = tables["curves"][tables["curves"]["family"] == family]
        for method, kind in zip(mine["method"], mine["kind"], strict=True):
            reached = curves[(curves["method"] == method) & (curves["coverage_train"] >= 0.05)].sort_values("rules")
            if len(reached):
                at = reached.iloc[0]
                kept.append({"family": family, "list": _slug(kind), "rules": int(at["rules"]),
                             "precision_train": round(at["precision_train"], 6),
                             "precision_test": round(at["precision_test"], 6)})
    return {"mli-results.csv": pd.DataFrame(results), "mli-rules.csv": pd.DataFrame(rules),
            "mli-rules-kept.csv": pd.DataFrame(kept)}


#: The baseline lists whose rules a page quotes beside the library's: the trees small enough to read whole.
QUOTED_LISTS = ("tree on the labels depth 3", "surrogate tree depth 3")


def site_examples(tables: dict[str, pd.DataFrame], families: Sequence[str], top: int = 8) -> dict[str, Any]:
    """Per family, the rules and segments a page can quote: the first ``top`` sequential target rules in their own
    order, each with what the list has found once it is read that far; the ``top`` independent target rules with
    the highest lower bound of precision on the training rows; the error tree's ``top`` worst segments; what every
    list is about (``lists``: a row of ``lists.csv`` per list); the leaves of the small trees
    (:data:`QUOTED_LISTS`) as rules; and the most precise independent rules that share few rows with one another
    (``apart``). Every rule carries its numbers on the training and on the test rows, and
    the library's rules their verdict there."""
    found: dict[str, Any] = {}
    for family in families:
        entry: dict[str, Any] = {}
        rules = tables["rules"][tables["rules"]["family"] == family] if len(tables["rules"]) else pd.DataFrame()
        curves = tables["curves"][tables["curves"]["family"] == family] if len(tables["curves"]) else pd.DataFrame()
        for method in METHODS:
            mine = rules[rules["method"] == method] if len(rules) else rules
            if method == "independent" and len(mine):
                mine = mine.sort_values("precision_lower", ascending=False, kind="stable")
            so_far = (curves[curves["method"] == f"parleml-mli {method}"].set_index("rules")
                      if method == "sequential" and len(curves) else pd.DataFrame())
            entry[method] = [{
                "text": str(r.text).rsplit(" -> ", 1)[0], "conditions": int(r.n_conditions),
                "precision_train": round(float(r.confidence), 6), "coverage_train": round(float(r.coverage), 6),
                "precision_test": None if pd.isna(r.precision_holdout) else round(float(r.precision_holdout), 6),
                "coverage_test": None if pd.isna(r.coverage_holdout) else round(float(r.coverage_holdout), 6),
                "rows_test": None if pd.isna(r.n_covered_holdout) else int(r.n_covered_holdout),
                "holds_up": r.holds_up if isinstance(r.holds_up, str) else None,
                **({"list_flags_test": round(float(so_far.loc[i, "coverage_test"]), 6),
                    "list_precision_test": round(float(so_far.loc[i, "precision_test"]), 6),
                    "list_finds_test": round(float(so_far.loc[i, "recall_test"]), 6)} if i in so_far.index else {}),
            } for i, r in enumerate(mine.head(top).itertuples(), start=1)]
        cohorts = tables["cohorts"][tables["cohorts"]["family"] == family] if len(tables["cohorts"]) else []
        entry["cohorts"] = [{
            "text": str(c.rule_text), "rows": int(c.n_samples), "errors": int(c.n_errors),
            "error_rate": round(float(c.error_rate), 6), "error_rate_low": round(float(c.error_rate_lo), 6),
            "rows_share": round(float(c.coverage), 6), "errors_share": round(float(c.error_share), 6),
        } for c in (cohorts.sort_values("error_rate_lo", ascending=False).head(top).itertuples()
                    if len(cohorts) else [])]
        lists = tables["lists"][tables["lists"]["family"] == family] if len(tables["lists"]) else pd.DataFrame()
        entry["lists"] = {_slug(str(row.method)): {
            "rules": int(row.rules), "target_rules": int(row.target_rules),
            "flags_test": round(float(row.coverage_test), 6),
            "precision_test": None if pd.isna(row.precision_test) else round(float(row.precision_test), 6),
            "finds_test": round(float(row.recall_test), 6),
            "shared_rows": None if pd.isna(row.shared_rows) else round(float(row.shared_rows), 6),
        } for row in lists.itertuples()}
        quoted = tables["baseline_rules"]
        quoted = quoted[(quoted["family"] == family) & quoted["method"].isin(QUOTED_LISTS)] if len(quoted) else quoted
        entry["leaves"] = {_slug(str(method)): [{
            "text": str(r.text), "conditions": int(r.conditions), "rows_train": int(r.rows_train),
            "precision_train": round(float(r.precision_train), 6), "rows_test": int(r.rows_test),
            "precision_test": None if pd.isna(r.precision_test) else round(float(r.precision_test), 6),
        } for r in rows.sort_values("rank").itertuples()] for method, rows in quoted.groupby("method", sort=False)}
        picks = tables["rules_apart"]
        if len(picks):
            picks = picks[(picks["family"] == family) & (picks["method"] == "parleml-mli independent")]
        verdicts = dict(zip(rules["text"], rules["holds_up"], strict=True)) if len(rules) else {}
        entry["apart"] = [{
            "text": str(r.text).rsplit(" -> ", 1)[0], "conditions": int(r.conditions),
            "precision_train": round(float(r.precision_train), 6), "rows_test": int(r.rows_test),
            "precision_test": None if pd.isna(r.precision_test) else round(float(r.precision_test), 6),
            "holds_up": verdicts.get(r.text) if isinstance(verdicts.get(r.text), str) else None,
        } for r in (picks.sort_values("rank").itertuples() if len(picks) else [])]
        found[family] = entry
    return found


def _whole(value: Any) -> Any:
    return "" if value is None or pd.isna(value) else int(value)


def _rounded(value: Any, digits: int) -> Any:
    return "" if value is None or pd.isna(value) else round(float(value), digits)


def _html_table(frame: pd.DataFrame, text_columns: Sequence[str] = ()) -> str:
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in frame.columns)
    body = []
    for _, row in frame.iterrows():
        cells = []
        for c in frame.columns:
            kind = " class='text'" if c in text_columns else ""
            cells.append(f"<td{kind}>{row[c] if c == '_html' else html.escape(str(row[c]))}</td>")
        body.append(f"<tr>{''.join(cells)}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def _page(title: str, lead: str, body: str, *, nav: str) -> str:
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width,initial-scale=1'><title>{html.escape(title)}</title><style>{STYLE}</style>"
            f"<script src='plotly.min.js'></script></head><body><main><nav>{nav}</nav><h1>{html.escape(title)}</h1>"
            f"<p class='lead'>{lead}</p>{body}</main></body></html>")


def _figure(make: Callable[[], Any], *, height: int | None = None) -> str:
    """The figure ``make`` returns, as a division of the page; empty when the family does not have it."""
    try:
        figure = make()
    except Exception as exc:                       # noqa: BLE001 - a family without this figure
        return f"<p class='note'>Not available for this model: {html.escape(str(exc).splitlines()[0][:200])}</p>"
    if figure is None:
        return ""
    if height:
        figure.update_layout(height=height)
    return figure.to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False})


def _tree_svg(dot: str) -> str:
    """A tree's Graphviz source drawn as SVG, or a note when ``dot`` is not installed."""
    import graphviz

    try:
        svg = graphviz.Source(dot).pipe(format="svg").decode("utf-8")
    except graphviz.ExecutableNotFound:
        return "<p class='note'>The drawing needs Graphviz's <code>dot</code> on the path.</p>"
    return f"<div class='tree'>{svg[svg.index('<svg'):]}</div>"


def _curves_figure(curves: pd.DataFrame, comparison: pd.DataFrame, family: str) -> Any:
    """Precision against coverage on the test rows: parleml-mli's lists, each baseline at the size the table
    shows for the widest coverage, and the model's own highest scores."""
    import plotly.graph_objects as go

    mine = curves[curves["family"] == family]
    best = best_baselines(comparison[comparison["family"] == family])
    widest = best[best["at_coverage"] == max(baselines.COVERAGES)]
    shown = [m for m in widest["method"] if m in set(mine["method"])]
    figure = go.Figure()
    for method in shown:
        points = mine[(mine["method"] == method) & (mine["coverage_test"] <= 0.2)]
        ours = method.startswith("parleml-mli")
        figure.add_trace(go.Scatter(x=points["coverage_test"], y=points["precision_test"], name=method,
                                    mode="lines+markers", line={"width": 3 if ours else 1.5,
                                                                "dash": "solid" if ours else "dot"}))
    reference = comparison[(comparison["family"] == family) & (comparison["method"].str.startswith("the model"))]
    figure.add_trace(go.Scatter(x=reference["coverage"], y=reference["precision"], name="the model's highest scores",
                                mode="markers", marker={"symbol": "diamond", "size": 10, "color": "#444"}))
    figure.update_layout(xaxis_title="share of the test rows flagged", yaxis_title="precision on the test rows",
                         xaxis_tickformat=".0%", yaxis_tickformat=".0%", template="plotly_white", height=420,
                         legend={"orientation": "h", "y": -0.25}, margin={"t": 20})
    return figure


def _rules_html(rules: pd.DataFrame, family: str, method: str, top: int = 12) -> str:
    frame = rules[(rules["family"] == family) & (rules["method"] == method)].head(top)
    if frame.empty:
        return ""
    marks = {"holds_up": "<span class='ok'>holds up</span>", "does_not_hold_up": "<span class='bad'>does not</span>",
             "too_few_rows": "<span class='few'>too few rows</span>"}
    shown = pd.DataFrame({
        "rule": frame["text"],
        "Train precision": frame["confidence"].map(lambda v: f"{v:.1%}"),
        "Train recall": frame["recall"].map(lambda v: f"{v:.1%}"),
        "Test precision": frame["precision_holdout"].map(lambda v: f"{v:.1%}"),
        "Test recall": frame["recall_holdout"].map(lambda v: f"{v:.1%}"),
        "Test lift": frame["lift_holdout"].map(lambda v: _number(v, 1)),
        "_html": frame["holds_up"].astype(str).map(lambda v: marks.get(v, "–")),
    })
    return _html_table(shown, text_columns=["rule"]).replace("<th>_html</th>", "<th>on the test rows</th>")


KEPT_TITLE = ("<h3>What the rules showed where they were found, and what they gave on new rows</h3><p class='note'>"
              "Each list is read from the top until it flags 5% of the training rows. The same rules are then "
              "measured on the test rows.</p>")


def _family_page(family: str, out: Path, tables: dict[str, pd.DataFrame], nav: str) -> str:
    from parleml_mli import ModelExplanation

    model = tables["models"].set_index("family").loc[family]
    result = ModelExplanation.load(out.parent / f"{family}.result.joblib")
    parts = [f"<p>{html.escape(str(model['model']))} trained on {int(model['rows_train']):,} rows at plain settings, "
             f"reading {'the table’s own columns' if model['reads'] == 'columns' else 'one column per category value'}"
             f". AUC {model['auc']:.3f} on the {int(model['rows_test']):,} test rows "
             f"({int(model['positives_test']):,} positives)."
             + (f" parleml-mli took {model['explain_s']:.0f} seconds for everything on this page."
                if "explain_s" in model.index else "") + "</p>"]
    notes = [(STEPS[f"{k[:-5]}_s"], model[k]) for k in model.index
             if k.endswith("_note") and isinstance(model[k], str) and model[k]]
    if notes:
        parts.append("<p class='note'>Not available for this model: " + "; ".join(
            f"{step} ({html.escape(message)})" for step, message in notes) + "</p>")

    rules = tables["rules"]
    if len(rules) and (rules["family"] == family).any():
        parts.append("<h2>Rules for the positive class, tested on rows they were not found on</h2>")
        for method, title in METHODS.items():
            listed = _rules_html(rules, family, method)
            if listed:
                n = int(((rules["family"] == family) & (rules["method"] == method)).sum())
                parts.append(f"<h3>{title.capitalize()} ({n} rules; the first {min(n, 12)})</h3>{listed}")
        parts.append("<h3>Against other ways to get rules, at equal coverage</h3>")
        parts.append(_html_table(comparison_table(tables["comparison"], family)))
        parts.append(_figure(lambda: _curves_figure(tables["curves"], tables["comparison"], family)))
        parts.append(KEPT_TITLE)
        parts.append(_html_table(kept_table(tables["curves"], tables["comparison"], family)))
        parts.append(_figure(lambda: result.plot_rules("independent"), height=520))
    if len(result.summary_):
        parts.append(f"<h2>Archetypes: {len(result.summary_)} groups of positive rows the model treats alike</h2>")
        parts.append(_figure(result.plot_umap, height=520))
        parts.append(_figure(result.plot_feature_heatmap, height=560))
    if result.explanations_ is not None and result.explanations_.error_tree is not None:
        parts.append("<h2>Where the model is wrong: the error tree</h2>")
        cohorts = tables["cohorts"]
        mine = cohorts[cohorts["family"] == family].head(6)
        parts.append(_html_table(pd.DataFrame({
            "segment": mine["rule_text"], "rows": mine["n_samples"].map(lambda v: f"{int(v):,}"),
            "error rate": mine["error_rate"].map(lambda v: f"{v:.1%}"),
            "at least": mine["error_rate_lo"].map(lambda v: f"{v:.1%}"),
            "share of all errors": mine["error_share"].map(lambda v: f"{v:.1%}")}), text_columns=["segment"]))
        parts.append(_figure(result.plot_error_tree, height=560))
    if result.tree_diagrams_:
        parts.append("<h2>A tree of the model, as parleml-mli draws it</h2><p class='note'>The model's first tree. "
                     "Every leaf shows the training rows that reach it by class and is coloured by them; a split "
                     "on a category names the categories.</p>")
        parts.append(_tree_svg(result.tree_diagrams_[0]))
    if result.explanations_ is not None:
        parts.append("<h2>Global explanations</h2>")
        if result.explanations_.surrogate is not None:
            parts.append(_figure(result.plot_surrogate, height=560))
        parts.append(_figure(result.plot_permutation_importance, height=420))
        for column in list(result.explanations_.pdp)[:2]:
            parts.append(_figure(lambda column=column: result.plot_pdp(column), height=380))
    evaluation = result.model_evaluation_
    if evaluation is not None:
        parts.append("<h2>Evaluation on the test rows</h2>")
        for name in ("plot_precision_recall_curve", "plot_reliability_diagram", "plot_lift_chart"):
            if hasattr(evaluation, name):
                parts.append(_figure(getattr(evaluation, name), height=400))
    return _page(f"{model['label']}: explained with parleml-mli",
                 "A model trained without ParleML, on the public Bank Marketing table, and what "
                 "<code>pip install parleml-mli</code> gives for it. Every figure is the library's own.",
                 "".join(parts), nav=nav)


def _index_page(tables: dict[str, pd.DataFrame], run: dict[str, Any], nav: str, families: Sequence[str]) -> str:
    models = tables["models"]
    timed = "explain_s" in models
    parts = [f"<p>{run['rows_train']:,} training rows of the public Bank Marketing table (11.7% positives), and its "
             f"held-out rows parted in two: {run['rows_choose']:,} choosing rows and {run['rows_test']:,} test rows. "
             "Each model was trained on the training rows at plain settings and then explained. parleml-mli's rules "
             "are found on the training rows and kept when they hold up on the choosing rows; every other list is "
             "fitted on the training and the choosing rows. Every number on these pages that is not a training "
             "number is measured on the test rows, which chose nothing.</p>",
             "<h2>What each model family gets" + (", and how long it takes" if timed else "") + "</h2>",
             _html_table(models_table(models)),
             "<p class='note'>Rules: of the rules a list keeps (those that held up on the choosing rows), the ones "
             "that hold up again on the test rows."
             + (f" Seconds are on this run's machine ({html.escape(run['machine'])}, {run['threads']} threads)."
                if timed else "") + "</p>"]
    compared = set(tables["comparison"]["family"]) if len(tables["comparison"]) else set()
    with_rules = [f for f in families if f in compared]
    if with_rules:
        parts.append("<h2>The rules against other ways to get rules, at equal coverage</h2><p>Each list is read "
                     "from the top until it flags the given share of the test rows; the cell is the precision "
                     "of the rows flagged. The baselines are shown at their best size, chosen on the test rows "
                     "in their favour. The model's own highest scores are the reference: no readable list of the "
                     "same columns is expected to beat them.</p>")
        for family in with_rules:
            parts.append(f"<h3>{html.escape(FAMILIES[family].label)}</h3>")
            parts.append(_html_table(comparison_table(tables["comparison"], family)))
        parts.append(_figure(lambda: _curves_figure(tables["curves"], tables["comparison"], with_rules[0])))
        parts.append(KEPT_TITLE.replace("h3>", "h2>"))
        for family in with_rules:
            parts.append(f"<h3>{html.escape(FAMILIES[family].label)}</h3>")
            parts.append(_html_table(kept_table(tables["curves"], tables["comparison"], family)))
    if len(tables["libraries"]):
        parts.append("<h2>The rule libraries in the comparison</h2><p>skope-rules grows trees of its own on the "
                     "training rows; RuleCOSI+ reads the fitted model, as parleml-mli does. A library that could "
                     "not read a model says why.</p>")
        parts.append(_html_table(libraries_table(tables["libraries"]), text_columns=["note"]))
    parts.append(f"<p class='note'>Versions: {html.escape(_ran(run))}. Rerun: <code>python explain_models.py</code> in "
                 "the benchmarks folder of github.com/parleml/parleml.</p>")
    return _page("Nine plain models, explained with parleml-mli",
                 "Models trained with LightGBM, XGBoost, CatBoost, scikit-learn, InterpretML and imodels, none of "
                 "them with ParleML, and what the interpretation library gives for each.", "".join(parts), nav=nav)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("results", help="the folder a run of explain_models.py wrote")
    parser.add_argument("--no-pages", action="store_true", help="print the tables only")
    parser.add_argument("--no-seconds", action="store_true",
                        help="leave every time out of the tables, the pages and the site's files: for a run that "
                             "shared its machine with other work")
    parser.add_argument("--site", default=None,
                        help="also write the run's numbers (mli-results.csv, mli-rules.csv, mli-rules-kept.csv), "
                             "its build and versions (mli-run.json) and the rules and segments "
                             "to quote (mli-examples.json) into this folder: the files "
                             "ParleML's site builds its page of the library from")
    args = parser.parse_args(argv)
    folder = Path(args.results)
    if not (folder / "models.csv").exists():
        raise SystemExit(f"{folder} holds no models.csv: run explain_models.py first")
    tables = {name: (pd.read_csv(folder / f"{name}.csv") if (folder / f"{name}.csv").exists() else pd.DataFrame())
              for name in ("models", "rules", "curves", "comparison", "cohorts", "archetypes", "libraries", "lists",
                           "baseline_rules", "rules_apart")}
    run = recorded(folder)
    families = [f for f in FAMILIES if f in set(tables["models"]["family"])]
    tables["models"] = tables["models"].set_index("family").loc[families].reset_index()
    if args.no_seconds:
        tables = without_seconds(tables)

    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60):
        print(models_table(tables["models"]).to_string(index=False))
        for family in families:
            if len(tables["comparison"]) and (tables["comparison"]["family"] == family).any():
                print(f"\n{FAMILIES[family].label}: precision on the test rows at equal coverage")
                print(comparison_table(tables["comparison"], family).to_string(index=False))
                print(kept_table(tables["curves"], tables["comparison"], family).to_string(index=False))
        if len(tables["libraries"]):
            print("\nThe rule libraries")
            print(libraries_table(tables["libraries"]).to_string(index=False))
    if args.site:
        for name, frame in site_tables(tables, families).items():
            frame.to_csv(Path(args.site) / name, index=False, lineterminator="\n")
            print(f"site: {Path(args.site) / name} ({len(frame)} rows)")
        (Path(args.site) / "mli-run.json").write_text(
            json.dumps({key: run.get(key) for key in ("build", "versions", "threads")}, indent=1) + "\n",
            encoding="utf-8")
        (Path(args.site) / "mli-examples.json").write_text(
            json.dumps(site_examples(tables, families), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.no_pages:
        return 0

    from plotly.offline import get_plotlyjs

    out = folder / "report"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / "plotly.min.js").write_text(get_plotlyjs(), encoding="utf-8")
    nav = "<a href='index.html'>All models</a>" + "".join(
        f"<a href='{f}.html'>{html.escape(FAMILIES[f].label.split(' (')[0])}</a>" for f in families)
    (out / "index.html").write_text(_index_page(tables, run, nav, families), encoding="utf-8")
    for family in families:
        if (folder / f"{family}.result.joblib").exists():
            (out / f"{family}.html").write_text(_family_page(family, out, tables, nav), encoding="utf-8")
    print(f"\nreport: {out / 'index.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
