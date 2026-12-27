# Published results

The records of our own runs of the parleml-fe comparisons, the ones behind the tables of parleml.com/fe, are in
[`fe/`](fe/), with a README of their own. The rest of this page is about the rules evaluation, whose results a run
of your own puts here.

## The rules evaluation

The numbers of [parleml.com/mli/rules/](https://parleml.com/mli/rules/) come from `rules_story.py`; its `files` step
writes them, one number a row, and the README one folder up says how to run it. No results of it or of the longer
`rules_tables.py` are kept in this folder. This is what a run of your own puts here, one folder per suite (`rules16`,
the sixteen tables; `rulecosi_uci`, the tables of the RuleCOSI+ article), with
`python rules_report.py results/<suite> --publish published/<suite>`:

| File | What it holds |
|---|---|
| `measures.csv.gz` | Every number: one row per table, fold, check, model family, form of the table, size of model, method and measure. The tables parleml-mli loses on are in it like the others. |
| `outcomes.csv` | What each method answered on each model, in its own words when it gave no list, and the seconds it took. |
| `models.csv` | Each trained model, the reference: its AUC, average precision and F1 on the test rows, its leaves, the test rows and the base rate. |
| `flags.csv.gz` | The test rows the first ten rules flag in each resampled run, packed; the stability figures are computed from them. |
| `run.<pass>.json` | The settings of each pass and the versions it had installed. |
| `report.txt` | The report. |
| `mli-rules-eval-<suite>.csv` | The report's tables as one row per number. |

**Check a number from such a folder.** Once `--publish` has written it, the report is built from the folder alone:

```bash
pip install pandas scipy
python rules_report.py published/rules16
```

It prints the report and writes it over `report.txt`, which does not change when the files and the report agree. With `--site <folder>` it writes the site's file again as well.

**Run it yourself.** `rules_tables.py` writes into `results/<suite>`, never here: the README one folder up gives
the whole run, command by command. A rerun trains its own models, so its numbers are near another run's and not
equal to them to the last digit on every machine.

The unit files of a run (one JSON file per model, with every rule of every list as text) and its saved models
stay in `results/<suite>`.
