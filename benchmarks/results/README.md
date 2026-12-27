# Results

A run of the benchmarks writes its results files into this folder. No results files ship in it: the tables on
parleml.com are the reports of our own runs of these comparisons, and a rerun writes its own here. The records of
our own runs of the parleml-fe comparisons are in [`../published/fe/`](../published/fe/), apart from the folder a
rerun writes into.

A run writes one file per suite and roster (`<suite>-<roster>.jsonl`, the rosters joined by `-` when a run fits
several) from `run.py`, one for the comparison of parleml-fe with TabPrep (`<suite>-fe.jsonl`) from `compare_fe.py`,
and one for the comparison of an AutoGluon preset with and without ParleML's feature engineering in front
(`<suite>-preset-<preset>.jsonl`) from `compare_preset.py`, with `-r<k>` before the suffix for a repeat of TabArena's
splits other than 0: one JSON line per fit, failures included. `python ../report.py <file>` (`python ../fe_report.py
<file>` for the second, `python ../preset_report.py <file>` for the third) recomputes every number in the report from
it. Beside each one, `<file>.constraints.txt` pins the packages the comparison's requirements reach, at the versions
the run had installed; `pip install -r ../requirements.txt -c <it>` (`../requirements-fe.txt` for the comparison of
parleml-fe with TabPrep, `../requirements-preset.txt` for the preset's) rebuilds that environment.
