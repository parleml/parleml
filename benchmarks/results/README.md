# Results

One file per suite and roster (`<suite>-<roster>.jsonl`, the rosters joined by `-` when a run fits several), written
by `run.py`, and one for the comparison of parleml-fe with TabPrep (`<suite>-fe.jsonl`), written by `compare_fe.py`,
with `-r<k>` before the suffix for a repeat of TabArena's splits other than 0: one JSON line per fit, failures
included. `python ../report.py <file>` (or `python ../fe_report.py <file>` for the second) recomputes every number in
the report from it. Beside each one, `<file>.constraints.txt` pins the packages the comparison's requirements reach,
at the versions the run had installed; `pip install -r ../requirements.txt -c <it>` (`../requirements-fe.txt` for the
comparison of parleml-fe with TabPrep) rebuilds that environment. The published
files are written from the ParleML image or a fresh environment built from the requirements.
