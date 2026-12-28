# Published results of the parleml-fe comparisons

The records of our own runs: the ones behind the tables on [parleml.com/fe](https://parleml.com/fe/). Each file is
a results file as the scripts one folder up write it, packed with gzip; the reports read a `.jsonl.gz` as they read
a `.jsonl`. A record holds a fit's score, its held-out labels and predictions, its times, how many columns the
model read, and the versions and machine that made it. Beside those labels it holds no column of any dataset. Each
dataset keeps its own licence, which its entry in the suite file names: `miami_housing`, `imdb_genre_prediction` and
`product_sentiment_machine_hack` are for non-commercial use.

| On parleml.com/fe | File | Made by |
|---|---|---|
| Table 1 (model by model), Figures 1 to 3, the table by split, Table 3 (what it costs) | `tabarena24-fe.jsonl.gz`: 24 TabArena tables, seven families, three folds, 1,728 fits | `compare_fe.py` |
| Text tables: every model family, and LightGBM table by table | `text6-fe.jsonl.gz`: five tables with free text and hand-typed columns, one of them read two ways (`employee_salaries` and `employee_salaries_words` are the same rows and folds with other columns declared), seven families, three folds, 432 fits | `compare_fe.py` |
| Business fields | `business2-fe.jsonl.gz`: two tables, seven families, three folds | `compare_fe.py --suite suites/business2.json` |
| In front of a tabular foundation model | `foundation-screen.jsonl.gz`: TabPFN-3 on fold 0 of the 22 entries of `suites/all36.json` with fewer than 10,000 rows, on its own columns and on parleml-fe's columns one kind at a time (parleml-fe fitted for the `lightgbm` family, every declared column kept and its final check off) | `fe_screen.py` |
| Table 2 and Figure 4 (in front of AutoGluon's Best quality preset) | `best-quality/`: each table's two fit records and `fe-preset-results.csv`, the eight lines | `preset_hour_check.py`, `preset_hour_table.py` |

The TabArena and text files are the records of one run over `suites/all36.json`, split by kind of table. The run
covered 30 of the set's 37 entries: every table of fewer than 10,000 rows and, to limit machine time, of the larger
ones only those of `tabarena24`. The seven other larger tables were not fitted in it: `drug_directory`,
`fake_job_postings`, `womens_clothing_reviews`, `data_scientist_salary`, `house_sales`, `Food_Delivery_Time`, and
`phiusiil_phishing_url`, which was measured in a separate run (`business2-fe.jsonl.gz`).

## How the runs were made

| File | Machine | CPUs a fit | parleml-fe |
|---|---|---|---|
| `tabarena24-fe.jsonl.gz` | 20 CPUs, 64 GB, Windows | 1 (935 fits), 4 (771) or 12 (22) | 0.9.1 with the stamp of its code (`parleml_fe_code`): the build of 13 December 2026, shortly before release 0.9.2 |
| `tabarena24-fe-lightgbm-alone.jsonl.gz` | 24 CPUs, 31 GB, Windows | 4 | 0.9.2 from PyPI, with its own stamp |
| `text6-fe.jsonl.gz` | the same as the first | 1 (384 fits), 4 (18) or 12 (30) | the same as the first |
| `foundation-screen.jsonl.gz` | the same, with a GPU | 4 | the same |
| `business2-fe.jsonl.gz` | 8 CPUs, 16 GB, Windows | 3 | 0.9.2, with its own stamp |

- **Fits side by side.** On the first machine several fits ran at a time, so their seconds are not those of a fit
  alone. The three arms of a table, fold and family had the same number of CPUs in 498 of the 504 cases of the
  TabArena file and in all of the text file.
- **LightGBM timed again, alone.** `tabarena24-fe-lightgbm-alone.jsonl.gz` holds LightGBM's 432 fits of the TabArena
  file made again on 27 and 28 December 2026, one fit at a time with nothing else on the machine and 4 CPUs a fit.
  Every one of the 432 scores is the same as in the first file. The medians from the training rows to the test
  predictions: 1.6 seconds on the raw columns, 52 with TabPrep and 73 with parleml-fe (27, 543 and 1,020 in the
  first file, side by side). parleml.com/fe shows these seconds in its LightGBM rows and the first file's in the
  others; every other number of the page comes from the first file.
- **One fit on a second machine.** One fit of the 1,728 was made on the second machine of the table: AutoGluon's linear
  model on the raw columns of `hazelnut-spread-contaminant-detection`, fold 2, an arm that runs no parleml-fe. Its
  record names the library installed there, 0.9.2. The report says so and takes the file with `--several-machines`.
- **One fit made again.** `business2-fe.jsonl.gz` has 145 lines for its 144 fits: a fit of CatBoost with TabPrep on
  `claims_synthetic` failed with a `RuntimeError` and was made again, and the failed record is kept.
- **Fits at the time limit.** Eleven of the 216 CatBoost fits of the TabArena file ended between 13,506 and 13,616
  seconds, at AutoGluon's limit for a model under the 14,400 seconds: 8 of TabPrep's, 2 on the raw columns and 1 of
  parleml-fe's. Two of TabPrep's on `midwest_survey` did too. No fit of another family took more than 8,716
  seconds.
- **Fields the scripts here do not write.** The program that shared the machine among the fits added four fields
  to a record: `fit_cpus` (the CPUs the fit had, when not the run's `cpus`), `kit_workers` (the most fits running
  at once, when more than one), and `cpu_s` and `cpu_kernel_s` (the processor seconds of the fit's process, and the
  part of them spent in the operating system). The reports do not read them.
- **TabPFN-3.** `foundation-screen.jsonl.gz` holds the model's scores and predictions, not the model, whose weights
  have their own licence (the section on the TabPFN reference one folder up).

## Check a number without the run

From the folder one up, with the reports' own requirements installed (`pip install -r requirements-fe.txt`):

```bash
# Table 1, Figures 1 to 3, the table by split and Table 3 (about an hour: the intervals resample every table)
python fe_report.py published/fe/tabarena24-fe.jsonl.gz --several-machines \
    --csv fe-results.csv --csv-datasets fe-results-datasets.csv --csv-splits fe-results-splits.csv

# The text tables: every model family (--once leaves the second reading of the county employees' table out, so each
# table weighs once in the averages), then LightGBM table by table, both readings shown
python fe_report.py published/fe/text6-fe.jsonl.gz --once suites/all36.json --csv fe-text-families.csv
python fe_text_table.py published/fe/text6-fe.jsonl.gz --family lightgbm --out fe-text-results.csv \
    --tables imdb_genre_prediction,titanic,midwest_survey,product_sentiment_machine_hack,employee_salaries,employee_salaries_words

# The business fields
python fe_report.py published/fe/business2-fe.jsonl.gz --csv-datasets fe-business-results.csv

# The foundation model: its own columns against its columns with the content attributes
python fe_screen_table.py published/fe/foundation-screen.jsonl.gz --arm screen-content --out fe-foundation-results.csv
```

Each command prints its report and writes the file the page's table is drawn from, digit for digit.

**The Best quality check.** `best-quality/fe-preset-results.csv` is the page's Table 2: one line per table, as
`preset_hour_table.py` wrote it from the two fitted ensembles of that table. A line needs those ensembles, to
predict the test rows and to time them, and they are several GB a table, so they are not here: what is here is each
fit's record (`best-quality/<table>/alone.json` and `parleml_fe.json`: the fit's times, every model it trained with
its validation and test score, and the blend's weights). The figures of the page's "Where the result stays level"
come from those records alone. The two fits of a table did not train for the same time: AutoGluon alone had 3,600
seconds, and with parleml-fe in front it had 5,400, after 235 to 3,995 seconds of planning the columns (`train_s_alone`,
`train_s_parleml` and `planning_s` in the file).

```bash
python preset_hour_models.py published/fe/best-quality --out fe-preset-models.csv \
    --tables maternal_health_risk=maternal_health_risk,qsar-biodeg=qsar-biodeg,airfoil_self_noise=airfoil_self_noise,hazelnut-spread-contaminant-detection=hazelnut-spread-contaminant-detection,wine_quality=wine_quality,NATICUSdroid=NATICUSdroid,jm1=jm1,houses=houses
```

## Run it yourself

The README one folder up gives each run, command by command; `--datasets` fits the tables you name, and a run of
`suites/all36.json` needs its two Kaggle files in place or `--skip-unfetched`. A rerun trains its own models on its own machine,
with the library as released, so its numbers are near these and not equal to them to the last digit.
