# Benchmarks

ParleML builds on several open-source engines, and for classification and regression AutoGluon is the central
one. These benchmarks fit the same model families with plain AutoGluon and with ParleML, on the same public
datasets, folds, seed, CPUs and time budget, and score both on the same held-out rows. Every fit is recorded,
wins, ties and losses alike, and anyone can rerun them.

The code is short and uses only what you can install: ParleML's packages from PyPI (0.9.0 or a later 0.9 release;
the parleml-mli runs need parleml-mli 0.9.2 or a later 0.9 release, and say so when an earlier one is installed),
AutoGluon, and the datasets from public sources, most of them from the TabArena maintainers' own mirror (each suite
file names where its tables come from). A table can declare a column's domain (an e-mail
address, a postal code ...); a `parleml-fe` release whose `Columns` has no role for that domain gets the column as
a category, as every release before the domain roles did, and the fit's record names it (`domains_as_categories`). The comparison of the products needs ParleML's engine,
`parleml-ml4`, which brings `parleml-fe` with it (`requirements.txt`); the comparison of the feature engineering needs
`parleml-fe` alone and never imports the engine (`requirements-fe.txt`); the comparison of an AutoGluon preset needs
the engine and AutoGluon with every model of its presets (`requirements-preset.txt`).

There are three comparisons, each with its own table:

- **ParleML against AutoGluon** (`run.py`, [below](#what-is-compared)) compares the products as each ships a model
  family: ParleML's Default template against plain AutoGluon and against AutoGluon with its TabPrep feature
  engineering. One run of the `ensemble` roster gives both the comparison of what each arm ships (the weighted
  ensemble of its models) and each family's own comparison. On LightGBM the products also train with different
  settings, and the section says how.
- **parleml-fe against TabPrep** (`compare_fe.py`, [below](#parleml-fe-against-tabprep)) measures feature engineering
  alone: ParleML's feature-engineering library, `parleml-fe`, against AutoGluon's TabPrep, each feeding the same stock
  model at the same settings, on LightGBM, XGBoost, CatBoost, random forest, extra trees, the linear model and the
  neural net. On LightGBM the comparison runs a second time with the tuned settings of AutoGluon's Prep LightGBM,
  where the TabPrep row is the Prep LightGBM exactly as AutoGluon ships it. On request, TabPFN-3 runs beside them
  (it needs a GPU): on the raw columns as a reference for perspective, and reading `parleml-fe`'s attributes for a
  foundation model, set against its raw columns.
- **An AutoGluon preset with ParleML's feature engineering in front** (`compare_preset.py`,
  [below](#an-autogluon-preset-with-parlemls-feature-engineering-in-front)) compares two systems as they ship:
  AutoGluon's Best quality preset run alone, and ParleML's AutoGluon template on the same preset, which puts
  ParleML's feature engineering in front of the preset's models of the families it has feature engineering for.

A fourth script is no comparison of products. `explain_models.py`
([below](#parleml-mli-on-models-trained-without-parleml)) trains nine plain models with LightGBM, XGBoost, CatBoost,
scikit-learn, InterpretML and imodels on one public table, takes each through ParleML's interpretation library,
`parleml-mli`, and records what the library gives for it and how long it takes; then it compares the library's
rules with three common ways to get rules, at equal coverage on held-out rows that chose none of them. It needs `parleml-mli` alone
(`requirements-mli.txt`), which installs no modelling engine.

A fifth script measures the library's rules by themselves. `rules_tables.py`
([below](#parleml-mlis-rules-on-sixteen-tables-beside-the-free-rule-libraries)) takes sixteen public tables,
trains plain LightGBM, XGBoost and CatBoost models on each, and reads parleml-mli's three rule lists beside seven
free rule libraries, shallow trees and RuleFit: how much there is to read, what it tells about the class, how
different the rules are from one another, and whether they hold on rows they were not found on. The rules page of
parleml.com is built from a shorter run, `rules_side_by_side.py`
([below](#rules-side-by-side-how-clean-and-how-close-to-the-model)).

A sixth script measures the library's archetypes. `archetype_tables.py`
([below](#parleml-mlis-archetypes-on-the-same-sixteen-tables)) trains a plain LightGBM model on each of the same
sixteen tables and reads the archetypes of the less frequent class two ways, both from the library: its default
grouping, and the dense-core grouping it also offers by name.

**Requirements:** Python 3.11 to 3.13 on Linux or Windows (x86-64) or on a Mac with Apple silicon: the platforms
ParleML's packages are built for. On a Mac, LightGBM needs `brew install libomp`, and the comparisons have not been
run on one yet. Elsewhere (an Intel Mac, or another Python), `pip install` finds no `parleml-ml4`; run inside the
ParleML image instead ([below](#run-it)). The image is `linux/amd64`, so on Apple silicon it runs emulated and its fit times are not
comparable with a native run's.

## What is compared

| Arm | What runs |
| --- | --- |
| `autogluon` | AutoGluon's `TabularPredictor`, with the roster's models at AutoGluon's defaults |
| `autogluon-prep` | The same models reading AutoGluon's TabPrep attributes, the strongest feature engineering AutoGluon ships (in its `extreme_quality` portfolio). For LightGBM it is AutoGluon's own Prep LightGBM, settings included. Every other family keeps AutoGluon's default settings and runs the same TabPrep generators inside the model, with the same draws: XGBoost and the forests as the Prep LightGBM does (the raw categories leave once TabPrep has encoded them), CatBoost, the linear model and the neural net with the raw categories kept, since they read categories themselves. |
| `parleml` | ParleML as a user gets it: the Default template, which trains one model per family with feature engineering on, on the roster's models. Apart from the roster, only the engine settings held equal below change. |

The Default template is what ParleML starts from. Before training, ParleML's feature engineering plans which
attributes each family's model reads, and the template then trains one model per family, as the other arms train one.
The record of each fit says which models shipped, and the report lists any ParleML fit that shipped two models of one
family (a blend against a single model is not a comparison model against model).

So the arms compare model against model: on a one-family roster the same family reads the datasets' own columns
(`autogluon`), TabPrep's attributes (`autogluon-prep`) or ParleML's (`parleml`). Each arm ships one model per family,
trained as the same bag of folds, and whatever combines models on top is the same in every arm: AutoGluon's weighted
ensemble (over one model a no-op), shipped as AutoGluon builds it.

**What differs between the arms, family by family.** CatBoost, XGBoost, the forests, the linear model and the neural
net train at the family's default settings in all three arms, so on those rosters the arms differ only by the
attributes the models read. LightGBM differs in its settings too. ParleML's LightGBM trains with the settings of
AutoGluon's Prep LightGBM (few leaves, a small learning rate, extra trees, a seed varied across the folds), and so does
the `autogluon-prep` arm's LightGBM, while the `autogluon` arm trains AutoGluon's default LightGBM. On the `lightgbm`
roster (and for the LightGBM of the `ensemble` roster), ParleML against `autogluon` therefore compares the two
products as each ships its LightGBM, settings and attributes together; ParleML against `autogluon-prep` holds the
settings equal, so only the attributes differ. The Prep LightGBM is the only model of the `autogluon-prep` arm in
TabPrep's own configuration: its other families are TabPrep's generators at AutoGluon's default settings, an
arrangement AutoGluon does not ship.

The rosters:

| Roster | Models |
| --- | --- |
| `lightgbm` | LightGBM |
| `catboost` | CatBoost |
| `xgboost` | XGBoost |
| `random_forest` | random forest |
| `extra_trees` | extra trees |
| `linear` | AutoGluon's linear model |
| `neural_net` | AutoGluon's neural net (PyTorch) |
| `ensemble` | LightGBM, CatBoost, XGBoost, random forest, extra trees and the linear model |

The default comparison runs the `ensemble` roster. Every fit records, beside what the arm ships, each trained
model's own held-out score and predictions, so the one run gives two kinds of table (see
[Reading the report](#reading-the-report)): the arms' weighted ensembles, and each family's model on its own,
LightGBM against TabPrep's Prep LightGBM among them. A one-family roster (`--roster catboost`) trains that family
alone, its ensemble being its one model.

**Held equal:** the training rows, one bag set of 5 folds drawn with the same seed, each fold model trained on four
fifths of the rows (AutoGluon's forests by default fit one forest on every row and read its out-of-bag predictions;
here, as in ParleML, they bag like every other model), the target as given (ParleML's Default template may train
its models on a transformed regression target; AutoGluon never does), no stack layer, no refit on
all rows, no post-fit calibration (so the arms differ by what they do with the data, not by how their probabilities
are rescaled afterwards), the weighted ensemble shipped as AutoGluon builds it, every class kept however few rows it
has, the model seed (the Prep LightGBM's feature generators included), the CPU count, no GPU (every arm trains on the
CPU, even on a machine with a GPU), the libraries every model trains with, and a four-hour budget per fit.
The Default template differs on five of these (it calibrates, may
stack, ships its best single model unless the ensemble beats it by 0.5% out of fold, may transform a regression target,
and has no time limit), and AutoGluon on two (it drops a class with fewer than 10 rows, and its forests fit one
forest on every row); here they are set as above. What still differs is what the section above lists: the attributes
the models read, and on LightGBM the settings. ParleML's planning runs before the fit and, as in the product, comes
out of the same time limit; its time is in ParleML's fit time.

**Not equal, by design:** ParleML's feature engineering plans before training, so ParleML takes longer. The report shows every arm's fit time and how many times
longer ParleML took, and every arm's prediction time and the columns its models read beside it.

## The datasets

`suites/tabarena24.json`: 24 datasets of TabArena ([Erickson et al., 2025](https://arxiv.org/abs/2506.16791)), from
748 to 30,000 rows: 15 binary, 3 multiclass and 6 regression tasks, numeric and categorical. They are the TabArena
datasets on the maintainers' mirror of at most 35,000 rows and at most 100 columns that none of our earlier suites
had used: the list was fixed by that rule before any run, and no table was swapped afterwards. Each runs on TabArena's
own splits (repeat 0, folds 0 to 2), with TabArena's metric: ROC AUC (binary), log-loss (multiclass) and RMSE
(regression). The files come from the TabArena maintainers'
[Hugging Face mirror](https://huggingface.co/datasets/TabArena/BeyondArena) at a pinned revision, and all four of
each dataset's files (the table, the task, the splits and the column types) are checked by sha256. A download that
fails is tried three times; a run that still cannot download stops and resumes where it stopped when rerun.

`suites/roles5.json`: 5 public tables with the columns TabArena's tables do not have: messy strings (a job title,
a drug name, a free-typed answer), structured codes (a ticket, a cabin, a drug code), token lists (a drug's classes),
a URL, free text (a passenger's name, a page title) and dates written as text. From 1,309 to 30,000 rows (larger
tables are subsampled with a seed): 2 binary, 2 multiclass and 1 regression task. Each entry of the suite names its source,
its licence, its files with their sha256, its target and metric, and its **roles**: what each such column is. ParleML
is told the roles, as a user who declares them in the Columns tab; both AutoGluon arms get the same columns as
strings and apply AutoGluon's own type inference (its text n-grams on prose). Each table is split into three shuffled
folds drawn with seed 0, stratified on a class label. One table is in the suite twice:
`employee_salaries_words` is the county employees with the job title and the division declared as lists of
words, where `employee_salaries` declares them as messy strings.

```bash
python run.py --suite suites/roles5.json --roster lightgbm
python report.py results/roles5-lightgbm.jsonl
```

On the `lightgbm` roster the `autogluon-prep` arm is AutoGluon's Prep LightGBM and ParleML's LightGBM trains with the
same settings, so between those two arms only the preparation of the columns differs.

`suites/text5.json`: 5 tables with free text that you fetch yourself, under each source's own terms. From 1,000 to
23,486 rows: 2 binary, 2 multiclass and 1 regression task, with a job posting's four texts, product and clothing
reviews, a film's description and its actors, a job's description and its skills.

- **Two come from Kaggle** (job postings, clothing reviews; CC0). Kaggle gives a file to an account, so the harness
  does not download it. The run stops and names the dataset's page and a folder; download the file from that page
  (extract it if it arrives as a zip), put it in that folder, and run again.
- **Three come from the AutoGluon multimodal text benchmark's public bucket** and are downloaded like any other
  table. Those copies are released for non-commercial use, and their original sources state no licence of their
  own; the film table's rows were collected from IMDb, whose conditions of use apply to them.

Each entry states its `licence` as we read it and its `terms`, which the harness prints before the table is first
read. Whether your use fits them is yours to decide. The numbers ParleML publishes come from public tables,
each read under its source's own terms. A table whose licence allows non-commercial use only says so in its entry
(`"use": "non-commercial"`: `miami_housing` and these three), and every headline of a report is given twice, over all
tables and over the tables for any use.

```bash
python role_tables.py suites/text5.json fake_job_postings    # where its file belongs, and whether it is there
python run.py --suite suites/text5.json --roster lightgbm
python report.py results/text5-lightgbm.jsonl
```

`suites/coords5.json`: 5 public tables whose rows carry a place as a latitude and a longitude: house prices in
California, Miami and King County, used-car listings in Italy, and food deliveries in India (two places a row: the
restaurant and the address). From 1,538 to 45,451 rows, all regression tasks scored by RMSE. No column has a declared
role: both tools read the coordinates as two plain numbers.

- **The rule.** Every table of the TabArena mirror (BeyondArena, 142 tables at the pinned revision) that has a
  latitude column and a longitude column by name and that its curators split at random, and the King County house
  sales as OpenML serves them (42731, CC0). The mirror's two other tables with such a pair are split by time and are
  left out.
- **The splits.** The four tables of the mirror run on TabArena's own splits. Three of them are also in
  `tabarena24`, with the same files, rows and folds, so a fit on one is the same fit in both suites. The King County
  table is split into three shuffled folds drawn with seed 0.
- **What was in view.** `houses` and `miami_housing` were in view while parleml-fe's neighbour averages were
  designed. The other three tables were not, and the list was fixed by the rule before any result on them was read.
- **Licences.** `miami_housing` is CC BY-NC-SA (non-commercial); each entry's `licence` names its own.

```bash
python run.py --suite suites/coords5.json --roster lightgbm
python compare_fe.py --suite suites/coords5.json --families lightgbm
python fe_report.py results/coords5-fe.jsonl
```

`suites/business2.json`: 2 tables with business fields, each declared as its column domain (an e-mail address, a
phone number, postal codes, an IP address, a user agent, a web address). Both are binary tasks, one scored by ROC AUC
and one by log-loss, split into three shuffled folds drawn with seed 0, stratified on the label. A street address is
a domain of the ParleML app: parleml-fe has no role for it and reads such a column as a plain category.

- **`claims_synthetic` is synthetic.** It is generated by this harness's own code (`synthetic_tables.py`, 20,000
  rows, seed 0): no row comes from real data, and nothing is downloaded. Its label, whether an insurance claim was
  referred for investigation (7.5% of the rows), is drawn from effects the code states: some in the ordinary columns
  (the amount, the policy's age, earlier claims), some in what a parser of a business field can read out of it (a
  disposable or mistyped e-mail domain, a phone number that is not valid or is abroad, a PO box, a claim made from
  another area than the policy's, an address block of the IP, a scripted client). The whole e-mail address, phone
  number and street address are close to one per row: they name a row and say nothing of its label. The table shows
  that mechanism; its numbers say nothing of accuracy on real data. The suite pins the digest of the generated table,
  and the harness checks it before a fit.
- **`phiusiil_phishing_url` is real**: web pages and whether each is legitimate (UCI 967, CC BY 4.0), 30,000 rows drawn
  with seed 0, only the web address, the page's title and the label kept. Its business field is the web address; the
  title is a text beside it. It is also a table of `roles5`: the same file, rows and folds. Its scores are near the
  ceiling, so it is read by its log-loss.

```bash
python synthetic_tables.py claims --rows 20000 --seed 0 --out claims.csv   # the synthetic table, to read it
python compare_fe.py --suite suites/business2.json --families lightgbm
python fe_report.py results/business2-fe.jsonl
```

`business2` is not part of the set of suites below (`all36`).

`roles5`, `text5` and `business2` also run in the comparison of the library with TabPrep
([below](#parleml-fe-against-tabprep)), where parleml-fe is told the roles as
`Columns(text=..., tokens=..., codes=..., messy=..., email=..., postal_code=...)`:

```bash
python compare_fe.py --suite suites/roles5.json --families lightgbm
python compare_fe.py --suite suites/text5.json --families lightgbm
python fe_report.py results/text5-fe.jsonl
```

A declared domain is given to the library by its own name of it (`zip` as `postal_code`, `useragent` as
`user_agent`, `creditcard` as `card`); a column of a kind the library does not read is a plain category for it.

`suites/all36.json`: the four suites above as one run, so one command covers every kind of table and one report
reads them: 36 tables. It is a set of suites, not a list of its own: it names `tabarena24`, `roles5`, `text5` and
`coords5`, and each table is read exactly as its own suite reads it, with that suite's splits, metric and declared
roles.

- **Each table once.** The three tables `coords5` shares with `tabarena24` are fitted once and read by both groups.
  `roles5`'s two readings of the county employees table are two fits, as in `roles5`.
- **The groups stay apart in the report.** With `--groups`, a report opens with one row per suite (its tables alone)
  and a last row over all tables, each counted once. A feature that helps one kind of table shows in that kind's
  row, and the other rows show whether anything else moved. `fe_report.py --once suites/all36.json` leaves a second
  reading of a table out of every table and file it writes.
- **The files you fetch yourself.** Two tables of `text5` are yours to download. The run checks for them before any
  fit and names what is missing; `--skip-unfetched` runs without those tables.
- **What each suite says holds here too:** its selection rule, the tables that were in view while a feature was
  designed (`coords5`), and each table's licence and terms.

```bash
python compare_fe.py --suite suites/all36.json --families lightgbm
python fe_report.py results/all36-fe.jsonl --groups suites/all36.json
python run.py --suite suites/all36.json --roster lightgbm
python report.py results/all36-lightgbm.jsonl --groups suites/all36.json
```

The comparison of an AutoGluon preset ([below](#an-autogluon-preset-with-parlemls-feature-engineering-in-front))
reads tables of the TabArena mirror only, so it runs on `tabarena24`, not on the set.

**Data licences:** each dataset keeps its own licence, the one its source (OpenML or the original publisher) gives it;
the [dataset card](https://huggingface.co/datasets/TabArena/BeyondArena), each dataset's OpenML page and each
entry's `licence` (with the date we read it) and `origin` name it; the 29 tables of `rulecosi_uci.json` are named by
their OpenML ids, and each one's OpenML page states its licence. The
harness downloads the files to your machine and never redistributes them. A results file holds, beside the scores, the held-out rows' labels and the predictions for
them, and no other column of a dataset.

## Run it

```bash
git clone https://github.com/parleml/parleml && cd parleml/benchmarks
pip install -r requirements.txt
python run.py --suite suites/tabarena24.json --roster ensemble
python report.py results/tabarena24-ensemble.jsonl
```

The defaults are that comparison: `suites/tabarena24.json`, the `ensemble` roster, folds 0 to 2, seed 0,
every CPU and 14,400 seconds per fit, on repeat 0 of TabArena's splits. `--roster catboost` (or any roster of the
table above) trains one family alone, into its own results file (`results/tabarena24-catboost.jsonl`), and
`--roster lightgbm,catboost` both, every arm on each, into one (`results/tabarena24-lightgbm-catboost.jsonl`).
`--folds 0` runs one fold, `--datasets heloc,splice` a few datasets, `--arms autogluon,parleml` some arms. `--repeat 1`
runs another repeat of the splits (10 for the smaller tables, 3 for the rest) into its own file
(`results/tabarena24-ensemble-r1.jsonl`); the report reads several repeats together, each split once, and never
scores one arm's predictions against another split's rows. A relaunch skips the fits already recorded, failed ones
included: a failure stays a loss unless you pass `--retry-failed`, and the report lists every fit made again. A fit
that runs out of disk or memory is not a failure of its arm: nothing is recorded for it, the run stops and says so,
and the same command fits it again once there is room. A run
with other settings, versions, ParleML build or machine goes into its own results file (`--out`): a relaunch into a
file that holds another run is refused before any fit, and so is a second run on a file another run is writing.
Every argument is checked before anything is written.

Each fit trains in `.fits/` and its models are removed once scored; `--keep-models <folder>` moves them into that
folder instead, one folder per fit (`<dataset>-fold<k>-<roster>-<arm>`), to inspect a fit afterwards. A parleml-fe
arm's kept models predict only in the process that fitted them, since their parleml-fe was fitted ahead in it. A failed fit's record keeps the exception's type
and the harness line it failed on; its message and full trace stay in `.fits/<results file>/<fit>.log`, which is never
published. The first record of a results file writes the packages the requirements reach, at their versions, beside
it (`<results>.constraints.txt`), so `pip install -r requirements.txt -c results/tabarena24-ensemble.constraints.txt`
rebuilds its environment; a relaunch in an environment that differs from it is refused. To run inside the ParleML
image, pinned by its digest:

```bash
./run_in_image.sh ghcr.io/parleml/parleml:<version> --suite suites/tabarena24.json --roster ensemble
./run_in_image.sh ghcr.io/parleml/parleml:<version> compare_fe.py
./run_in_image.sh ghcr.io/parleml/parleml:<version> compare_preset.py --datasets maternal_health_risk --cpus 8
```

The second argument may name the script (`run.py`, the default, `compare_fe.py` or `compare_preset.py`); a `--cpus`
argument also limits the container to that many CPUs. The reports (`report.py`, `fe_report.py`, `preset_report.py`)
fit nothing: run them where the results files are. The image holds AutoGluon's preset models, but not every optional
package `requirements-preset.txt` installs: without Ray, AutoGluon fits a bag's fold models one after another there,
so a preset's fit in the image is a run of its own, into its own results file.

The AutoGluon arms need no ParleML at all. To run them where no ParleML code is installed, give them an environment
of their own and run ParleML's arm in another, on the first one's libraries, each into its own results file, then
report both together:

In the first environment:

```bash
pip install -r requirements-autogluon.txt
python run.py --arms autogluon,autogluon-prep --out results/tabarena24-ensemble-autogluon.jsonl
```

In the second, on the first one's libraries:

```bash
pip install -r requirements.txt -c results/tabarena24-ensemble-autogluon.constraints.txt
python run.py --arms parleml --out results/tabarena24-ensemble-parleml.jsonl
```

Then, in either:

```bash
python report.py results/tabarena24-ensemble-autogluon.jsonl results/tabarena24-ensemble-parleml.jsonl
```

AutoGluon then trains exactly as it ships: on the datasets' own columns, with its own feature generators. None of
ParleML's columns reach it. The report refuses records whose arms trained with different versions of AutoGluon,
LightGBM, XGBoost, CatBoost, PyTorch, numpy, pandas or scikit-learn, settings or machine, naming what differs. Both
requirements files install PyTorch (AutoGluon's neural net needs it, and AutoGluon alone does not install it), so the
two environments hold the same libraries.

`pip install -r requirements-dev.txt` and `python -m pytest test_harness.py test_preset.py` check the harness itself
in about five minutes on a laptop. No dataset of a suite is fitted: the tests fit parleml-fe and AutoGluon's linear
model and neural net on a few made-up rows, and run the reports, their resampling included, on made-up records. They
never fit TabPFN: its arms are checked up to the models handed to AutoGluon, and its `parleml-fe` arm runs once end to
end on a few made-up rows with a small LightGBM in TabPFN's place, refitted on all training rows as TabPFN is. The checks of the parleml-mli runs and of
the rule libraries run in those runs' environments (`requirements-dev.txt` gives the commands); a check whose library
is not installed is skipped, and `python -m pytest -rs` names each skip. `ruff check .` lints it with the settings in
`pyproject.toml`.

## parleml-fe against TabPrep

`compare_fe.py` puts ParleML's feature-engineering library, `parleml-fe`, against AutoGluon's TabPrep, each feeding
the same stock model. TabPrep is the strongest feature engineering AutoGluon ships (its Prep LightGBM is in
AutoGluon's `extreme_quality` portfolio). It needs `parleml-fe`, AutoGluon, PyTorch (for AutoGluon's neural net) and
three small packages, nothing else of ParleML: no line of its path imports ParleML's engine (`parleml-ml4`) or looks
it up.

**The tables in view while parleml-fe's defaults were chosen.** parleml-fe's default settings were chosen with the
tables of `tabarena24`, and some of `roles5` and `text5`, in view, on the folds this comparison runs: its results on
these tables are not results on tables new to it. `house_sales` and `Food_Delivery_Time` of `coords5` were
not in view; its `Another-Dataset-on-used-Fiat-500` is a table of `tabarena24` too, so it was.

The model families, by their names in `--families` (the names `parleml-fe` gives them too):

| Family | Model |
| --- | --- |
| `lightgbm` | LightGBM |
| `xgboost` | XGBoost |
| `catboost` | CatBoost |
| `random_forest` | random forest |
| `extra_trees` | extra trees |
| `linear` | AutoGluon's linear model |
| `neural_net` | AutoGluon's neural net (PyTorch) |

**A reference: TabPFN-3.** `--families tabpfn` adds a tabular foundation model beside the families: TabPFN-3, fitted
through AutoGluon's own model of it (`hyperparameters={"TABPFN-3": {}}`) at AutoGluon's defaults. It is the newest
TabPFN that AutoGluon 1.6.3 ships a model of. It runs only when named, never by default, with two arms:

| Arm | Row in the report | What runs |
| --- | --- | --- |
| `autogluon` | TabPFN-3 on raw columns | the model on the dataset's own columns: a reference for perspective beside the families |
| `parleml-fe` | parleml-fe, same TabPFN-3 | the same model reading the attributes of `parleml_fe.FeatureEngineer(folds=<the 5 bag folds>, task=..., family="foundation")`, fitted once ahead of AutoGluon at parleml-fe's default settings, as for the families (`fe_stage.py`) |

`family="foundation"` is parleml-fe's family for a tabular foundation model: the declared columns as they are, with
the content of the text, date, code, domain and messy columns, and nothing else. On a table without such a column
parleml-fe builds nothing for it, and its output would be the table's own columns, which the `autogluon` arm already
reads: there the `parleml-fe` arm is recorded as skipped, with the reason, and no model is fitted for it (parleml-fe
itself is). So the arm says something on tables with typed columns, such as those of `roles5`, `text5` and
`business2`. There is no TabPrep arm for a foundation model: TabPrep is built for tree models. Without `--arms` both
arms run; `--arms autogluon` runs the reference alone, as a file written before the `parleml-fe` arm existed holds it.
What AutoGluon 1.6.3's model states:

- **What it needs:** a GPU (the model asks for one at least) and AutoGluon's `tabpfn` extra,
  `pip install "autogluon.tabular[tabpfn]==1.6.3"`, which installs `tabpfn>=8.0,<8.3` (the model says it "Requires
  `tabpfn>=8.0` for the v3 checkpoints"). The run checks both before any fit and stops on a machine without a GPU.
  The `parleml-fe` arm needs `parleml-fe` 0.9.2 or a later 0.9 release, the first with the `foundation` family; the
  run checks it before any fit and stops with an earlier one, naming the release it needs.
- **Its limits:** 500,000 training rows (`ag.max_rows`), no limit on columns (`ag.max_features` unset) and 160
  classes (`ag.max_classes`); binary, multiclass and regression targets. A table beyond a limit is recorded as
  skipped in both arms, with the reason (its count against the limit), and is not fitted; a relaunch does not try it
  again.
- **Its licence:** AutoGluon marks it as a non-commercial model. Its list of models says "Commercial use requires a
  license from Prior Labs" (https://docs.priorlabs.ai/models#tabpfn-model-license), and the model logs at fit time
  that its use for commercial tasks is not permitted without the authors' permission.

Everything held equal below holds for it too, but the GPU: it trains with AutoGluon's own GPU setting (`num_gpus`
left at `"auto"`), and as AutoGluon ships it, its bag fits the 5 folds and then one model on all training rows
(the model's own `refit_folds`), in both arms. In the `parleml-fe` arm each of the 5 fold models reads its own fold's
attributes, as for the families, and the model on all training rows reads the training rows' attributes as
parleml-fe's fit on all of them made them, and the test rows transformed by that fit. Its times come from its own
machine and are not comparable with the families'; its two arms' times are comparable with each other.

For every split and each family, the script makes three fits at AutoGluon's default hyperparameters, which differ
only by what the model reads (for the linear model and the neural net, also by who prepares those columns for the
model: below). On LightGBM it makes the same three again with the Prep LightGBM's own tuned settings.
All are scored on the same held-out rows:

| Arm | Row in the table | What runs |
| --- | --- | --- |
| `autogluon` | Raw columns | the stock model on the dataset's own columns: the reference |
| `autogluon-prep` | TabPrep FE, same LightGBM (XGBoost, ...) | the stock model with TabPrep's feature generators inside it (`arms.with_tabprep`), with the draws of AutoGluon's Prep LightGBM but none of that model's tuned settings. LightGBM, XGBoost and the forests drop the raw categories once TabPrep has encoded them, as the Prep LightGBM does; CatBoost, the linear model and the neural net keep them, since they read categories themselves |
| `parleml-fe` | parleml-fe | the stock model reading the attributes of `parleml_fe.FeatureEngineer(folds=<the 5 bag folds>, task=..., family=...)`, fitted once ahead of AutoGluon at parleml-fe's default settings (`fe_stage.py`), `family` naming the stock model the arm trains. The linear model and the neural net read parleml-fe's output as it is (below) |
| `autogluon-prep-lightgbm-raw` | Prep LightGBM settings on raw columns (LightGBM only) | the Prep LightGBM's tuned settings (few leaves, a small learning rate, extra trees, L1 and L2 penalties, a seed varied across the folds; `arms.prep_lightgbm_settings`) on the dataset's own columns |
| `autogluon-prep-lightgbm` | AutoGluon Prep LightGBM as shipped (LightGBM only) | AutoGluon's Prep LightGBM exactly as AutoGluon ships it: TabPrep's generators with those settings, read from AutoGluon's portfolio (`arms.prep_lightgbm`) |
| `parleml-fe-prep-lightgbm` | parleml-fe with Prep LightGBM settings (LightGBM only) | those settings reading parleml-fe's attributes in place of TabPrep's generators; parleml-fe is told the model by its family name, `family="lightgbm_extra_trees"` (a regularized LightGBM) |

**TabPrep inside the model, parleml-fe before it.** TabPrep runs as AutoGluon ships it, as the model's own feature
generators (AutoGluon's `ag.model_specific_feature_generator_kwargs`), which AutoGluon fits again in each of the 5 bag
fold models: a fold model fits them on its training rows (the four folds it trains on) and their labels, and only
applies them to its held-out fold, the rows its early stopping reads, and to the test rows. parleml-fe comes before
the model, as a user runs it: one `parleml_fe.FeatureEngineer` is fitted on the training rows ahead of AutoGluon,
with the dataset's own columns and roles, its folds the same 5 bag folds. It plans once on them and fits a part of
every fold on that fold's training rows (parleml-fe's per-fold use for engines, as ParleML's own engine uses it). Each
bag fold model then reads its own fold's attributes through a small AutoGluon feature generator that fits nothing
(`fe_stage.FeatureEngineerStage`): its training rows' attributes as the fold's part made them (the label-reading ones
out of fold within the fold), every other row transformed by the fold's part. So neither TabPrep nor parleml-fe ever
gives a fold model's validation a value learned from its own labels. Which attributes parleml-fe makes is decided once,
from the labels of all the training rows, the rows each fold model stops on among them; no test row is ever read, so
this can make a fold model's stopping signal slightly optimistic, but it gives no test score a value learned from the
test rows. AutoGluon's throwaway copy of the model's own
feature generators, which estimates a fold model's memory before it trains, transforms the rows with parleml-fe's
parts fitted on all training rows; nothing is fitted for it.

**A variant of parleml-fe's settings.** `--variant-file FILE --variant NAME` fits one more arm,
`parleml-fe-variant`: the stock model reading parleml-fe with the settings the variant names changed and every other
at its default (the file: `{"variants": {"<name>": {"<section>.<setting>": <value>}}}`), into a results file of its
own, `results/<suite>-fe-<name>.jsonl`. Given that file beside the main one, `fe_report.py` adds each variant against
parleml-fe at its defaults and against the raw columns, family by family. A setting the installed `parleml-fe` does
not have, or a value it refuses, stops the run before any fit.

**The linear model and the neural net read parleml-fe's form as it is.** For these two families parleml-fe's output
is a finished form: for the linear model every number filled, robust-scaled and bounded, a number of two values mapped
to 0/1, every category one-hot coded and a 0/1 indicator per column with missing values; for the neural net the
numbers mapped to a normal shape by their quantiles, with the same one-hot columns and indicators. AutoGluon's stock
models prepare their input once more, as they prepare raw columns: the linear model standard-scales the numbers again
and scales the 0/1 columns to unit variance too, which lifts a rare level's column out of reach of its L2 penalty.
So in the `parleml-fe` row these two read the form as it is, as ParleML's own engine reads it:
`fe_stage.FormedLinearModel` hands parleml-fe's output to AutoGluon's solver unchanged and `fe_stage.FormedNeuralNet`
passes every column straight to AutoGluon's network; the solver, the network, their settings and their training are
AutoGluon's. The `autogluon` and `autogluon-prep` rows train AutoGluon's models exactly as AutoGluon ships them.

Why both settings on LightGBM: the stock rows hold AutoGluon's default LightGBM, so parleml-fe against TabPrep FE
measures the feature engineering alone, the question this comparison asks. The Prep LightGBM's rows hold the settings
TabPrep was tuned with, so parleml-fe against the Prep LightGBM as shipped measures the feature engineering alone
again, on the model AutoGluon actually ships with TabPrep: leaving it out would compare parleml-fe with a weaker
TabPrep than AutoGluon ships. The raw rows of both settings tell what the settings do from what the attributes do.
The table's headline shows parleml-fe against TabPrep on both models. The comparison with ParleML
[above](#what-is-compared) runs the Prep LightGBM too, because ParleML's own LightGBM trains with those settings.

The script reads top to bottom: `arm_models` builds what each arm trains and `fit_and_predict` holds the fits.
**Held equal:** the training rows, the same 5 bag folds for every arm (one split of the training rows drawn with the
seed, `arms.bag_folds`, handed to AutoGluon as its `groups` column; one split for every arm keeps the arms'
differences free of fold-to-fold noise), no stack layer, no refit, no calibration, no GPU (but for the TabPFN
reference, above), the CPUs and the time budget; AutoGluon's default hyperparameters in every arm but the three with
the Prep LightGBM's settings. The model's
own feature generators (TabPrep's) run inside the model's training and its time budget; parleml-fe's one fit runs
ahead of it and is timed on its own.


```bash
pip install -r requirements-fe.txt
python compare_fe.py
python fe_report.py results/tabarena24-fe.jsonl
```

The defaults are the comparison on `suites/tabarena24.json`: every family, the neural net included, folds 0 to 2,
seed 0, every CPU and 14,400 seconds for each model's training. `--families lightgbm`, `--datasets heloc,splice`,
`--folds 0` and `--arms autogluon,autogluon-prep` narrow it (the arms with the Prep LightGBM's settings run on
LightGBM alone); `--repeat`, `--retry-failed`, `--keep-models` and `--out` work as for `run.py`, and so do the
refusals before any fit. To use a machine with many CPUs, a script of yours may run several of these at once into
one results file, each with `--part <name>` and its own tables or families, and each with `--cpus` set to its share:
the parts write side by side, and two runs of one part refuse each other. Fits timed beside other fits take longer
than a fit alone, so keep such times apart from those of a run on its own. Each fit appends one record to `results/tabarena24-fe.jsonl`: its scores, the held-out
labels and predictions, its times and memory, and the versions and machine that made it; the packages
`requirements-fe.txt` reaches are written beside it (`results/tabarena24-fe.constraints.txt`).

`requirements.txt`, which also installs ParleML's engine, runs this comparison too.

**Our own run**, the one behind parleml.com/fe, shared its machine among several fits at a time, so a fit had 1, 4
or 12 CPUs: on the TabArena tables 935 fits had 1, 771 had 4 and 22 had 12, and the three arms of a table, fold and
family had the same number in 498 of the 504 cases. Eleven of its 216 CatBoost fits on the TabArena tables ended between
13,506 and 13,616 seconds, at AutoGluon's limit for a model under the 14,400 seconds (8 of TabPrep's, 2 on the raw
columns, 1 of parleml-fe's), and so did 2 of TabPrep's on a text table; no fit of another family took more than
8,716 seconds. [The page of its records](published/fe/README.md) has the machines, the versions and the fits that
differ from the rest.

The full evaluation runs every family on every table of the set of suites (`suites/all36.json`, above), into one
results file, and reports it by group of tables. Our own run covered 30 of the set's 37 entries:
[the page of its records](published/fe/README.md) names the seven left out and says why. The two tables you fetch
yourself must be in place, or `--skip-unfetched` runs without them:

```bash
pip install -r requirements-fe.txt
python compare_fe.py --suite suites/all36.json
python fe_report.py results/all36-fe.jsonl --groups suites/all36.json
```

TabPFN-3 runs on a machine with a GPU, into a results file of its own, both arms on folds 0 to 2 unless told
otherwise. On the suites with typed columns, where its `parleml-fe` arm has columns to read, one file each, reported
together:

```bash
pip install -r requirements-fe.txt "autogluon.tabular[tabpfn]==1.6.3"
python compare_fe.py --suite suites/roles5.json --families tabpfn --out results/roles5-fe-tabpfn.jsonl
python compare_fe.py --suite suites/text5.json --families tabpfn --out results/text5-fe-tabpfn.jsonl
python compare_fe.py --suite suites/business2.json --families tabpfn --out results/business2-fe-tabpfn.jsonl
python fe_report.py results/roles5-fe-tabpfn.jsonl results/text5-fe-tabpfn.jsonl results/business2-fe-tabpfn.jsonl
```

On the whole set of suites, reported with the full evaluation's file, where it follows the families' tables (the
report lists each table where the `parleml-fe` arm was skipped):

```bash
python compare_fe.py --suite suites/all36.json --families tabpfn --out results/all36-fe-tabpfn.jsonl
python fe_report.py results/all36-fe.jsonl results/all36-fe-tabpfn.jsonl --groups suites/all36.json
```

`--arms autogluon` fits the reference alone (the commands above with it), and a file of the reference alone reports
as it always has.

A family missing from one results file reports from the others: the neural net fitted later into a file of its own
(`--families neural_net --out results/all36-fe-neural_net.jsonl`) reports with a file of the other families, PyTorch
compared among the neural net's records alone.

### Two environments

One environment runs every arm, as above. The AutoGluon arms need no ParleML at all, so they can also run where no
ParleML is installed, into a results file of their own, and the parleml-fe arms elsewhere or later, into another:

```bash
# In the first environment:
pip install -r requirements-autogluon.txt
python compare_fe.py --arms autogluon,autogluon-prep,autogluon-prep-lightgbm-raw,autogluon-prep-lightgbm --out results/tabarena24-fe-autogluon.jsonl
# In the second, on the first one's libraries:
pip install -r requirements-fe.txt -c results/tabarena24-fe-autogluon.constraints.txt
python compare_fe.py --arms parleml-fe,parleml-fe-prep-lightgbm --out results/tabarena24-fe-parleml.jsonl
# Then, in either:
python fe_report.py results/tabarena24-fe-autogluon.jsonl results/tabarena24-fe-parleml.jsonl
```

The report compares the arms' records only on what drives the stock models' training: AutoGluon, LightGBM, XGBoost,
CatBoost, numpy, pandas and scikit-learn (and PyTorch among the neural net's records), the settings and the machine. It never compares ParleML's versions, and it
refuses records whose shared libraries differ, naming them. So the AutoGluon arms' file also
outlives a parleml-fe upgrade: fit the new parleml-fe into a new file and report it with the same AutoGluon file.
A fit made again on another machine (after a failure, say) is taken with `--several-machines`: with the same
libraries, settings and seed its score is the same anywhere, its seconds are that machine's, and the report's last
lines name each arm's machines with their numbers of fits.

### Reading the table

One table per family, one row per arm, over the datasets every arm ran (on the splits every arm ran there; a dataset
some arm has not run is named and left out). Each table opens with the headline, parleml-fe against TabPrep on
the identical model: **parleml-fe against TabPrep FE** on the stock model and, on LightGBM, **parleml-fe with Prep
LightGBM settings against AutoGluon Prep LightGBM as shipped**: the datasets it wins, ties and loses, and its lift over
all datasets with that lift's 95% interval.

**The lift over all datasets** is how the headline sums up 24 datasets in one number. On each dataset, divide
parleml-fe's error by the other arm's: 0.9 means a 10% lower error, 1.1 a 10% higher one. Take the geometric mean of
those ratios over the datasets, and report 1 minus it, in percent: +5% means parleml-fe's error is 5% lower on a
typical dataset. A geometric mean treats halving the error on one dataset and doubling it on another as opposites
that cancel (an ordinary average of percentages would not: -50% and +100%), and counts each dataset by its relative
change, so no dataset carries the result by the size of its numbers. The bracket after it is its 95% interval, from
resampling the datasets 10,000 times: how much it would move with another set of datasets like these. The error is
`1 - AUC` for AUC and the loss itself for log-loss and RMSE. A dataset where an arm failed has no ratio (it counts as
a loss for the arm that failed), and the lift then says over how many datasets it reads
(`+1.20% [-0.40, +2.70] over 22 of 24 datasets`).

**Wins, ties and losses** count the datasets one by one. On each, the lift's 95% interval comes from resampling its
held-out rows, the same rows for both arms: a dataset is a **win** when that interval lies above zero, a **loss**
below, and a **tie** when it crosses zero. That interval holds the fitted models fixed: it does not include the noise
of refitting with another seed, so a refit can turn one dataset's verdict, and over many datasets a few wins or
losses can be chance.

Per arm, the table gives:

- **Mean rank** among the arms run, 1 the best; tied errors share their mean rank; a failed fit ranks last.
- **Lift over** each reference arm (the raw columns and TabPrep FE, and on LightGBM the Prep LightGBM settings on
  the raw columns and the Prep LightGBM as shipped): the lift over all datasets, its interval, and `W / T / L`.
- **Columns**: the median, over the fits, of how many columns the model reads: what the model trains on after its own
  feature generators (TabPrep's or parleml-fe's in their rows), the mean over its 5 bag fold models
  ([below](#reading-the-report) says how they are counted).
- **Fit + predict (s)**: the median time from the training rows to the test rows' predictions, the same span for
  every arm: parleml-fe's one fit (in its rows), the model's training, inside which each fold model fits its own
  feature generators (TabPrep's), and its predictions, inside which they transform the test rows. **Predict (s)**:
  the median time from the test rows to their predictions, the same span for every arm. **Feature engineering (s)**:
  the median of parleml-fe's own time: its one fit and one fold model's transform of the test rows (the mean over its
  5 fold models).

Under it, one row per dataset: each arm's score (the mean over the splits read) and each parleml-fe row's lift over
the other rows of its model on that dataset (the raw columns and TabPrep FE; on LightGBM also the Prep LightGBM
settings on the raw columns and the Prep LightGBM as shipped for parleml-fe with those settings), with its interval
and verdict, so you can see which datasets carry the headline.

The TabPFN reference, when its records are among those reported, follows the families' tables in a section of its
own: the datasets it scored, those it skipped as beyond its model's limits (with the reason), the median columns its
model reads and its median times, then its score on each dataset (`skipped` where it was not fitted) and what made
its numbers. That row has no rank and no lift: it gives a level to read the families' scores against, not a
comparison. When its `parleml-fe` arm ran, the section then sets **parleml-fe, same TabPFN-3** against **TabPFN-3 on
raw columns**, read as a family's table: the headline (the datasets won, tied and lost, and the lift over all
datasets with its interval), the two rows (the lift, the columns, the times and parleml-fe's own time) and each
dataset's scores and lift with its verdict, over the datasets and splits both arms ran. The tables where the
`parleml-fe` arm was skipped, because parleml-fe builds no column for a foundation model there, are named and are in
no average.

The printed report then lists the failed fits and those that ran short of memory, and what made the numbers.
`--csv <file>` writes the tables as CSV, one line per family and arm, then one line for the TabPFN reference (status
`reference`, its rank and lift fields empty) and, when its `parleml-fe` arm ran, that arm's line in the families'
shape (family `tabpfn`, its lift over the raw columns in the `raw_` fields); `--csv-datasets <file>` writes each
dataset's lifts with their intervals and verdicts, and `--csv-splits <file>` each split's lift over its datasets
(how far an average moves from one split to the next), TabPFN-3's `parleml-fe` arm over its raw columns among them; `--fill <document>` writes them into a Markdown
document between its two marked lines, replacing what stood there:

```markdown
<!-- BEGIN feature-engineering comparison: written by the benchmark harness (fe_report.py --fill) -->
<!-- END feature-engineering comparison -->
```

so a published table is always the harness's output, never written by hand. The tables hold scores, times and column counts only.

### One family's table over chosen tables

`fe_text_table.py` writes one line per table for one model family, from a results file of `compare_fe.py`: each
arm's mean score over the folds, how much lower parleml-fe's error is than the same model's on its raw columns and
than with TabPrep, the folds it is ahead in, and the columns each model read. The table of the text tables on
parleml.com/fe is its output:

```bash
python fe_text_table.py results/all36-fe.jsonl --family lightgbm --out text-tables.csv \
    --tables imdb_genre_prediction,titanic,midwest_survey,product_sentiment_machine_hack,employee_salaries,employee_salaries_words
```

### A foundation model, one kind of column at a time

`fe_screen.py` asks which of parleml-fe's columns a tabular foundation model gains from. On each table and fold it
fits parleml-fe once and then the model once per arm: on the table's own columns (`screen-raw`), on the declared
columns in parleml-fe's form (`screen-declared`), and with one kind of built column added at a time: the content of
text, dates, codes and domains (`screen-content`), the statistics of the whole table (`screen-statistics`), the
arithmetic of numbers and combined categories (`screen-arithmetic`), and every column (`screen-all`). The model is
TabPFN-3 through AutoGluon's own model of it, and needs a GPU and the model's own licence terms accepted, as the
TabPFN reference [above](#parleml-fe-against-tabprep) does. `fe_screen_table.py` then sets one arm against the raw
columns, table by table: the table of the foundation model on parleml.com/fe is its output for `screen-content`, on
fold 0 of the 22 entries of the set with fewer than 10,000 rows. In the screen parleml-fe is fitted for the
`lightgbm` family, with every declared column kept and its final check off: the columns are the ones it chose for
LightGBM, and the screen says whether they help the foundation model.

```bash
python fe_screen.py --suite suites/all36.json --folds 0 --cpus 4
python fe_screen_table.py results/all36-screen.jsonl --arm screen-content --out foundation.csv
```

`--arms screen-raw,screen-family` fits the `foundation` family itself against the raw columns instead.

## An AutoGluon preset with ParleML's feature engineering in front

`compare_preset.py` fits two systems as they ship on each split, on the same training rows, and scores them on the
same held-out rows:

- **AutoGluon alone** (`autogluon`): AutoGluon's Best quality preset as a user runs it,
  `TabularPredictor.fit(presets="best_quality")` under the time limit.
- **ParleML's AutoGluon template** (`parleml`): the same preset, AutoGluon's list of model configurations and its
  rules for combining them, with ParleML's feature engineering in front of the preset's tree models (LightGBM,
  CatBoost, XGBoost, random forest, extra trees). Its neural nets and its other models train as AutoGluon builds
  them, on ParleML's prepared columns without its feature engineering.

Beyond the data, the metric, the seed, the CPUs and no GPU, nothing is held equal: bagging, stacking and refit are
the preset's in both arms. ParleML's arm serves its predictions as the template ships them, with the template's
probability calibration on a classification table (applied where its own check finds that it helps); AutoGluon's arm
serves them uncalibrated, as AutoGluon ships them. The time limit (`--time-limit`, an hour by default) is the time
AutoGluon alone gets for its training. ParleML's template plans its feature engineering before its training starts
and gives AutoGluon's training 1.5 times the limit (5,400 seconds at the default hour), since a model with feature
engineering trains slower than AutoGluon's own model of the same configuration. So ParleML's fit is the longer one,
and the report shows by how much beside every gain.

The preset's models need AutoGluon with all its extras, so this comparison has its own environment:

```bash
pip install -r requirements-preset.txt
python compare_preset.py --datasets maternal_health_risk,qsar-biodeg --cpus 8
python preset_report.py results/tabarena24-preset-best_quality.jsonl
```

The tables are TabArena's (`suites/tabarena24.json`), fold 0 of each unless `--folds` names others. Without
`--datasets` every table of the suite is fitted: two fits of an hour or more each. Each fit appends one record to
`results/tabarena24-preset-best_quality.jsonl`, a relaunch skips the fits already recorded, and `--arms autogluon` or
`--arms parleml` fits one arm alone.

The table on parleml.com is of eight tables, fold 0 of each, at the default limit with 8 CPUs. This comparison
fits the same eight with:

```bash
python compare_preset.py --datasets NATICUSdroid,maternal_health_risk,qsar-biodeg,hazelnut-spread-contaminant-detection,wine_quality,jm1,houses,airfoil_self_noise --cpus 8
```

The page's own table was made one fit at a time, by `preset_hour_check.py` and `preset_hour_table.py`
([below](#the-table-on-parlemlcom-one-fit-at-a-time)); its fit records and its lines are in
[`published/fe/best-quality/`](published/fe/). The two differ in one thing: here ParleML's arm serves its predictions
as the template ships them, calibrated on a classification table, while the page's table scores both fitted
ensembles on their own predictions.

The eight were chosen among the tables where, in the comparison of parleml-fe with TabPrep
([above](#parleml-fe-against-tabprep)), parleml-fe had lowered the error of a single stock boosted-tree model
(LightGBM, XGBoost or CatBoost) against the same model on the raw columns. So the table is a look at chosen tables,
not a broad evaluation of the template.

The report has one line per table and split:

- each arm's **score** on the held-out rows and how much **lower ParleML's error** is than AutoGluon's (`1 - AUC`,
  the log-loss or the RMSE);
- the **range** of that reduction: its 2.5% to 97.5% span over 2,000 resamples of the held-out rows, drawn with
  replacement, the same draw for both arms. It holds the two fits as they are, so it says how much the choice of test
  rows moves the gap, not what another fold or another fit would give;
- the **verdict**: ParleML is ahead when the whole range is above zero, behind when the whole range is below zero,
  and level otherwise. The report counts the splits in each;
- the share of each shipped blend's weight that **tree models** carry (LightGBM, CatBoost, XGBoost, random forest,
  extra trees, on any stack layer);
- the seconds AutoGluon's **training** was given in each arm (the limit, and 1.5 times it in ParleML's arm: the time
  each arm was given, not the time it used), the seconds of ParleML's **planning** before it, the seconds of each
  whole **fit**, the **models** each arm trained, and the seconds each takes to **predict** the held-out rows
  with its models in memory (the median of three calls).

A split where an arm failed or has no fit is listed under the table, with the type of each failure, and is in
neither the table nor the counts; a fit that succeeded only after failed attempts is listed there too, with how many
failed. `--csv <file>` writes the table's lines to a file. A record of this comparison holds the arm's score, the held-out
labels and predictions, the model it shipped, how many models it trained, the tree share of its blend, the times,
and the versions and machine that made it. It holds no score of any single model and no column of the data.

### The table on parleml.com, one fit at a time

`preset_hour_check.py` runs one arm on one table in one process, with AutoGluon's own log on, and writes the fit's
record: its times, every model it trained with its validation and test score, and the blend's weights.
`preset_hour_table.py` then loads a table's two fitted ensembles, scores each on the test rows from its own
predictions, and writes the table's line with the range of the reduction over 2,000 resamples of the test rows.
`preset_hour_models.py` reads the two records of each table for the single tree models that both runs trained.

```bash
python preset_hour_check.py . alone maternal_health_risk 3600 results/maternal_health_risk-alone60
python preset_hour_check.py . parleml_fe maternal_health_risk 3600 results/maternal_health_risk-90
python preset_hour_table.py . results --out preset-table.csv --tables maternal_health_risk=maternal_health_risk
```

The first argument is the folder that holds these scripts. `preset_hour_models.py` reads a table's two records
(`alone.json` and `parleml_fe.json`) from one folder, as `published/fe/best-quality/<table>/` holds them: copy the
two there from the two fits' folders. `alone` runs where only AutoGluon is installed;
`parleml_fe` needs `parleml-ml4`. The records and the lines of our own run of the eight tables are in
[`published/fe/best-quality/`](published/fe/).

## parleml-mli on models trained without ParleML

`parleml-mli` is ParleML's interpretation library. It explains a fitted model wherever it was trained, and
`pip install parleml-mli` brings no modelling engine: no `parleml-ml4`, no AutoGluon, no PyTorch. This run shows what
it gives for nine plain models and lets you check its rules against other ways to get rules.

```bash
pip install -r requirements-mli.txt
python explain_models.py
python explain_report.py results/explain1
```

**The table.** One public table (`suites/explain1.json`): UCI Bank Marketing as OpenML 1461 serves it, CC BY 4.0,
45,211 calls of a bank's telephone campaign, 7 numeric and 8 categorical columns, and a binary target with 11.7%
positives (the client subscribed). `duration` is dropped, as the source itself advises: the length of a call is
known only once its outcome is. The table is split once, with seed 0 and stratified on the target, into 31,647
training rows and 13,564 held-out rows with 1,587 positives.

**The rows.** The held-out rows are parted once, by class, in two halves, as in the sixteen-table evaluation below.
parleml-mli tests every rule of a list about one class on held-out rows before it lists it, so one half (the
*choosing rows*) is handed to it for that. Every held-out number of the run is measured on the other half (the
*test rows*), which no method chooses with: the model's AUC, every rule list and baseline, permutation importance and
the error tree. So that no method has fewer labelled rows than parleml-mli, every baseline and rule library is handed
the choosing rows as further training rows. The models are trained on the training rows alone.

**The models.** Nine families, each trained on the training rows the way its own documentation shows, at fixed plain
settings (`explain_models.FAMILIES`): LightGBM, XGBoost and CatBoost and the Explainable Boosting Machine read the
table's own columns, categories as categories; scikit-learn's random forest, gradient boosting and single tree,
imodels' RuleFit and a logistic regression read the table with one column per category value. Nothing is tuned and
no model is compared with another: the run is about the interpretation.

**What is recorded.** Each model goes through parleml-mli in the steps a user calls, each timed: the archetypes of
the positive class and the evaluation on the test rows (`explain_model`); the rules for the positive class, the
sequential and the independent lists, found on the training rows, kept when they hold up on the choosing rows, and
every one measured again on the test rows, with a verdict there; the default explanations (partial dependence,
permutation importance on the test rows, and a surrogate tree of the model's predictions, grown on the training rows,
with its fidelity on the fifth of them it was not grown on); and the error tree, grown on the test rows: the segments
where the model is wrong most often. `models.csv` says which rows permutation importance, the surrogate and the error
tree read. A step a family does not have (no rule method
can read its model) is recorded with the library's message, so the table of what each family gets is written from
what ran, not from a list; a step that fails any other way is recorded as failed, with the error's type and message.

**The rules against other ways to get rules.** For every model with rules, three baselines are fitted on the
training and the choosing rows (`rule_baselines.py`): a shallow decision tree fitted to the model's scores (the usual surrogate), the
same tree fitted to the labels, and RuleFit, in imodels' implementation. Each baseline is fitted at several sizes
(tree depths 3 to 6; 30 and 100 rules), every leaf or rule is a rule for the positive class, and each list is
ordered by the lower bound of its rules' precision on the rows it was fitted on. Every list is then read from the
top on the test rows: after each rule, the rows flagged so far, their precision and their recall. Lists are compared
at equal coverage, exactly the same share of test rows flagged (1%, 2%, 5% and 10%), so the precision says which
list flags the better rows: when a list's next rule would pass the share, a part of that rule's new rows is taken,
at the rule's own precision on them, and a list that ends before the share has no value there. The report shows each baseline at its best size, chosen on the test rows, in the baselines'
favour. The model's own highest scores at the same coverage are the reference: no readable list of the same columns
is expected to beat them.

parleml-mli's sequential target rules are an ordered list and are read in their own order. Its independent target
rules are a set, so the comparison reads them twice: in the order the library reports them, and most precise first,
the order every baseline is read in. A third table reads each list until it flags 5% of the rows it was found on
and gives the precision of those same rules there and on the test rows: what the rules showed where they were found,
and what they gave on new rows.

**Two rule libraries.** `python explain_models.py --rule-libraries` adds the free rule libraries that are installed
to a finished run: skope-rules (imodels' copy), which grows trees of its own on the training and the choosing
rows, and RuleCOSI+,
which reads the fitted model as parleml-mli does (scikit-learn's bagging, random forest and gradient boosting, and
XGBoost, LightGBM and CatBoost classifiers, on numeric columns). The pass imports no ParleML package, so it can run
in an environment of its own; RuleCOSI+ is installed from GitHub
(`pip install git+https://github.com/jobregon1212/rulecosi@cd7acee23c9c2f6e7f433aafac7bab446b67f3d2`, the commit
our runs used). It reads each family's saved model and writes
`libraries.csv`: what each library gave and in how many seconds, or why it gave nothing for a model. Each library
works on one model in a process of its own and is stopped after 30 minutes (`--library-minutes`): a method that
combines the trees' rules may not finish on a large forest, and its row then says that it was stopped. A third
library, ruleopt, is not in the comparison, and `rule_baselines.py` says what stopped it.

**What a run writes** (`results/explain1/`, or `--out`): `models.csv` (a row per family: the model's AUC on the test
rows, the counts of archetypes and rules, the rules that hold up on the test rows, the surrogate's fidelity, the error
tree's worst segment, the rows each explanation read, how the SHAP values were computed, and the seconds of each step), `rules.csv` (every rule with its Train and Test numbers and its
verdict), `curves.csv` and `comparison.csv` (every list read from the top, and at the four coverages), `lists.csv`
(what each list is about: how many of its rules say "the positive class", what those flag together on the test
rows, and how many rows two of them share), `baseline_rules.csv` (the other lists' rules as text, each with its rows
and precision on both sets), `rules_apart.csv` (the most precise independent rules that share few rows with one
another), `cohorts.csv`, `archetypes.csv`, `run.json` (the versions and the machine) and each family's saved model and result
(`<family>.model.joblib`, `<family>.result.joblib`). These files name the table's own public columns, in rules and
segments; they hold no row of it. `explain_report.py` prints the tables and writes `report/`: a page per family with the library's own
figures (the rules, the archetypes, the error tree, a tree of the model with the rows of each class in every leaf,
the surrogate, the columns' effects, the evaluation on the test rows). The tree drawings need Graphviz's `dot`.
`--no-seconds` leaves every time out, for a run that shared its machine with other work.

`--families lightgbm,catboost` runs some families; a relaunch skips those already recorded, `--again` runs the
named families again in place of what the folder holds of them, and a relaunch with another setting, version or
machine into the same folder is refused. `run.json` records the run's design: a folder written before the held-out
rows were parted (design 1) is refused by the run and by `explain_report.py`, not mixed with a new one. `--max-rows 5000` runs on a seeded sample of
the training rows for a quick look. The run's own checks: `python -m pytest test_explain.py`.

**Limits to read the results with.** One table and one split: the counts are an example, not an average over
datasets. Rules need a class to find, so a regression model gets none. Of the nine families, the linear model, the Explainable Boosting Machine and
RuleFit have no tree to take rules from, and their pages say so. A scikit-learn `Pipeline` is not one of the nine:
parleml-mli explains it through its model-agnostic path, without archetypes in the model's own space or rules.
The shap library explains a scikit-learn forest one row at a time, and exact SHAP values of this random forest for
every training row would take hours: parleml-mli computes them for a sample of the positive rows, its default when
the estimate is above ten minutes, and `models.csv` says for how many. RuleCOSI+ reads numeric columns, so it runs
on the families trained on one column per category value and not on LightGBM, XGBoost and CatBoost as they are
trained here, on the categories themselves. A boosted model of more than 100 rounds is read for the conditions of its
rules in its first 100 (`RulesConfig(max_trees=None)` reads every round): LightGBM, XGBoost and CatBoost have 300 here
and scikit-learn's gradient boosting 200, so the conditions of their lists come from a part of the model, while each
list is built on the whole model's scores. The random forest is read whole.

## parleml-mli's rules on sixteen tables, beside the free rule libraries

Rules are not a contest with the model. A boosted model's own scores rank cases better than any list a person can
read, and nothing here claims otherwise. Rules are read: by an analyst who has to explain a decision, by a team that
applies them by hand, by a reviewer who has to sign them off. So this run measures what a reader pays and what the
reader gets. Before that it asks a plainer question: which library gives a list at all for the model you have.

This is the long evaluation, of many measures. The numbers of parleml.com's rules page come from
[the short one that follows it](#rules-side-by-side-how-clean-and-how-close-to-the-model).

```bash
pip install -r requirements-mli.txt
python rules_tables.py                       # the models, parleml-mli's lists, the trees and RuleFit
python rules_tables.py --rule-libraries      # the rule libraries on the same models: requirements-rules.txt
python rules_report.py results/rules16
```

**The tables** (`suites/rules16.json`). The fifteen tables of TabArena-24 with a binary target, every one of them,
on TabArena's own first three folds, and UCI Bank Marketing split three times (seeds 0, 1 and 2). The rule is fixed
before a result exists: no table is chosen and none is left out. The class the rules are about is the less frequent
one.

**The rows.** parleml-mli tests every rule of a list about one class on held-out rows before it lists it. So each
split's held-out rows are parted once, by class, in two halves. The *choosing rows* are handed to parleml-mli for
that. The *test rows* are seen by no method, and every number of every method is measured on them. So that no
method has fewer labelled rows than parleml-mli, every other method is handed the choosing rows as further training
rows. The model is trained on the training rows alone and is the same model for every method.

**The models.** LightGBM, XGBoost and CatBoost, untuned, at 100 trees (`rules_tables.FAMILIES`;
`--families gradient_boosting,random_forest` adds scikit-learn's two). Every method that reads a model reads the
same saved model.

**Which library gives a list at all.** Each table is read in three forms, and each model is trained on each:

| Form | What it is |
|---|---|
| `one-hot` | One column per category value, a missing number filled with the training rows' median. The form the other libraries need; every comparison of quality is made on it. |
| `columns` | The table's own columns: categories as categories, missing numbers left missing. The form a model usually has. |
| `missing` | The one-hot form with missing numbers left missing, and one number in twenty blanked besides. |

On the last two, every library that reads a model is handed the model, and the report's first table prints what
each gave: a list, or the library's own message. For a list that decides every row it also gives how often the list
decides as the model does.

**Three lists, three purposes, three comparisons.** parleml-mli has three rule lists, and each is measured on what
it is for, against the methods that have the same purpose.

| List | What it is for | Measured by | Beside |
|---|---|---|---|
| All-class | One ordered list that decides every row, for either class: a model you can read. It starts from the idea of RuleCOSI+ (Obregon and Jung), combining the trees' rules. | F1 and balanced accuracy on the test rows against the rules and conditions in the whole list; how much of the model's F1 it keeps; agreement with the model it retells; and, for the methods that give a score (ours, by the share of the class its deciding rule holds on the training rows; RuleFit; a tree), the score read as a model: AUC, average precision, log loss, and the F1 when each flags as many rows as the class holds, so that a method is not judged by where it happens to put its cut | RuleCOSI+ and ruleopt's RUX on the same model; RuleFit, a decision tree, SIRUS and RIPPER on the rows |
| Sequential | A short list about one class (the fraud, the churn), each rule adding rows the rules above it did not reach | The rules and conditions read until a quarter, a half and three quarters of the class is found; its precision less the model's own at the share of the class the list finds (a list that finds more is less precise, as the model is, so lists are compared where each stands); the rows two rules share | RuleCOSI+'s and ruleopt's rules for the class on the same model; RIPPER, skope-rules, RuleFit, the leaves of a tree; TE2Rules on scikit-learn's models, the ones it reads |
| Independent | Rules that each stand alone, to be read and used one at a time | The ten best rules: the lift of each on the test rows, how many keep on new rows what they showed where they were found, how many columns they use, the rows they share; the list's precision less the model's own when a quarter, a half and three quarters of the class is found | skope-rules, subgroup discovery (pysubgroup), RuleFit, the leaves of a tree |

A list that decides every row is built by combining the trees' rules. On a model of 100 trees that takes minutes,
and RuleCOSI+ does not finish every such model in the ten minutes a method gets, so the first comparison is made on
a second, small fit of each booster (30 trees of depth 3). The report's first table says which library gave a list
on the model of 100 trees.

**The measures of the RuleCOSI+ article, under its names.** For the lists that decide every row the report also
gives what the article that introduced RuleCOSI+ reports: the tables on which a list keeps the model's quality (its
F1 at most 0.02 under the model's own), REDU (one less the list's rules over the leaves of the model's trees), UNIQ
(the share of the list's conditions that are not repeats), the microseconds to decide a row, and the average rank
of each method over the tables with the Friedman test and Holm-corrected signed-rank tests.

**The article's own ground.** `python rules_tables.py --suite suites/rulecosi_uci.json` runs the all-class list
beside RuleCOSI+ where RuleCOSI+ was measured: 29 of the article's 33 tables (the ones OpenML serves), each with
the class the article names against the rest, on three of the models the article used (scikit-learn's gradient
boosting, LightGBM and XGBoost), five splits with a third of the rows held out. The suite file names each OpenML table, the rows it has and the rows the article had, and the
columns it drops.

**A measure that does not hang on a threshold: independent rules as a ranking.** How many rules a list holds, how much of
the class it finds and how precise it is follow from the bars its method sets: lower bars give more and broader
rules, which find more of the class with less precision. So rules that are each read by itself, ours and the
other methods' alike (skope-rules, pysubgroup, SIRUS, the rules of RuleFit, ruleopt and TE2Rules, and the leaves of a
tree), are also read as a ranking of the test rows. A row's place is the place of the first rule of the
list that flags it; the rows of one rule are tied; the rows no rule flags come last, tied. Every list is in an order
fixed before the test rows are seen. The report gives the area under the precision-recall curve (average precision,
with ties read as scikit-learn reads them) three ways, with the AUC beside it:

- as it is;
- less the class share, which is what a random ranking scores, so this is what the list adds;
- as a share of the fitted model's own average precision on the same rows: how much of the model's ranking a
  readable list keeps.

It gives them per table and as means over the tables with a class share under 10%, from 10% to 25%, and above, since
a rare class is where a list of rules is most wanted and hardest to make. A method that answers with an empty list
scores the class share; one that gives no answer has no value on that table, and the report counts the tables each
mean is over.

The sequential list gets no such number in the report. It is a few rules read from the top, one after another, so it
is read as a few decisions and not as a ranking, and it is measured by what it is for: how few rules find a quarter,
a half and three quarters of the class, and how precise they are there beside the model. The report gives those
numbers in two tables that are never mixed: the sequential list beside the other lists read from the top (RuleCOSI+
and RIPPER), and the independent list beside the other sets of rules. Both say how many lists reach each share at
all, and both are given by the class share of the table.

**The two bars are settings, and the report shows what they trade.** A rule of parleml-mli's sequential and
independent lists has to reach a minimal precision (`min_precision`; by default twice the class share or 0.5,
whichever is lower, and at least 1.3 times the class share) and a minimal number of rows of the class
(`min_catches`; by default 1% of them, at least 3). With 2% of fraud, a rule that is right 4% of the time is useless
for stopping payments and can be a discovery for the people who study the fraud: which rules are worth listing
depends on what they are for. So both lists are made at two more settings, the same for every table: `strict`
(`min_precision` 0.5, rules to act on) and `permissive` (`min_precision` at the class share, rules that help to
understand the class). The section "the two bars are settings" gives, for each of the three, the lists that hold a
rule, the rules listed, the share of the class found, the precision, the share of rules that hold up again on the
test rows and, for the independent list, the average precision. Every comparison with another method uses the defaults alone.

**A count is not a verdict.** For the same reason a count of rules is shown "at the default settings" and is never
called ahead or behind (`rules_report.COUNTS`). A length is compared only at a fixed amount found: the rules needed
to find half of the class, or the conditions of a list that decides every row.

**One measure across all lists: what is told per condition read.** A reader stops somewhere. After the rules that
fit in 10, 30 and 100 conditions, the report gives the share of the uncertainty about the class that knowing "one
of these rules flags the row, or none does" removes on the test rows (the mutual information between the two,
divided by the entropy of the class). A list of many near-copies of one rule tells little for what it costs to
read; a list of few different rules tells more.

**Every method at its defaults, every other method at its best size.** parleml-mli's lists are what
`extract_rules` gives with no setting changed. No method is tuned by a search over its settings. A tree is fitted
at depths 3 to 6 and RuleFit at 30 and 100 rules; for each table and measure the report takes the size that does
best on the test rows, in the other method's favour. Another library's list is read most precise first, by the
lower bound of each rule's precision on its training rows; parleml-mli's lists are read in their own order. A tree
splits every row, so its rules for the class are the leaves where the class is more frequent than in its training
rows.

**What the held-out rows do, and the checks of it.**

- *What the choosing rows did.* The rules the search found on the training rows, how many the choosing rows let
  through, and how many of the listed rules hold up again on the test rows.
- *Labels with no signal.* On fold 0 the labels are shuffled and everything is run again. A method that lists rules
  there lists chance; the report gives what each method lists.
- *The verdict tested.* On the first fold parleml-mli is asked for every rule its search found, each with the
  verdict of the choosing rows, and each is measured on the test rows: how many "holds up" rules are above the base
  rate there, beside the rules that did not hold up.

**Stability.** On fold 0 each model is trained five more times, each on 80% of the training rows, and the report
says how alike the test rows are that the first ten rules of two runs flag.

**How a comparison is read.** One number per table (the mean of its folds). Against each other method, parleml-mli
is ahead, level or behind on that table; level is a difference inside a margin fixed in `rules_report.MEASURES`.
The report gives the tables ahead, level and behind, the median difference, the worst table and a Wilcoxon
signed-rank test over the tables. "Ahead" is said of a measure only when more tables are ahead than behind, the
median difference is beyond the margin and the test is below 0.05. Every table is in `measures.csv`, the ones
parleml-mli loses on included.

**The second pass** imports no ParleML package and runs in an environment of its own (`requirements-rules.txt`).
Each library is called the way its documentation shows, at its documented defaults, and answers for itself: a model
it cannot read, or an error inside it, is recorded in its own words. TE2Rules is licensed CC BY-NC 4.0; it is run
here as published, for evaluation, and nothing of it is changed or redistributed. The methods work in a process
apart from the run and one that has not answered after ten minutes (`--minutes`) is recorded as not finished.
ruleopt 1.2.1 stops on Windows with NumPy 2, inside its compiled code; `--rule-libraries "ruleopt RUX"` runs it
alone, on Linux, on the same saved models, and the report takes the run that gave a list.

**The whole run, command by command.** Everything this evaluation reads is in this
folder: the two suite files name every table, its public source (TabArena's files pinned by revision and digest, or
an OpenML data id), the class the rules are about, the columns dropped and the seeds of the splits; the tables are
downloaded on first use. Two environments, the first with `requirements-mli.txt` and the second with
`requirements-rules.txt`, and the same results folder for both:

```bash
# First environment: the models, parleml-mli's lists, the trees and RuleFit.
python rules_tables.py                                                        # sixteen tables, three boosters, every check
python rules_tables.py --families gradient_boosting,random_forest --checks main   # scikit-learn's two models
python rules_tables.py --suite suites/rulecosi_uci.json                       # the RuleCOSI+ article's tables

# Second environment: the rule libraries on the models the first one saved.
python rules_tables.py --rule-libraries
python rules_tables.py --rule-libraries --families gradient_boosting,random_forest --checks main
python rules_tables.py --rule-libraries --suite suites/rulecosi_uci.json

# The second environment again on Linux, for ruleopt alone, with the same three sets of arguments:
python rules_tables.py --rule-libraries "ruleopt RUX"

# The reports, and their tables as one number a row:
python rules_report.py results/rules16 --site results/rules16
python rules_report.py results/rulecosi_uci --site results/rulecosi_uci
```

A run that is stopped goes on from the unit it stopped at. `results/<suite>/run.<pass>.json` records the versions
every pass had installed, and `measures.csv` holds every number of every table, fold and method.

**A run in small files.** `python rules_report.py results/rules16 --publish published/rules16` writes every number of
every table, fold and method, what each library answered, the versions installed, the report and its tables as one
number a row ([what each file holds](published/README.md)). `python rules_report.py published/rules16` builds the report
again from those files alone.

**Another version of parleml-mli on the same models.** `python rules_tables.py --saved-models` runs the first pass
without training: each model the results folder already holds is read, so parleml-mli's lists are of the very model
the other libraries were handed. Move `units/ours` aside first; a unit that is there is kept as it is.

**A run recorded before the rankings were added.** The report still reads it, and says "nothing recorded" where it
has no number. The first pass gives parleml-mli's lists, the trees, RuleFit and the models their rankings. RuleCOSI+,
by far the slowest of the libraries, needs no new run: its list is read from the top and is not ranked. The libraries
that fit their own rules are run again by moving `units/libraries/*__main__-__*.json` aside and calling
`--rule-libraries --checks main`; ruleopt the same way, from its own folder.

## Rules side by side: how clean, and how close to the model

```bash
python rules_story.py ours                   # the models, parleml-mli's lists and the trees: requirements-mli.txt
python rules_story.py peers                  # RuleCOSI+, TE2Rules, RIPPER on the same models: requirements-rules.txt
python rules_story.py files --site <folder>  # the reports, and every number and printed list of the page in two files
```

The run behind [parleml.com/mli/rules/](https://parleml.com/mli/rules/). It is smaller than the one above and about one question. You have a trained model and want its rules: how much is there
to read, how much of it is needed, and does the list still say what the model says? It is run where the other methods
can be used at all: the same sixteen tables, one column per category value and no missing number, the same splits,
rows and untuned models of 100 trees. Nothing is set per table, every method runs at its defaults, and none gets more
than ten minutes of processor time for one model. That is the time the machine worked for the method, all its threads
together, and not the time it gave to other programs. A busy processor is also a slower one (the same RuleCOSI+ list
took up to 1.8 times as long on our laptop), so a list near the limit can finish on one day and not on another.
`measures.csv` has the processor time beside the time on the clock. A method that only waits is ended after forty minutes on the clock.

| Part | Models | Lists |
|---|---|---|
| The whole model as one list | LightGBM, XGBoost, CatBoost | parleml-mli's all-class list, RuleCOSI+, a decision tree fitted to the model's scores with as many conditions, and one with as many splits as our list has conditions |
| Rules about one class | gradient boosting and random forest of scikit-learn | parleml-mli's sequential list, best balance and sharpest, TE2Rules |
| Rules about one class, beside a method that sees no model | LightGBM, XGBoost, CatBoost | parleml-mli's sequential list, best balance and sharpest, RIPPER |
| Who reads the model at all | small boosters trained on category columns, and on missing numbers | parleml-mli, RuleCOSI+, TE2Rules: on how many models each gave a list, and its own message on the others |
| Labels that mean nothing | LightGBM trained on labels in random order | parleml-mli's four lists, the all-class one tested on the test rows here: in how many is there still a rule |

**What is measured**, with one function for every method (`rule_reading.py`), on test rows no method saw:

- **Rules and conditions.** Everything a rule says about one column is one condition: `3 < a <= 9` counts once, and so
  does `a > 3 and a > 5`. "Otherwise" is not counted.
- **The share of conditions that can be removed at no loss.** One condition of one rule is dropped, the rest of the
  list stays as it is, and the list decides the test rows again. The condition is removable when the share of rows on
  which the list gives the model's decision falls by less than 0.1 points, one row in a thousand. A rule whose only
  condition is dropped is taken out. Two near-copies can each go while the other stands, so a second number says how
  much can go at once: from the last rule up, every condition is dropped for good while the list stays within one point
  of the full one. The model's decision is taken with its score cut by class share for a list of the whole model
  (RuleCOSI+'s list, made for 0.5, is read at that cut as the agreement below describes) and at 0.5, the model's own
  `predict`, for a list about one class. `measures.csv` has the first number at tolerances of zero and of one point as
  well, and each of them at both cuts.
- **The same with the model's score kept.** A list also sorts the rows into groups, and two rules that name the same
  class may part the rows the model is sure of from those it is less sure of. In this second share a condition is
  removable only when dropping it costs less than 0.1 points of agreement *and* no more than 0.001 of the share of the
  model's score the groups explain: one less the squared distance of the scores of the test rows from the mean training
  score of their group, over their squared distance from one common mean.
- **Agreement with the model.** The share of test rows on which the list gives the model's decision, and Cohen's kappa,
  which takes off the agreement chance gives. The model's score is read at two cuts, the two of parleml.com/mli/rules. *Cut by
  class share* (the naming threshold) is where parleml-mli's list names the class: one half for a class of half the
  rows, lower for a rarer one, printed by the list as `groups.bar`. *Cut at 0.5* (one half) is the model's own
  `predict`. A list is read as it was given at the cut it was made
  for (parleml-mli's and the trees at the naming threshold, RuleCOSI+ at one half). At the other cut its rules stay and
  its classes are named again by the model's mean score on the training rows each rule decides. The two one-class
  methods flag rows or do not, and are read as they come; `measures.csv` also has every list's agreement as given.
- **Are the cuts the model's own?** Every bound in parleml-mli's lists of the boosters is looked up among the cuts that
  model makes on that column, and the report counts those that are there.
- **F1 on the labels** and the seconds, for information.

parleml-mli's sequential list judges its rules on half of the held-out rows; every other list, our all-class list
included, gets those rows as further training rows. A comparison is made on the models every method of the table gave a
list for, and the report says how many those are.

TE2Rules stands beside our lists on scikit-learn's two models only. It takes no LightGBM or CatBoost model ("Only
GradientBoostingClassifier, RandomForestClassifier and XGBClassifier are supported"), and in the run on the site its
version 1.0.2 stopped on every XGBoost model it was given, made with XGBoost 3.3.0 ("could not convert string to
float"). The part "Who reads the model at all" counts the models each method gave a list for.

**The run on the site.** One split of the three (`--splits 0`), on a laptop with two threads a model. The build of
parleml-mli and every version are in `mli-rules-story.csv`, the file of the page's numbers that the `files` step writes. Every list was timed with no other heavy work on the machine,
one at a time, ours and the other libraries' alike, and a method
that did not finish on a model was asked once more; the second answer stands. RuleCOSI+ does not always give the same list for
the same model: in our last two runs 11 of its 79 lists differed, and its mean length was 716 and 738 conditions. The page has the last run. To do the same, run `ours`, then `peers`,
then `python rules_story.py peers --again` with nothing else on the machine, before a "did not finish" is counted. The
first answers are kept in `lists-first-try`.

**How long it takes.** Measured on a laptop with two threads a model, shared with other work, for the first split:
`ours` three to five hours, as the machine allows (more than half of it the tables, the rest the spectrum and the shuffled labels), `peers`
nine to ten hours (more than half of it in models a method does not finish), `files` about 10 minutes. A run that is stopped goes on from the list it stopped at, and `--splits 0,1,2`
takes all three splits. `ours --fresh` makes parleml-mli's lists again on the saved models, for another version of the
library. The reports are `report.md` (this section), `spectrum.md` (the next) and `examples.md` in
`results/rules_side_by_side`, with every number in `measures.csv`.

The parts can be run by themselves: `rules_side_by_side.py` (with `--peers`, `--chance` or `--report`),
`rules_spectrum.py` (`--peers`, `--report`), `rules_long_models.py` (below) and `rules_examples.py`. There `--tables`,
`--splits` and `--families` run a part, and `--minutes` changes the limit. The checks of the
measures: `python -m pytest test_rules_side_by_side.py`.

### The rules of a long model

```bash
python rules_long_models.py --shapes rate-0.01   # the slow models and parleml-mli's lists of them
python rules_long_models.py --report             # results/rules_long_models: report.md and rules_long_models.jsonl
```

Every model above has 100 trees. Of a boosted model with more rounds, parleml-mli reads the first 100 for the
conditions a list may use and builds the list on the whole model's scores; `RulesConfig(max_trees=None)` reads every
round. This run asks what that costs where the first 100 rounds are the smallest part of a model: LightGBM, XGBoost and
CatBoost trained at a learning rate of 0.01 with at most 5,000 rounds. A fifth of the training rows is kept out of the
fit, and training ends when their log loss has not improved for 200 rounds. It takes four of the sixteen tables, fixed
before the run (the class is 3%, 15%, 22% and 40% of their rows), in the first split, with one column per category
value.

For each model the report has the rounds it kept, how often its first 100 rounds alone decide as the whole model does,
and parleml-mli's all-class list with the measures of the section above. Where the first 100 rounds decide differently
from the whole model on more than 3 test rows in 100, at either cut of the score, the list is made a second time with
every round read, and the two stand side by side; `--every-round` makes the second list for every model.

`rules_story.py ours` runs these models in the folder `long-models` of its run, and `files` writes their means as the
section `long` of `mli-rules-story.csv`, which the sentence on long models of the rules page is filled from. A list
took 0.8 processor seconds on average with the first 100 rounds read and 2.4 with every round read; with the training,
the whole part ran in two minutes on a laptop with 24 cores. Only 0.01 was measured for the page. Without `--shapes` the
script also trains at 0.1
and at 0.03 and takes CatBoost's own 1,000 rounds, with RuleCOSI+ on the last (`--peers`); no number of the page comes
from that part. The checks: `python -m pytest test_rules_long_models.py test_rules_story.py`.

### Across the spectrum of models and tables

```bash
python rules_spectrum.py                     # more models, and parleml-mli's lists on each
python rules_spectrum.py --peers             # RuleCOSI+ and TE2Rules on the same models
python rules_spectrum.py --report            # results/rules_side_by_side/spectrum.md
```

The run above keeps to the tables and models other methods can read. This one asks how parleml-mli's lists do
elsewhere, with the same measures and in the same results folder. It takes a few tables a cell and the first split.

| Part | Cells |
|---|---|
| Model families | LightGBM, XGBoost, CatBoost, and from scikit-learn gradient boosting, histogram gradient boosting, random forest, extra trees, bagged trees, AdaBoost and one decision tree |
| Shape of the trees | the default, depth 3, and depth 10 (LightGBM with 255 leaves) |
| Category columns and missing numbers | the three boosters at full size on the table's own columns |
| Class share | the sixteen tables grouped by their class share, and one large table with its class thinned to 5%, 1% and 0.3% |

The report has a table per kind of list, the weakest cell first, and says for every method on how many models it gave
a list. *Hold up* is the share of a list's rules that hold up on the test rows, by the tests behind the Status that
parleml-mli prints, given to every method's list alike (`rule_reading.verdicts`). A rule that names the class holds up when
the class is more frequent among the rows it decides than in the whole table; a rule that names the other class, when the
class is rarer among its rows than among those it leaves to the rules below it; both at 5%. A rule that decides *too few rows*
to say is counted apart, and `measures.csv` has the three shares.

## parleml-mli's archetypes on the same sixteen tables

```bash
pip install -r requirements-mli.txt
python archetype_tables.py                   # every table of suites/rules16.json, fold 0
python archetype_tables.py --report          # the tables as numbers, and mli-archetypes.csv
```

An archetype is a group of the cases of one class that the model treats alike, with a boundary: a new case is in
the archetype when it falls inside. Archetypes are a reading aid, not a prediction, so the script measures what a
reader gets.

**What is compared.** Two groupings of the same library, on the same model and rows. *A few groups* is what
`explain_model` gives with no setting changed: the class's rows compared by their SHAP values and split into at
most twelve groups, the number chosen by the library. *Dense cores* is
`ArchetypeConfig(method=GroupingMethod.HDBSCAN)`, the usual recipe for grouping cases by a model's reasons: a
reduction with UMAP, then HDBSCAN, which finds any number of dense groups and leaves the cases between them in
none. It needs a parleml-mli that has `GroupingMethod` (after 0.9.1).

**The model and the rows.** LightGBM, untuned, at 100 trees, trained on every row of the fold that is not a test
row (`rules_tables.load` and `rules_tables.FAMILIES`, with one column per category value). The class is the less
frequent one. Neither grouping was designed on these tables.

**What is recorded**, a row per table, fold and grouping in `results/archetypes-rules16/archetypes.csv`:

| Column | What it is |
|---|---|
| `archetypes` | How many groups the profile reports |
| `in_no_archetype` | The share of the class's training rows in no archetype |
| `cover` | The share of the class's test rows that fall inside an archetype's boundary |
| `purity` | Of the test rows inside an archetype's boundary, the share that are of the class |
| `repeat` | The archetypes are found again three times, each on four fifths of the class's training rows; the adjusted Rand index between the first groups and the new ones, averaged (1 is the same grouping, 0 is chance). Empty when no archetype was found |
| `seconds` | The time of the first fit |

`--report` prints the tables side by side and writes `mli-archetypes.csv`, a row per table with each grouping's
numbers averaged over the folds that were run. `run.json` holds the versions and the machine. The script's own
checks: `python -m pytest test_archetype_tables.py`.

## Reading the report

One table per roster, one row per dataset: each arm's score (the mean over the splits run), ParleML's **lift**, each
arm's fit time and prediction time in seconds (the means over the same splits), the **columns** each arm's model
reads, and the models ParleML shipped, as their roster specs (`GBM:interactions`, the LightGBM on ParleML's attributes; a
weighted ensemble as its members' specs, `GBM:interactions + CAT:interactions` on the `ensemble` roster). These are
ParleML's roster spec names, the names its `roster.models` setting takes, read back from the fitted models' names. This table compares what each arm ships: AutoGluon's weighted ensemble of the arm's models.

**Each family's table.** On a roster of several families (`ensemble`), one more table per family follows, from the
same fits: one row per dataset, each arm's score of its model of that family, ParleML's lift over each other arm
with the same interval and the same win, tie and loss rule (the record keeps each such model's held-out predictions
for it), and the columns that model reads; under it, the same headline of wins, ties and losses and lift over all
datasets. Each model is scored as it predicts inside its fit (ParleML's with its feature engineering attached, with no
calibration, as every arm's). A family's model in each arm:

- `autogluon`: AutoGluon's model of the family (`LightGBM_BAG_L1`, `CatBoost_BAG_L1`, ...).
- `autogluon-prep`: the same family with TabPrep inside it (`PrepLightGBM_BAG_L1`, ...). For LightGBM that is the
  Prep LightGBM, TabPrep's own configuration; for every other family it is TabPrep's generators at AutoGluon's default
  settings, a model AutoGluon does not ship.
- `parleml`: the Default template trains one model per family, and that model stands for it. Were a fit to train
  several models of one family, the one of the roster's spec of the family (`GBM:gbdt` on the `ensemble` roster)
  would stand for it, read off its name; a family with none of them, or more than one, would have no model in that fit.

A fit with no model of the family (it failed to train, say) counts as a failure of its arm on that table, a loss as a
failed fit is. The family tables show no times: ParleML plans the feature engineering of every family before training any, so
its fit time does not split by family. A one-family roster gets no family table, since its table is that family's.

The **prediction time** is measured the same way for every arm: one call of the fitted arm on the split's held-out
rows, the first after the fit, timed from the rows to the predictions, as each tool predicts by default. It includes
the arm's feature engineering (AutoGluon's TabPrep generators run inside each model's predictions, ParleML's feature
engineering inside its fitted pipeline's) and every one of the 5 bag fold models.

The **columns** of a model are those its learner (the booster, the forest, the linear model, the network) trains on,
after all of the arm's feature engineering: for the AutoGluon arms after AutoGluon's own feature generators, TabPrep's
in the TabPrep arm; for ParleML after its feature engineering. They are counted before a family's own encoding of
categories (one-hot, embeddings), the same stage for every arm. Each of a model's 5 bag fold models is counted: the
cell shows the mean over them (and over the splits), followed by the least and most when the fold models differ, as
TabPrep's can (`200 (199–201)`); the record keeps the mean, min and max of each fit. On a roster of several families
the cell names each family. Under the table, ParleML's models read a median so many times fewer (or more) columns
than each other arm's, over the family models both trained on the same splits.

**Where the harness reads AutoGluon internals.** AutoGluon 1.6.3's public API reports only how many columns a model
takes in (`model_info(...)["num_features"]`), before the model's own feature generators run, so it counts TabPrep's
LightGBM as reading the table's few columns rather than the hundreds or thousands TabPrep makes of them. The harness therefore
reads each fold model's `_features_internal`, the list of columns after those generators, for every arm alike
(`arms.fold_model_columns`). ParleML's own record of what its models read (its `feature_sets`) reads the same field.
The comparison of parleml-fe with TabPrep also reads each fold model's own feature generators
(`_model_specific_feature_generators`) for the time of its transform of the test rows (`fe_stage.fold_times`). Both reach a bag's fold
models through one function, `arms.fold_models`; when AutoGluon exposes these, those functions are the things to
replace.

- The lift on a dataset is how much lower ParleML's error is than the other arm's: 1 minus ParleML's error divided by
  the other arm's, in percent (over several splits, 1 minus the geometric mean of those ratios). The error is
  `1 - AUC` for AUC and the loss itself for log-loss and RMSE, so a lift reads the same on every task.
- The interval beside it is a 95% interval from resampling the held-out rows of every split, the same rows for
  both arms. It holds the fitted models fixed, so it does not include the noise of refitting with another seed.
- A lift whose interval lies above zero is a **win**, below zero a **loss**, across zero a **tie**. A lift over
  fewer splits than the run's others says so (`1/3 splits`). A fit that failed is a loss for its arm; a split where
  both arms failed is listed and left out, and so is a dataset where each arm failed on a split the other ran.
- Under each table, the headline against each reference: the wins, ties and losses, and the lift over all datasets,
  1 minus the geometric mean of the datasets' error ratios, with its 95% interval from resampling the datasets (as
  [above](#reading-the-table): halving and doubling cancel, and each dataset counts by its relative change). Then the
  median of how many times longer ParleML's fit and prediction took and how many times fewer (or more) columns its
  models read, each arm's median fit and prediction times and columns, and the fits to read with care: those fitted
  again after a failure, those where a model failed to train (the arm shipped without it), any ParleML
  fit that shipped two models of one family, and those that ran under 1,500 MB of free memory, where AutoGluon
  trains less.
- Last, the report names what made its numbers: each arm's settings, versions (of ParleML's packages, only those the
  arm runs) and machine. It refuses to mix records of different runs of one arm, arms trained with different
  libraries, two arms scored on different held-out rows, or records of another version of this harness, in one table.

A run writes its results files into `results/`. The results of our own runs of the parleml-fe comparisons, the ones behind
the tables of parleml.com/fe, are in [`published/fe/`](published/fe/), whose README names the file and the command
behind every table of that page. The other comparisons of this README have no results files here: a run of your own
writes them ([what `published/` holds](published/README.md)). The reports read a results file packed with gzip (`.jsonl.gz`) as they read a `.jsonl`. A results file holds every fit's
record: the score, the models that shipped, the held-out rows' labels and the
predictions for them (each value to 7 significant digits), each trained model's held-out score (`models`), the model that stands for each family (`family_models`)
and its held-out predictions (`model_test_pred`), the models that failed to train, the fit's time and memory, its
prediction time, how many columns each trained model reads (`columns`: the mean, min and max over its bag fold
models), and the versions and machine that produced them. Beside those labels they hold no column of any dataset,
raw or engineered, only how many there are: a failed fit's record keeps the exception's type, never its message.

## Licence

The benchmark scripts in this folder are under the MIT licence (`LICENSE`): copy, change and rerun them freely.
ParleML itself (`parleml-ml4`, `parleml-fe`, `parleml-mli` and the image) stays under the
[ParleML terms of use](https://parleml.com/legal/LICENSE.txt). Each dataset keeps its own licence
([above](#the-datasets)).
