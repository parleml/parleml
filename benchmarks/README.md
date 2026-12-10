# Benchmarks

ParleML builds on several open-source engines, and for classification and regression AutoGluon is the central
one. These benchmarks fit the same model families with plain AutoGluon and with ParleML, on the same public
datasets, folds, seed, CPUs and time budget, and score both on the same held-out rows. Every fit is recorded,
wins, ties and losses alike, and anyone can rerun them.

The code is short and uses only what you can install: ParleML's packages from PyPI (0.9.0 or a later 0.9 release),
AutoGluon, and the datasets from their maintainers' own mirror. The comparison of the products needs ParleML's engine,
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
  model at the same settings, on LightGBM, XGBoost, CatBoost, random forest, extra trees and the linear model (and on
  request the neural net). On LightGBM the comparison runs a second time with the tuned settings of AutoGluon's Prep
  LightGBM, where the TabPrep row is the Prep LightGBM exactly as AutoGluon ships it.
- **An AutoGluon preset with ParleML's feature engineering in front** (`compare_preset.py`,
  [below](#an-autogluon-preset-with-parlemls-feature-engineering-in-front)) compares two systems as they ship:
  AutoGluon's Best quality preset run alone, and ParleML's AutoGluon template on the same preset, which puts
  ParleML's feature engineering in front of the preset's models of the families it has feature engineering for.

A fourth script is no comparison of products. `explain_models.py`
([below](#parleml-mli-on-models-trained-without-parleml)) trains nine plain models with LightGBM, XGBoost, CatBoost,
scikit-learn, InterpretML and imodels on one public table, takes each through ParleML's interpretation library,
`parleml-mli`, and records what the library gives for it and how long it takes; then it compares the library's
rules with three common ways to get rules, at equal coverage on held-out rows. It needs `parleml-mli` alone
(`requirements-mli.txt`), which installs no modelling engine.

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
| `parleml` | ParleML as a user gets it: the Default template, which trains one model per family with feature engineering on, on the roster's models. The neural net is the exception: the Default template trains it without ParleML's feature engineering, on the declared columns with ParleML's basic and text attributes. Apart from the roster, only the engine settings held equal below change. |

The Default template is what ParleML starts from. Before training, ParleML's feature engineering plans which
attributes each family's model reads, and the template then trains one model per family, as the other arms train one.
The record of each fit says which models shipped, and the report lists any ParleML fit that shipped two models of one
family (a blend against a single model is not a comparison model against model).

So the arms compare model against model: on a one-family roster the same family reads the datasets' own columns
(`autogluon`), TabPrep's attributes (`autogluon-prep`) or ParleML's (`parleml`). On the `neural_net` roster ParleML's
neural net reads the declared columns with ParleML's basic and text attributes, without its feature engineering, so
on that roster ParleML's arm shows ParleML's preparation of the columns, not its feature engineering. Each arm ships one model per family,
trained as the same bag of folds, and whatever combines models on top is the same in every arm: AutoGluon's weighted
ensemble (over one model a no-op), shipped as AutoGluon builds it.

**What differs between the arms, family by family.** CatBoost, XGBoost, the forests, the linear model and the neural
net train at the family's default settings in all three arms, so on those rosters the arms differ only by the
attributes the models read (for the neural net, ParleML's arm reads no attributes of its feature engineering, as
above). LightGBM differs in its settings too. ParleML's LightGBM trains with the settings of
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
| `neural_net` | AutoGluon's neural net (PyTorch); in ParleML's arm without ParleML's feature engineering |
| `ensemble` | LightGBM, CatBoost, XGBoost, random forest, extra trees and the linear model |

The published comparison runs the `ensemble` roster. Every fit records, beside what the arm ships, each trained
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
CPU, even on a machine with a GPU), the libraries every model trains with, and a four-hour budget per fit, far above
what the fits need. The Default template differs on five of these (it calibrates, may
stack, ships its best single model unless the ensemble beats it by 0.5% out of fold, may transform a regression target,
and has no time limit), and AutoGluon on two (it drops a class with fewer than 10 rows, and its forests fit one
forest on every row); here they are set as above. What still differs is what the section above lists: the attributes
the models read, and on LightGBM the settings. ParleML's planning runs before the fit and, as in the product, comes
out of the same time limit; its time is in ParleML's fit time.

**Not equal, by design:** ParleML's feature engineering plans before training, so ParleML takes longer. The report shows every arm's fit time and how many times
longer ParleML took, and every arm's prediction time and the columns its models read beside it.

## The datasets

`suites/tabarena24.json`: 24 datasets of TabArena ([Erickson et al., 2025](https://arxiv.org/abs/2506.16791)), from
748 to 30,000 rows: 15 binary, 3 multiclass and 6 regression tasks, numeric and categorical. Each runs on TabArena's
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
each read under its source's own terms.

```bash
python role_tables.py suites/text5.json fake_job_postings    # where its file belongs, and whether it is there
python run.py --suite suites/text5.json --roster lightgbm
python report.py results/text5-lightgbm.jsonl
```

Both suites also run in the comparison of the library with TabPrep ([below](#parleml-fe-against-tabprep)), where
parleml-fe is told the roles as `Columns(text=..., tokens=..., codes=..., messy=...)`:

```bash
python compare_fe.py --suite suites/roles5.json --families lightgbm
python compare_fe.py --suite suites/text5.json --families lightgbm
python fe_report.py results/text5-fe.jsonl
```

A URL or another column that only ParleML's engine reads is a plain category for the library.

**Data licences:** each dataset keeps its own licence, the one its source (OpenML or the original publisher) gives it;
the [dataset card](https://huggingface.co/datasets/TabArena/BeyondArena), each dataset's OpenML page and, for
`roles5` and `text5`, each entry's `licence` and `origin` name it. The
harness downloads the files to your machine and never redistributes them; the results hold scores, not rows.

## Run it

```bash
pip install -r requirements.txt
python run.py --suite suites/tabarena24.json --roster ensemble
python report.py results/tabarena24-ensemble.jsonl
```

The defaults are the published comparison: `suites/tabarena24.json`, the `ensemble` roster, folds 0 to 2, seed 0,
every CPU and 14,400 seconds per fit, on repeat 0 of TabArena's splits. `--roster catboost` (or any roster of the
table above) trains one family alone, into its own results file (`results/tabarena24-catboost.jsonl`), and
`--roster lightgbm,catboost` both, every arm on each, into one (`results/tabarena24-lightgbm-catboost.jsonl`).
`--folds 0` runs one fold, `--datasets heloc,splice` a few datasets, `--arms autogluon,parleml` some arms. `--repeat 1`
runs another repeat of the splits (10 for the smaller tables, 3 for the rest) into its own file
(`results/tabarena24-ensemble-r1.jsonl`); the report reads several repeats together, each split once, and never
scores one arm's predictions against another split's rows. A relaunch skips the fits already recorded, failed ones
included: a failure stays a loss unless you pass `--retry-failed`, and the report lists every fit made again. A run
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
model and neural net on a few made-up rows, and run the reports, their resampling included, on made-up records. `ruff check .` lints it with the settings in `pyproject.toml`.

## parleml-fe against TabPrep

`compare_fe.py` puts ParleML's feature-engineering library, `parleml-fe`, against AutoGluon's TabPrep, each feeding
the same stock model. TabPrep is the strongest feature engineering AutoGluon ships (its Prep LightGBM is in
AutoGluon's `extreme_quality` portfolio). It needs `parleml-fe`, AutoGluon and three small packages, nothing else of
ParleML: no line of its path imports ParleML's engine (`parleml-ml4`) or looks it up.

The model families, by their names in `--families` (the names `parleml-fe` gives them too):

| Family | Model |
| --- | --- |
| `lightgbm` | LightGBM |
| `xgboost` | XGBoost |
| `catboost` | CatBoost |
| `random_forest` | random forest |
| `extra_trees` | extra trees |
| `linear` | AutoGluon's linear model |
| `neural_net` | AutoGluon's neural net (PyTorch): off unless named, `--families neural_net`. parleml-fe's attributes for the neural net are not measured: no published comparison reads them |

For every split and each family, the script makes three fits at AutoGluon's default hyperparameters, which differ
only by what the model reads. On LightGBM it makes the same three again with the Prep LightGBM's own tuned settings.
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
gives a fold model's validation a value learned from its own labels. AutoGluon's throwaway copy of the model's own
feature generators, which estimates a fold model's memory before it trains, transforms the rows with parleml-fe's
parts fitted on all training rows; nothing is fitted for it.

**The linear model and the neural net read parleml-fe's form as it is.** For these two families parleml-fe's output
is a finished form: for the linear model every number filled, robust-scaled and bounded, a number of two values mapped
to 0/1, every category one-hot coded and a 0/1 indicator per column with missing values; for the neural net the
numbers mapped to a normal shape by their quantiles, with the same one-hot columns and indicators. AutoGluon's stock
models prepare their input once more, as they prepare raw columns: the linear model standard-scales the numbers again
and scales the 0/1 columns to unit variance too, which lifts a rare level's column out of reach of its L2 penalty (on
one fold of `students` the linear model's log loss is 0.593 through AutoGluon's preparation and 0.557 reading the form
as it is). So in the `parleml-fe` row these two read the form as it is, as ParleML's own engine reads it:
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
differences free of fold-to-fold noise), no stack layer, no refit, no calibration, no GPU, the CPUs and the time
budget; AutoGluon's default hyperparameters in every arm but the three with the Prep LightGBM's settings. The model's
own feature generators (TabPrep's) run inside the model's training and its time budget; parleml-fe's one fit runs
ahead of it and is timed on its own.


```bash
pip install -r requirements-fe.txt
python compare_fe.py
python fe_report.py results/tabarena24-fe.jsonl
```

The defaults are the published comparison: `suites/tabarena24.json`, every family but the neural net, folds 0 to 2,
seed 0, every CPU and 14,400 seconds for each model's training. `--families lightgbm`, `--datasets heloc,splice`,
`--folds 0` and `--arms autogluon,autogluon-prep` narrow it (the arms with the Prep LightGBM's settings run on
LightGBM alone); `--repeat`, `--retry-failed`, `--keep-models` and `--out` work as for `run.py`, and so do the
refusals before any fit. Each fit appends one record to `results/tabarena24-fe.jsonl`: its scores, the held-out
labels and predictions, its times and memory, and the versions and machine that made it; the packages
`requirements-fe.txt` reaches are written beside it (`results/tabarena24-fe.constraints.txt`).

The neural net needs PyTorch, which `requirements-fe.txt` leaves out; install it to run that family:

```bash
pip install "torch>=2.10,<2.14"
python compare_fe.py --families neural_net
```

`requirements.txt`, which also installs ParleML's engine and PyTorch, runs this comparison too.

### Two environments

One environment runs every arm, as above. The AutoGluon arms need no ParleML at all, so they can also run where no
ParleML is installed, into a results file of their own, and the parleml-fe arms elsewhere or later, into another:

```bash
# In the first environment:
pip install -r requirements-autogluon.txt
python compare_fe.py --arms autogluon,autogluon-prep,autogluon-prep-lightgbm-raw,autogluon-prep-lightgbm     --out results/tabarena24-fe-autogluon.jsonl
# In the second, on the first one's libraries:
pip install -r requirements-fe.txt -c results/tabarena24-fe-autogluon.constraints.txt
python compare_fe.py --arms parleml-fe,parleml-fe-prep-lightgbm --out results/tabarena24-fe-parleml.jsonl
# Then, in either:
python fe_report.py results/tabarena24-fe-autogluon.jsonl results/tabarena24-fe-parleml.jsonl
```

The report compares the arms' records only on what drives the stock models' training: AutoGluon, LightGBM, XGBoost,
CatBoost, numpy, pandas and scikit-learn (and PyTorch when the neural net is among the records: install the same
PyTorch in both environments to run it), the settings and the machine. It never compares ParleML's versions, and it
refuses records whose shared libraries differ, naming them. So the AutoGluon arms' file also
outlives a parleml-fe upgrade: fit the new parleml-fe into a new file and report it with the same AutoGluon file.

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

The printed report then lists the failed fits and those that ran short of memory, and what made the numbers.
`--csv <file>` writes the tables as CSV, one line per family and arm; `--csv-datasets <file>` writes each
dataset's lifts with their intervals and verdicts, and `--csv-splits <file>` each split's lift over its datasets
(how far an average moves from one split to the next); `--fill <document>` writes them into a Markdown
document between its two marked lines, replacing what stood there:

```markdown
<!-- BEGIN feature-engineering comparison: written by the benchmark harness (fe_report.py --fill) -->
<!-- END feature-engineering comparison -->
```

so a published table is always the harness's output, never written by hand. The tables hold scores, times and column counts only.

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

The table on parleml.com is eight tables, fold 0 of each, at the default limit with 8 CPUs:

```bash
python compare_preset.py --datasets NATICUSdroid,maternal_health_risk,qsar-biodeg,hazelnut-spread-contaminant-detection,wine_quality,jm1,houses,airfoil_self_noise --cpus 8
```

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

`--csv <file>` writes the same lines to a file. A record of this comparison holds the arm's score, the held-out
labels and predictions, the model it shipped, how many models it trained, the tree share of its blend, the times,
and the versions and machine that made it. It holds no score of any single model and no column of the data.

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

**The models.** Nine families, each trained on the training rows the way its own documentation shows, at fixed plain
settings (`explain_models.FAMILIES`): LightGBM, XGBoost and CatBoost and the Explainable Boosting Machine read the
table's own columns, categories as categories; scikit-learn's random forest, gradient boosting and single tree,
imodels' RuleFit and a logistic regression read the table with one column per category value. Nothing is tuned and
no model is compared with another: the run is about the interpretation.

**What is recorded.** Each model goes through parleml-mli in the steps a user calls, each timed: the archetypes of
the positive class and the held-out evaluation (`fit_profiler`); the rules for the positive class from the two
default engines, found on the training rows and every one measured again on the held-out rows, with a verdict
there; the default explanations (partial dependence, permutation importance, a surrogate tree with its fidelity);
and the error tree, the cohorts where the model is wrong most often. A step a family does not have is recorded with
the library's message, so the table of what each family gets is written from what ran, not from a list.

**The rules against other ways to get rules.** For every model with rules, three baselines are fitted on the same
training rows (`rule_baselines.py`): a shallow decision tree fitted to the model's scores (the usual surrogate), the
same tree fitted to the labels, and RuleFit, in imodels' implementation. Each baseline is fitted at several sizes
(tree depths 3 to 6; 30 and 100 rules), every leaf or rule is a rule for the positive class, and each list is
ordered by the lower bound of its rules' precision on the training rows. Every list is then read from the top on
the held-out rows: after each rule, the rows flagged so far, their precision and their recall. Lists are compared at
equal coverage, exactly the same share of held-out rows flagged (1%, 2%, 5% and 10%), so the precision says which
list flags the better rows: when a list's next rule would pass the share, a part of that rule's new rows is taken,
at the rule's own precision on them, and a list that ends before the share has no value there. The report shows each baseline at its best size, chosen on the held-out rows, in the baselines'
favour. The model's own highest scores at the same coverage are the reference: no readable list of the same columns
is expected to beat them.

parleml-mli's sequential target rules are an ordered list and are read in their own order. Its independent target
rules are a set, so the comparison reads them twice: in the order the library reports them, and most precise first,
the order every baseline is read in. A third table reads each list until it flags 5% of the training rows and gives
the precision of those same rules on the training rows and on the held-out rows: what the rules showed where they
were found, and what they gave on new rows.

**Two rule libraries.** `python explain_models.py --rule-libraries` adds the free rule libraries that are installed
to a finished run: skope-rules (imodels' copy), which grows trees of its own on the training rows, and RuleCOSI+,
which reads the fitted model as parleml-mli does (scikit-learn's bagging, random forest and gradient boosting, and
XGBoost, LightGBM and CatBoost classifiers, on numeric columns). The pass imports no ParleML package, so it can run
in an environment of its own; RuleCOSI+ is installed from GitHub
(`pip install git+https://github.com/jobregon1212/rulecosi`). It reads each family's saved model and writes
`libraries.csv`: what each library gave and in how many seconds, or why it gave nothing for a model. Each library
works on one model in a process of its own and is stopped after 30 minutes (`--library-minutes`): a method that
combines the trees' rules may not finish on a large forest, and its row then says that it was stopped. A third
library, ruleopt, is not in the comparison, and `rule_baselines.py` says what stopped it.

**What a run writes** (`results/explain1/`, or `--out`): `models.csv` (a row per family: the model's held-out AUC,
the counts of archetypes and rules, the rules that hold up on the held-out rows, the surrogate's fidelity, the error
tree's worst cohort, how the SHAP values were computed, and the seconds of each step), `rules.csv` (every rule with its Train and Test numbers and its
verdict), `curves.csv` and `comparison.csv` (every list read from the top, and at the four coverages), `lists.csv`
(what each list is about: how many of its rules say "the positive class", what those flag together on the held-out
rows, and how many rows two of them share), `baseline_rules.csv` (the other lists' rules as text, each with its rows
and precision on both sets), `rules_apart.csv` (the most precise independent rules that share few rows with one
another), `cohorts.csv`, `archetypes.csv`, `run.json` (the versions and the machine) and each family's saved model and result
(`<family>.model.joblib`, `<family>.result.joblib`). These files name the table's own public columns, in rules and
cohorts; they hold no row of it. `explain_report.py` prints the tables and writes `report/`: a page per family with the library's own
figures (the rules, the archetypes, the error tree, a tree of the model with the rows of each class in every leaf,
the surrogate, the columns' effects, the held-out evaluation). The tree drawings need Graphviz's `dot`.

`--families lightgbm,catboost` runs some families; a relaunch skips those already recorded, `--again` runs the
named families again in place of what the folder holds of them, and a relaunch with another setting, version or
machine into the same folder is refused. `--max-rows 5000` runs on a seeded sample of
the training rows for a quick look. The run's own checks: `python -m pytest test_explain.py`.

**Limits to read the results with.** One table and one split: the counts are an example, not an average over
datasets. Rules need a binary target. Of the nine families, the linear model, the Explainable Boosting Machine and
RuleFit have no tree to take rules from, and their pages say so. A scikit-learn `Pipeline` is not one of the nine:
parleml-mli explains it through its model-agnostic path, without archetypes in the model's own space or rules.
The shap library explains a scikit-learn forest one row at a time, and exact SHAP values of this random forest for
every training row would take hours: parleml-mli computes them for a sample of the positive rows, its default when
the estimate is above ten minutes, and `models.csv` says for how many. RuleCOSI+ reads numeric columns, so it runs
on the families trained on one column per category value and not on LightGBM, XGBoost and CatBoost as they are
trained here, on the categories themselves.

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
LightGBM as reading the table's few columns rather than the hundreds TabPrep makes of them. The harness therefore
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

A run writes its results files into `results/`. No results files ship in this repository: the tables on parleml.com
are the reports of our own runs of these comparisons, and a rerun writes its own. A results file holds every fit's
record: the score, the models that shipped, the held-out
predictions (each value to 7 significant digits), each trained model's held-out score (`models`), the model that stands for each family (`family_models`)
and its held-out predictions (`model_test_pred`), the models that failed to train, the fit's time and memory, its
prediction time, how many columns each trained model reads (`columns`: the mean, min and max over its bag fold
models), and the versions and machine that produced them. They hold no column of any dataset,
raw or engineered, only how many there are: a failed fit's record keeps the exception's type, never its message.

## Licence

The benchmark scripts in this folder are under the MIT licence (`LICENSE`): copy, change and rerun them freely.
ParleML itself (`parleml-ml4`, `parleml-fe`, `parleml-mli` and the image) stays under the
[ParleML terms of use](https://parleml.com/legal/LICENSE.txt). Each dataset keeps its own licence
([above](#the-datasets)).
