# SPDX-License-Identifier: MIT
"""AutoGluon's best_quality on one table under a time limit, one of four ways, with AutoGluon's own log on and its
board of models saved: the fits behind the table of the Best quality check on parleml.com/fe.

    python preset_hour_check.py <code root> <arm> <dataset> <time limit, s> <out folder> [--cpus 8]
                                [--cache <folder of downloaded tables>] [--log <file>]

    alone        AutoGluon run alone
    autogluon    ParleML's AutoGluon template, roster.autogluon_preparation="autogluon"
    parleml      the same template, roster.autogluon_preparation="parleml"
    parleml_fe   the same template, feature engineering in front (the template's default)

``<code root>`` is this folder (``.`` when you run from it), where the installed packages run
(``python preset_hour_check.py . alone maternal_health_risk 3600 results/maternal-alone60``); under a tree that holds
this folder as ``delivery/public-repo/benchmarks`` it is the tree's root, whose code then runs. Each arm is one
process, fold 0 of a TabArena table, 8 CPUs unless ``--cpus`` says otherwise. Its log is the process's output, or
the file ``--log`` names: everything the process and the processes it starts print goes there, and one closing line
still reaches the screen. It writes
<out>/<arm>.json: the seconds of the whole fit, the seconds of feature engineering's planning, how many models
trained, the weights of the blends, and per model its name, stack level, fit seconds, fit order and its score on the
validation and on the test rows. The fitted predictor stays in <out>/model-<arm>, which preset_hour_table.py reads.

The time limit is ``engine.time_limit``. Under a preset it is the time of the preset's own models: feature
engineering's planning comes before it, and with feature engineering in front AutoGluon's training gets 1.5 times it
(``PRESET_FE_TIME_FACTOR``). So 3600 gives AutoGluon alone its hour and the template its default.
"""
import argparse
import contextlib
import json
import os
import sys
import time
import warnings
from importlib import metadata
from pathlib import Path

from preset_hour_places import is_checkout, places

warnings.filterwarnings("ignore")
parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
parser.add_argument("root", type=Path)
parser.add_argument("arm", choices=("alone", "autogluon", "parleml", "parleml_fe"))
parser.add_argument("dataset")
parser.add_argument("limit", type=int)
parser.add_argument("out", type=Path)
parser.add_argument("--cpus", type=int, default=8)
parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "parleml-bench")
parser.add_argument("--log", type=Path)
args = parser.parse_args()
root, arm, dataset, limit, out = args.root.resolve(), args.arm, args.dataset, args.limit, args.out
out.mkdir(parents=True, exist_ok=True)
screen = sys.stdout
if args.log is not None:
    # The process's two streams, and those of every process it starts, go to the file; the screen keeps one line.
    screen = os.fdopen(os.dup(1), "w", encoding="utf-8", errors="replace")
    with open(args.log, "ab") as handle:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(handle.fileno(), 1)
        os.dup2(handle.fileno(), 2)
folders, suite_file = places(root)
for folder in folders:
    sys.path.insert(0, str(folder))

import arms  # noqa: E402
import tabarena  # noqa: E402

suite = json.loads(suite_file.read_text("utf-8"))
entry = next(e for e in suite["datasets"] if e["name"] == dataset)
split = tabarena.load(entry, 0, args.cache)
path = str(out / f"model-{arm}")
started = time.perf_counter()
planning = None
if arm == "alone":
    from autogluon.tabular import TabularPredictor

    predictor = TabularPredictor(label=split.target, problem_type=split.task,
                                 eval_metric=arms.METRIC_NAMES[split.metric][0], path=path, verbosity=2,
                                 learner_kwargs={"random_state": 0})
    predictor.fit(split.train, presets="best_quality", num_cpus=args.cpus, num_gpus=0, time_limit=limit)
else:
    import parleml_ml4
    from parleml_ml4 import Tasks
    from parleml_ml4.config import presets
    from parleml_ml4.contracts.metrics import EvalMetric

    if is_checkout(root):       # the checkout's own code must be the code that runs, not another install
        assert str(root).lower() in parleml_ml4.__file__.lower(), parleml_ml4.__file__
    cfg = presets.autogluon("best_quality")
    cfg.roster.autogluon_preparation = arm
    cfg.ml_task = Tasks[arms.TASKS[split.task]]
    cfg.eval_metric = EvalMetric[arms.METRIC_NAMES[split.metric][1]]
    cfg.data.target_column = split.target
    cfg.data.num_features = list(split.numeric)
    cfg.data.cat_features = list(split.categorical)
    cfg.data.time_domain = list(split.dates)
    cfg.execution.seed, cfg.execution.n_jobs, cfg.execution.device = 0, args.cpus, "cpu"
    cfg.engine.verbosity = 2
    cfg.engine.time_limit = limit
    pipeline = parleml_ml4.AutoSupervised(cfg).fit(split.train, path=path)
    predictor = pipeline.predictor
    costs = getattr(pipeline, "planning_costs", None)
    planning = None if costs is None else round(float(costs.seconds), 1)
fit_s = time.perf_counter() - started
board = predictor.leaderboard(silent=True)
models = [{"model": str(r["model"]), "level": int(r["stack_level"]), "fit_s": round(float(r["fit_time_marginal"]), 2),
           "order": int(r["fit_order"]), "val": None if r["score_val"] != r["score_val"] else float(r["score_val"])}
          for _, r in board.sort_values("fit_order").iterrows()]
# Each model's score on the raw test rows, as pipeline.predict_proba passes them: the predictor prepares them itself,
# and the template's models with feature engineering read their fitted parts from the predictor's store.
try:
    if arm == "alone":
        store = contextlib.nullcontext()
    else:
        from parleml_ml4.engine import fe_bridge

        store = fe_bridge.attached(predictor)
    with store:
        on_test = {str(r["model"]): float(r["score_test"])
                   for _, r in predictor.leaderboard(split.test, silent=True).iterrows()}
    for m in models:
        m["test"] = on_test.get(m["model"])
    test_error = None
except Exception as error:  # noqa: BLE001 - the board of validation scores is still written
    test_error = repr(error)[:600]
# A regression's final score comes from the predictions a user gets, in the target's own units: AutoGluon's for the
# preset alone, the pipeline's for the template (it may train on a transformed target, which the predictor's own
# board then scores in the transformed units). The predictions are kept beside the record for preset_hour_table.py.
final_test = None
if split.task == "regression":
    import numpy as np

    x_test = split.test.drop(columns=[split.target])
    predicted = np.asarray(predictor.predict(x_test) if arm == "alone" else pipeline.predict(x_test), dtype=float)
    np.save(out / f"{arm}.test_pred.npy", predicted)
    truth = split.test[split.target].to_numpy(dtype=float)
    final_test = {"metric": "rmse", "value": float(np.sqrt(np.mean((truth - predicted) ** 2)))}
weights = {}
for name in predictor.model_names():
    if name.startswith("WeightedEnsemble"):
        try:
            weights[name] = {str(k): round(float(v), 4)
                             for k, v in predictor._trainer.load_model(name)._get_model_weights().items()}
        except Exception as error:  # noqa: BLE001 - a model without weights is recorded as what it said
            weights[name] = repr(error)[:300]
# The seconds AutoGluon's training had: the limit itself for AutoGluon alone, and what the template makes of it.
training = float(limit)
if arm != "alone":
    try:
        from parleml_ml4.contracts.autogluon_presets import preset_training_seconds

        training = float(preset_training_seconds(limit, feature_engineering=arm == "parleml_fe"))
    except ImportError:  # a copy of the code from before the factor: the limit is the training time
        pass
packages = ("autogluon.tabular",) if arm == "alone" else ("autogluon.tabular", "parleml-ml4", "parleml-fe")
record = {"arm": arm, "dataset": dataset, "time_limit": limit, "training_s": training, "fit_s": round(fit_s, 1),
          "cpus": args.cpus, "versions": {name: metadata.version(name) for name in packages},
          "planning_s": planning,
          "models": len(models), "fit_seconds_summed": round(sum(m["fit_s"] for m in models), 1),
          "by_level": {str(level): sum(m["level"] == level for m in models)
                       for level in sorted({m["level"] for m in models})},
          "best": str(predictor.model_best), "test_scores_error": test_error, "final_test": final_test,
          "weights": weights, "board": models}
(out / f"{arm}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
print(f"{arm}: {fit_s:.0f} s in all, {len(models)} models, {record['fit_seconds_summed']} s of model fits summed, "
      f"levels {record['by_level']}, planning {planning}", file=screen, flush=True)
