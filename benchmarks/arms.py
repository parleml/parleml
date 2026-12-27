# SPDX-License-Identifier: MIT
"""The arms: what is compared, and how each one is fitted.

Every arm trains the same model families on the same rows, with the same bag folds (drawn with the same seed), CPU
count and time budget, and is scored on the same held-out rows:

``autogluon``
    AutoGluon's ``TabularPredictor`` with the roster's models at AutoGluon's defaults.
``autogluon-prep``
    The same models reading AutoGluon's TabPrep attributes: AutoGluon's TabPrep feature generators run inside each
    model, as in AutoGluon's Prep LightGBM, the strongest feature engineering AutoGluon ships. For LightGBM it is that
    Prep LightGBM itself, the first LightGBM of AutoGluon's 2026-08 commercial portfolio (its ``extreme_quality``
    preset), settings included. Every other family keeps AutoGluon's default settings and runs the same generators,
    with the same draws (:func:`candidate_stage`): XGBoost and the forests as the Prep LightGBM does, the raw categories
    leaving the model's input once TabPrep has encoded them; CatBoost, the linear model and the neural net with the
    raw categories kept beside TabPrep's attributes, since they read categories themselves (CatBoost's own encoding,
    one-hot, embeddings), as ParleML's models of those families do.
``parleml``
    ParleML (``parleml-ml4``) as a user gets it: the Default template (``presets.default()``), feature engineering on,
    over the benchmark's models. The template trains one model per family, as the other arms do, on its own set of
    attributes: before training, ParleML's feature engineering plans which attributes the model reads. The report
    lists any fit that shipped two models of one family.

Every arm hands back each trained model's own predictions (:attr:`Fitted.per_model`: AutoGluon's public
``predict_multi`` / ``predict_proba_multi``, ParleML's public ``predict_by_model``) and the model that stands for each
family (:func:`family_models`), so one run of the ``ensemble`` roster compares the shipped weighted ensembles and each
family's model on its own.

Each arm thus compares model against model: on a one-family roster the same family reads the declared columns
(``autogluon``), TabPrep's attributes (``autogluon-prep``) or ParleML's (``parleml``), and whatever combines
models on top is the same in every arm: AutoGluon's weighted ensemble (over one model a no-op), shipped as AutoGluon
builds it.
CatBoost, XGBoost, the forests, the linear model and the neural net train at the family's default settings in every
arm. LightGBM does not: ParleML's LightGBM (its ``GBM:interactions``, the one model of the family) trains with the Prep
LightGBM's settings, as the ``autogluon-prep`` arm's LightGBM does, while the ``autogluon`` arm trains AutoGluon's
default LightGBM. So against ``autogluon`` the LightGBM comparison is product against product, settings and
attributes together; against ``autogluon-prep`` the settings are equal and only the attributes differ.

The comparison of parleml-fe with TabPrep (:mod:`compare_fe`) trains each one-family roster's model at AutoGluon's
default hyperparameters in three of its arms:

* on the raw columns (the ``autogluon`` arm's models);
* with TabPrep's feature generators inside them (:func:`with_tabprep`, LightGBM included: TabPrep contributes its
  generators only, not the Prep LightGBM's tuned settings);
* reading parleml-fe, fitted once ahead of them (:mod:`fe_stage`; the linear model and the neural net then read
  parleml-fe's output as it is, :data:`fe_stage.FORMED`).

On LightGBM the same three run again with the Prep LightGBM's own settings (:func:`prep_lightgbm_settings`): on the
raw columns, with TabPrep's generators (the Prep LightGBM as AutoGluon ships it, :func:`prep_lightgbm`) and with
parleml-fe. It hands every arm one split of the training rows into bag folds (:func:`bag_folds`), so every arm's bag
trains on the same folds. It needs parleml-fe, never ``parleml-ml4``: none of the functions it calls imports ParleML's
engine or reads its metadata.

Held equal (:func:`autogluon_settings`, :func:`parleml_settings`; for ParleML they replace the Default template's):
one bag set of :data:`BAG_FOLDS` folds, no stack layer, no refit on all rows, no post-fit calibration (so the arms
differ by what they do with the data, not by how their probabilities are rescaled afterwards), the weighted ensemble
shipped as AutoGluon builds it (ParleML's ensemble gate, which may ship the best single model instead, is off), every
class kept however few rows it has (AutoGluon's ``label_count_threshold`` at 1, ParleML's default; AutoGluon drops a
class under 10 rows by default), every fold model trained on four fifths of the rows (AutoGluon's forests otherwise fit
one forest on every row and read its out-of-bag predictions: :data:`FOLD_FORESTS`), the target as given (the Default
template may train its models on a transformed regression target, which AutoGluon never does), the seed, the CPU
count, no GPU (AutoGluon's ``num_gpus`` at 0, ParleML's ``execution.device`` at ``"cpu"``) and the time budget. With
these held equal, the arms differ by the attributes the models read and, on LightGBM, by the settings above.
Everything else is the Default template as it ships.
"""
from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import metadata
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from recording import installed
from tabarena import Split

if TYPE_CHECKING:
    from autogluon.tabular import TabularPredictor
    from parleml_ml4 import Ml4Config

__all__ = ["ARMS", "AUTOGLUON_VERSION", "BAG_FOLDS", "FOLD_COLUMN", "FOLD_FORESTS", "PARLEML_ARMS",
           "PARLEML_MIN_VERSION", "PARLEML_NEXT_RELEASE", "PREP_LIGHTGBM_ARMS", "READS_RAW_CATEGORIES", "ROSTERS",
           "TORCH_REQUIREMENT", "Fitted", "Roster", "autogluon_settings",
           "bag_folds", "by_model", "candidate_stage", "class_matrix", "column_summary", "family_models",
           "family_of_model", "fit", "fold_model_columns", "fold_models", "fold_splits", "hyperparameters",
           "model_columns", "model_predictions", "parleml_settings", "predictions", "prep_lightgbm",
           "prep_lightgbm_settings", "require", "spec_of", "train_autogluon", "with_tabprep"]

#: Bag folds of every arm (one bag set).
BAG_FOLDS = 5
#: The column that hands AutoGluon each training row's bag fold when the folds are given (:func:`train_autogluon`):
#: passed as ``TabularPredictor(groups=...)``, it makes AutoGluon bag on exactly those folds, each bag child holding
#: out one, and AutoGluon never reads it as an input.
FOLD_COLUMN = "__bag_fold__"
#: The arms of the comparison with ParleML, in the order a suite runs them on each split: what a run fits unless
#: told other arms.
ARMS = ("autogluon", "autogluon-prep", "parleml")
#: The first ParleML release (``parleml-ml4``, and ``parleml-fe`` for :mod:`compare_fe`) this harness runs, and the
#: first it does not: ``requirements.txt`` and ``requirements-fe.txt`` ask for the same range. Every release of the
#: range runs every table: a declared domain the installed parleml-fe has no role for reaches it as a category, and
#: the record says so (:func:`role_tables.library_split`).
PARLEML_MIN_VERSION = "0.9.0"
PARLEML_NEXT_RELEASE = "0.10"
#: The AutoGluon release every arm trains with (``requirements.txt`` pins the same).
AUTOGLUON_VERSION = "1.6.3"
#: Our metric names -> AutoGluon's scorer and ParleML's ``EvalMetric`` member.
METRIC_NAMES = {"auc": ("roc_auc", "auc"), "logloss": ("log_loss", "logloss"),
                "rmse": ("root_mean_squared_error", "rmse")}
TASKS = {"binary": "BINARY_CLASSIFICATION", "multiclass": "MULTICLASS_CLASSIFICATION", "regression": "REGRESSION"}
#: AutoGluon's name for each family's model, the start of every fitted model's name (``LightGBM_BAG_L1``).
AUTOGLUON_NAMES = {"GBM": "LightGBM", "CAT": "CatBoost", "XGB": "XGBoost", "RF": "RandomForest", "XT": "ExtraTrees",
                   "LR": "LinearModel", "NN_TORCH": "NeuralNetTorch"}
#: AutoGluon's forests bagged as every other model: five fold models, each on four fifths of the rows. By default
#: AutoGluon fits one forest on every row and reads its out-of-bag predictions instead (``use_child_oof``), which
#: ParleML's forests cannot do (a target encoding inside the model would make those predictions dishonest), so the
#: shortcut is off in every arm.
FOLD_FORESTS: dict[str, Any] = {"ag_args_ensemble": {"use_child_oof": False}}
#: The families that read categories themselves: their TabPrep arm keeps the raw categories (:func:`candidate_stage`).
READS_RAW_CATEGORIES = ("CAT", "LR", "NN_TORCH")
#: AutoGluon's key for the feature generators a model runs on its own input, fitted again by each bag fold model on
#: its own training rows.
FEATURE_STAGE_KEY = "ag.model_specific_feature_generator_kwargs"
#: The arms that read AutoGluon's Prep LightGBM from its portfolio (:func:`prep_lightgbm`), its generators or its
#: settings: those of this module and of :mod:`compare_fe`.
PREP_LIGHTGBM_ARMS = ("autogluon-prep", "autogluon-prep-lightgbm", "autogluon-prep-lightgbm-raw",
                      "parleml-fe-prep-lightgbm")
#: The ParleML package each arm that runs ParleML needs, the arms of this module and of :mod:`compare_fe`.
PARLEML_ARMS = {"parleml": "parleml-ml4", "parleml-fe": "parleml-fe", "parleml-fe-prep-lightgbm": "parleml-fe",
                "parleml-fe-variant": "parleml-fe"}
#: The families whose AutoGluon model needs PyTorch, which AutoGluon installs only with its neural-net extras.
NEEDS_TORCH = ("NN_TORCH",)
#: The PyTorch release range every requirements file installs (``requirements.txt``, ``requirements-autogluon.txt``,
#: ``requirements-fe.txt``) for AutoGluon's neural net.
TORCH_REQUIREMENT = "torch>=2.10,<2.14"
#: numpy's ``RandomState`` takes a seed in ``[0, 2**32)``.
SEED_SPAN = 2**32

#: AutoGluon's ``hyperparameters``: each model's key (``"GBM"``), or its class for a model AutoGluon does not name
#: (:data:`fe_stage.FORMED`), and the settings of each of its models.
Hyperparameters = dict[str | type, list[dict[str, Any]]]


@dataclass(frozen=True)
class Roster:
    """The models an evaluation trains: AutoGluon's hyperparameter keys, and the same models as ParleML specs."""

    autogluon: Mapping[str, list[dict[str, Any]]]
    parleml: tuple[str, ...]

    def parleml_models(self) -> list[str]:
        """The ParleML models the arm names: the roster's models (feature engineering trains each on its own set of
        attributes)."""
        return list(self.parleml)


ROSTERS: dict[str, Roster] = {
    "lightgbm": Roster({"GBM": [{}]}, ("GBM:gbdt",)),
    "catboost": Roster({"CAT": [{}]}, ("CAT:symmetric",)),
    "xgboost": Roster({"XGB": [{}]}, ("XGB:gbtree",)),
    "random_forest": Roster({"RF": [FOLD_FORESTS]}, ("RF",)),
    "extra_trees": Roster({"XT": [FOLD_FORESTS]}, ("XT",)),
    "linear": Roster({"LR": [{}]}, ("LR",)),
    "neural_net": Roster({"NN_TORCH": [{}]}, ("NN_TORCH",)),
    "ensemble": Roster({"GBM": [{}], "CAT": [{}], "XGB": [{}], "RF": [FOLD_FORESTS], "XT": [FOLD_FORESTS], "LR": [{}]},
                       ("GBM:gbdt", "CAT:symmetric", "XGB:gbtree", "RF", "XT", "LR")),
}


@dataclass
class Fitted:
    """A fitted arm: its predictions on new rows, the fitted object (AutoGluon's ``TabularPredictor``, or ParleML's
    fitted pipeline), each trained model's own predictions in the form :func:`predictions` gives (:func:`by_model`),
    what it reports (among it ``family_models``, :func:`family_models`), and the columns each trained model reads
    (:func:`model_columns`), read once the predictions are timed."""

    predict: Callable[[pd.DataFrame], np.ndarray]
    model: Any
    per_model: Callable[[pd.DataFrame], dict[str, np.ndarray]]
    details: dict[str, Any] = field(default_factory=dict)
    columns: Callable[[], dict[str, dict[str, Any]]] | None = None


def require(arms: Sequence[str], rosters: Sequence[Roster] = (), requirements: str = "requirements.txt") -> None:
    """Stop before any fit when a tool the arms or the rosters' models need is missing or of another version, rather
    than record every fit as a failure, naming the comparison's ``requirements`` file to install. Only the ParleML
    packages the arms run are looked up (:data:`PARLEML_ARMS`): the parleml-fe arms of :mod:`compare_fe` need
    parleml-fe alone, and ``parleml-ml4``'s pin on it is read for ParleML's arm only."""
    install = f"Install the benchmark's requirements: pip install -r {requirements}"
    autogluon = installed("autogluon.tabular")
    if autogluon is None:
        raise SystemExit(f"AutoGluon (autogluon.tabular) is not installed. {install}")
    if autogluon != AUTOGLUON_VERSION:
        raise SystemExit(f"AutoGluon {autogluon} is installed; this benchmark trains with {AUTOGLUON_VERSION}. "
                         f"{install}")
    if set(PREP_LIGHTGBM_ARMS) & set(arms):
        try:
            prep_lightgbm(0)
        except (ImportError, KeyError, IndexError) as exc:
            raise SystemExit(f"AutoGluon {autogluon} ships no Prep LightGBM ({exc}). {install}") from exc
    torch = sorted({f for roster in rosters for f in roster.autogluon if f in NEEDS_TORCH})
    if torch and installed("torch") is None:
        raise SystemExit(f"AutoGluon's {', '.join(AUTOGLUON_NAMES[f] for f in torch)} needs PyTorch, which is not "
                         f"installed: pip install \"{TORCH_REQUIREMENT}\"")
    for package in dict.fromkeys(PARLEML_ARMS[arm] for arm in arms if arm in PARLEML_ARMS):
        _require_release(package, install)
    if "parleml" in arms:
        _require_pinned_fe(install)


def _require_release(package: str, install: str) -> None:
    """Stop unless ``package`` is installed at a release this harness runs (:data:`PARLEML_MIN_VERSION` up to, not
    including, :data:`PARLEML_NEXT_RELEASE`)."""
    from packaging.version import Version

    version = installed(package)
    if version is None:
        raise SystemExit(f"{package} is not installed. {install}")
    if Version(version) < Version(PARLEML_MIN_VERSION):
        raise SystemExit(f"{package} {version} is older than this benchmark needs ({PARLEML_MIN_VERSION}). {install}")
    if Version(Version(version).base_version) >= Version(PARLEML_NEXT_RELEASE):
        raise SystemExit(f"{package} {version} is newer than this benchmark runs (before {PARLEML_NEXT_RELEASE}): use "
                         f"the benchmark of its release. {install}")


def _require_pinned_fe(install: str) -> None:
    """Stop unless the installed ``parleml-fe`` is the release ``parleml-ml4`` asks for."""
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    wanted = next((r for r in map(Requirement, _requires("parleml-ml4")) if canonicalize_name(r.name) == "parleml-fe"),
                  None)
    fe_version = installed("parleml-fe")
    if wanted is not None and (fe_version is None or not wanted.specifier.contains(fe_version, prereleases=True)):
        found = f"parleml-fe {fe_version} is installed" if fe_version else "parleml-fe is not installed"
        raise SystemExit(f"parleml-ml4 asks for parleml-fe{wanted.specifier}, and {found}. {install}")


def _requires(package: str) -> list[str]:
    """The requirements ``package`` declares, as written in its metadata; none when it is not installed."""
    try:
        return list(metadata.requires(package) or ())
    except metadata.PackageNotFoundError:
        return []


def fit(arm: str, roster: Roster, split: Split, *, path: str, seed: int, cpus: int, time_limit: int,
        settings: Mapping[str, Any] | None = None) -> Fitted:
    """Fit ``arm`` on ``split``'s training rows. ``settings`` are ParleML settings that declare the table's column
    roles (a suite with roles, :func:`role_tables.role_settings`): what a user declares in the Columns tab. The
    AutoGluon arms take none: they read the same columns and infer their types themselves."""
    if arm == "parleml":
        return _fit_parleml(roster, split, path=path, seed=seed, cpus=cpus, time_limit=time_limit,
                            settings=settings or {})
    if settings:
        raise ValueError(f"the arm {arm!r} takes no ParleML settings")
    return _fit_autogluon(hyperparameters(arm, roster, seed), split, path=path, seed=seed, cpus=cpus,
                          time_limit=time_limit)


def hyperparameters(arm: str, roster: Roster, seed: int) -> Hyperparameters:
    """The models an AutoGluon arm of the comparison with ParleML trains, as AutoGluon's ``hyperparameters``: the
    roster's models at AutoGluon's defaults, and for ``autogluon-prep`` the same models with TabPrep inside them
    (:func:`with_tabprep`), LightGBM as the Prep LightGBM itself (:func:`prep_lightgbm`), since ParleML's LightGBM
    (its ``GBM:interactions``, one per family) trains with the Prep LightGBM's settings too."""
    if arm != "autogluon-prep":
        return copy.deepcopy({k: list(v) for k, v in roster.autogluon.items()})
    return {family: [prep_lightgbm(seed)] if family == "GBM" else models
            for family, models in with_tabprep(roster, seed).items()}


def with_tabprep(roster: Roster, seed: int) -> Hyperparameters:
    """The roster's models at AutoGluon's default hyperparameters, each running AutoGluon's TabPrep feature generators
    on its input (:func:`candidate_stage`): the raw categories leave once TabPrep has encoded them, except for the
    families that read categories themselves (:data:`READS_RAW_CATEGORIES`)."""
    return {family: [{**model, "ag_args": {**model.get("ag_args", {}), "name_prefix": "Prep"},
                      FEATURE_STAGE_KEY: candidate_stage(seed, keep_raw_categories=family in READS_RAW_CATEGORIES)}
                     for model in copy.deepcopy(models)]
            for family, models in roster.autogluon.items()}


def prep_lightgbm(seed: int) -> dict[str, Any]:
    """AutoGluon's Prep LightGBM, as its 2026-08 commercial portfolio ships it, with ``seed`` added to every
    ``random_state`` of its feature generators (seed 0 keeps the portfolio's own draws), so every arm that runs
    TabPrep (:func:`candidate_stage`) draws the same generators at any seed."""
    from autogluon.tabular.configs.zeroshot.zeroshot_portfolio_commercial_2026_08_05 import (
        hyperparameter_portfolio_commercial_2026_08_05 as portfolio,
    )

    model = copy.deepcopy(portfolio["GBM"][0])
    if seed:
        _add_seed(model[FEATURE_STAGE_KEY], seed)
    return model


def prep_lightgbm_settings(seed: int) -> dict[str, Any]:
    """The Prep LightGBM's own settings (:func:`prep_lightgbm`) without its feature generators: its tuned
    hyperparameters (few leaves, a small learning rate, extra trees, L1 and L2 penalties, ...), its seed varied across
    the folds and its name, on whatever columns it is handed."""
    model = prep_lightgbm(seed)
    del model[FEATURE_STAGE_KEY]
    return model


def candidate_stage(seed: int, *, keep_raw_categories: bool) -> dict[str, Any]:
    """AutoGluon's TabPrep generators as the Prep LightGBM runs them (:func:`prep_lightgbm`, the same draws at every
    seed), for another family's model. With ``keep_raw_categories`` the rule that drops the raw categories once TabPrep
    has encoded them is left out, so a model that reads categories itself still gets them."""
    stage = copy.deepcopy(prep_lightgbm(seed)[FEATURE_STAGE_KEY])
    if keep_raw_categories:
        stage.pop("passthrough_types", None)
    return stage


def _add_seed(spec: Any, seed: int) -> None:
    if isinstance(spec, dict):
        for key, value in spec.items():
            if key == "random_state" and isinstance(value, int):
                spec[key] = (value + seed) % SEED_SPAN
            else:
                _add_seed(value, seed)
    elif isinstance(spec, list):
        for item in spec:
            _add_seed(item, seed)


def bag_folds(y: pd.Series, task: str, seed: int) -> np.ndarray:
    """One split of the training rows into :data:`BAG_FOLDS` shuffled folds, drawn with ``seed``: each row's fold,
    ``0`` to ``BAG_FOLDS - 1``. Stratified by the class for a classification label whose largest class has a row for
    every fold, plain for a regression target, as parleml-fe draws its random folds."""
    from sklearn.model_selection import KFold, StratifiedKFold

    labels = np.asarray(y)
    stratified = task != "regression" and int(pd.Series(labels).value_counts().max()) >= BAG_FOLDS
    splitter = (StratifiedKFold if stratified else KFold)(n_splits=BAG_FOLDS, shuffle=True, random_state=seed)
    folds = np.empty(len(labels), dtype=np.int64)
    for k, (_, held) in enumerate(splitter.split(np.zeros(len(labels)), labels)):
        folds[held] = k
    return folds


def fold_splits(folds: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """The folds of :func:`bag_folds` as positional ``(train, held)`` pairs, fold 0 first."""
    return [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in range(int(folds.max()) + 1)]


def autogluon_settings(*, seed: int, cpus: int, time_limit: int,
                       gpus: int | str = 0) -> tuple[dict[str, Any], dict[str, Any]]:
    """The settings the AutoGluon arms hold equal: ``TabularPredictor``'s and ``fit``'s arguments beside the data, the
    metric and the models. No GPU (``gpus`` 0), but for a reference model that needs one (:mod:`compare_fe`), which
    passes AutoGluon's own default, ``"auto"``."""
    predictor = {"learner_kwargs": {"random_state": seed,                 # the bag folds' draw
                                    "label_count_threshold": 1}}          # every class kept
    fitting = {"num_bag_folds": BAG_FOLDS, "num_bag_sets": 1, "num_stack_levels": 0, "dynamic_stacking": False,
               "calibrate": False, "time_limit": time_limit, "num_cpus": cpus, "num_gpus": gpus,
               # The bag folds fitted one after another in this process, on every machine alike (with Ray installed
               # AutoGluon would fit them in worker processes, where parleml-fe's fit ahead is not).
               "ag_args_ensemble": {"model_random_seed": seed, "fold_fitting_strategy": "sequential_local"}}
    return predictor, fitting


def parleml_settings(roster: Roster, split: Split, *, seed: int, cpus: int, time_limit: int) -> dict[str, Any]:
    """Every setting the ParleML arm puts on the Default template, by its dotted name: the task's and the roster's,
    then the ones held equal across the arms."""
    from parleml_ml4 import Tasks
    from parleml_ml4.contracts.metrics import EvalMetric

    return {
        "ml_task": Tasks[TASKS[split.task]], "eval_metric": EvalMetric[METRIC_NAMES[split.metric][1]],
        "data.target_column": split.target, "data.num_features": list(split.numeric),
        "data.cat_features": list(split.categorical), "data.time_domain": list(split.dates),
        "roster.models": roster.parleml_models(),
        # Held equal across the arms.
        "engine.num_bag_folds": BAG_FOLDS, "engine.num_bag_sets": 1, "engine.num_stack_levels": 0,
        "engine.dynamic_stacking": False, "engine.refit_full": False, "engine.set_best_to_refit_full": False,
        "engine.ensemble_advantage_margin": 0.0,          # the weighted ensemble ships as AutoGluon builds it
        "engine.time_limit": time_limit, "engine.verbosity": 0,
        "calibration.apply_at_predict_time": False,
        "target_transform.enable_target_transform_tuning": False,   # the target as given, as AutoGluon trains on it
        "execution.seed": seed, "execution.n_jobs": cpus, "execution.device": "cpu",
    }


def spec_of(name: str, specs: Sequence[str]) -> str | None:
    """The roster spec a fitted ParleML model's AutoGluon name carries, against the run's roster ``specs``
    (``LightGBM_BAG_L1`` -> ``GBM:interactions`` on the roster ``("GBM:interactions",)``), read with ParleML's own
    variant suffixes: the longest suffix that marks the name, else the family's spec without one, else the family's
    only spec; ``None`` for a name of no roster family (an ensemble)."""
    from parleml_ml4.config.roster import family_of, name_suffix_of

    family = next((f for f, prefix in AUTOGLUON_NAMES.items() if name.startswith(f"{prefix}_")), None)
    mine = [s for s in specs if family_of(s) == family]
    marked = [s for s in mine if name_suffix_of(s) and f"{name_suffix_of(s)}_" in name]
    return max(marked, key=lambda s: len(name_suffix_of(s)), default=None) or next(
        (s for s in mine if not name_suffix_of(s)), None) or (mine[0] if len(mine) == 1 else None)


def _fit_autogluon(models: Hyperparameters, split: Split, *, path: str, seed: int, cpus: int,
                   time_limit: int) -> Fitted:
    predictor = train_autogluon(models, split, split.train, path=path, seed=seed, cpus=cpus, time_limit=time_limit)
    details = {"shipped": predictor.model_best, "family_models": family_models(predictor.model_names()),
               "model_failures": _model_failures(predictor)}
    return Fitted(predict=lambda X: predictions(predictor, X, split), model=predictor, details=details,
                  per_model=lambda X: model_predictions(predictor, X, split), columns=lambda: model_columns(predictor))


def train_autogluon(models: Hyperparameters, split: Split, train: pd.DataFrame, *, path: str, seed: int, cpus: int,
                    time_limit: int, folds: np.ndarray | None = None, gpus: int | str = 0) -> TabularPredictor:
    """AutoGluon's ``TabularPredictor`` trained on ``train`` (``split``'s training rows, in the columns the models
    read) with the settings every AutoGluon arm holds equal (``gpus`` as :func:`autogluon_settings` takes it); bagged
    on ``folds`` (each row's fold, :func:`bag_folds`) when given, else on the folds AutoGluon draws with the seed."""
    from autogluon.tabular import TabularPredictor

    held_predictor, held_fit = autogluon_settings(seed=seed, cpus=cpus, time_limit=time_limit, gpus=gpus)
    if folds is not None:
        if FOLD_COLUMN in train.columns:
            raise ValueError(f"the training rows already have a column {FOLD_COLUMN!r}, the harness's fold column")
        train = train.assign(**{FOLD_COLUMN: folds})
        held_predictor = {**held_predictor, "groups": FOLD_COLUMN}
    predictor = TabularPredictor(label=split.target, problem_type=split.task,
                                 eval_metric=METRIC_NAMES[split.metric][0], path=path, verbosity=0, **held_predictor)
    predictor.fit(train, hyperparameters=models, **held_fit)
    return predictor


def _fit_parleml(roster: Roster, split: Split, *, path: str, seed: int, cpus: int, time_limit: int,
                 settings: Mapping[str, Any]) -> Fitted:
    import parleml_ml4
    from parleml_ml4.config import presets

    cfg = presets.default()                              # the Default template, as a user starts from it
    held = parleml_settings(roster, split, seed=seed, cpus=cpus, time_limit=time_limit)
    clash = sorted(set(held) & set(settings))
    if clash:
        raise ValueError(f"a table's roles cannot set what every arm holds equal: {', '.join(clash)}")
    for name, value in {**held, **settings}.items():
        _put(cfg, name, value)
    pipeline = parleml_ml4.AutoSupervised(cfg).fit(split.train, path=path)
    predictor = pipeline.predictor
    # The roster as feature engineering resolved it.
    specs = list(pipeline.requested_models) or roster.parleml_models()
    details = {
        "shipped": predictor.model_best,
        "shipped_specs": [spec_of(m, specs) or m for m in _members(predictor, predictor.model_best)],
        # A family of several models (the Default template trains one) stands as its model of the roster's own spec.
        "family_models": family_models(predictor.model_names(), lambda m: spec_of(m, specs) in roster.parleml),
        "model_failures": [{**f, "spec": spec_of(f["model"], specs)} for f in _model_failures(predictor)],
    }
    return Fitted(predict=lambda X: predictions(pipeline, X, split), model=pipeline, details=details,
                  per_model=lambda X: by_model(pipeline.predict_by_model(X), split),
                  columns=lambda: model_columns(predictor))


def _put(cfg: Ml4Config, name: str, value: Any) -> None:
    """Set the dotted setting ``name`` (``"engine.time_limit"``) of ``cfg`` to ``value``."""
    *sections, leaf = name.split(".")
    owner: Any = cfg
    for section in sections:
        owner = getattr(owner, section)
    if not hasattr(owner, leaf):
        raise AttributeError(f"ParleML has no setting {name}")
    setattr(owner, leaf, value)


def _members(predictor: TabularPredictor, name: str) -> list[str]:
    """The models ``name`` serves: a weighted ensemble's members (the models it gives weight), else itself."""
    if "WeightedEnsemble" not in name:
        return [name]
    return list(predictor.model_info(name)["stacker_info"]["base_model_names"])


def fold_model_columns(predictor: TabularPredictor, model: str) -> list[int]:
    """How many columns each of ``model``'s bag fold models reads: what its learner (the booster, the forest, the
    linear model, the network) trains on, after the model's own feature generators (AutoGluon's TabPrep in the TabPrep
    arms, parleml-fe's part in ParleML's), before the family's own encoding of categories (one-hot, embeddings).

    Reads an AutoGluon internal (:func:`fold_models`). AutoGluon 1.6.3's public API reports only a model's input
    columns (``model_info(...)["num_features"]``), before the model's own feature generators run, so it counts
    TabPrep's model as reading the table's few columns. Each fold model's ``_features_internal`` holds the columns
    after them; ParleML's own record of its attributes (``feature_sets``) reads the same field. Replace this function
    when AutoGluon exposes the count."""
    return [len(child._features_internal) for child in fold_models(predictor, model)]


def fold_models(predictor: TabularPredictor, model: str) -> list[Any]:
    """``model``'s bag fold models (the model itself when it is not bagged), each with its own feature generators.

    With :func:`fold_model_columns` and :func:`fe_stage.fold_times` (parleml-fe's seconds in each fold model, which
    reads each fold model's own feature generators, ``_model_specific_feature_generators``), the places this harness
    reads an AutoGluon internal: AutoGluon 1.6.3's public API reaches neither a bag's fold models nor what their own
    feature generators made."""
    bag = predictor._trainer.load_model(model)
    return [bag.load_child(child) for child in bag.models] if hasattr(bag, "load_child") else [bag]


def column_summary(counts: Sequence[int]) -> dict[str, Any]:
    """The mean (to a tenth), min and max of the columns a model's fold models read."""
    return {"mean": round(float(np.mean(counts)), 1), "min": int(min(counts)), "max": int(max(counts))}


def model_columns(predictor: TabularPredictor) -> dict[str, dict[str, Any]]:
    """Each trained model but the weighted ensemble (which reads the models' predictions), by its name: its family
    (:data:`AUTOGLUON_NAMES`'s key, ``None`` for a model of none) and the columns its bag fold models read
    (:func:`fold_model_columns`, :func:`column_summary`)."""
    return {name: {"family": family_of_model(name), **column_summary(fold_model_columns(predictor, name))}
            for name in predictor.model_names() if "WeightedEnsemble" not in name}


def family_of_model(name: str) -> str | None:
    """The family of a fitted model's AutoGluon name (``PrepLightGBM_BAG_L1`` -> ``GBM``), ``None`` for none."""
    bare = name.removeprefix("Prep")
    return next((f for f, prefix in AUTOGLUON_NAMES.items() if bare.startswith(f"{prefix}_")), None)


def family_models(names: Iterable[str], named: Callable[[str], bool] = lambda name: False) -> dict[str, str]:
    """The model that stands for each family among the trained models ``names`` (:func:`family_of_model`; the
    weighted ensemble stands for none): the family's only model, else the one of its models ``named`` picks. A family
    of several models of which ``named`` picks none, or more than one, has none."""
    by_family: dict[str, list[str]] = {}
    for name in names:
        family = family_of_model(name)
        if family is not None:
            by_family.setdefault(family, []).append(name)
    picked = {family: models if len(models) == 1 else [m for m in models if named(m)]
              for family, models in by_family.items()}
    return {family: models[0] for family, models in picked.items() if len(models) == 1}


def _model_failures(predictor: TabularPredictor) -> list[dict[str, str]]:
    """The models that failed to train, with their exception's type (its message is not kept: it can name columns)."""
    failures = predictor.model_failures()
    if not len(failures):
        return []
    return [{"model": str(m), "error": str(e)} for m, e in zip(failures["model"], failures["exc_type"], strict=True)]


def model_predictions(predictor: TabularPredictor, X: pd.DataFrame, split: Split) -> dict[str, np.ndarray]:
    """Each trained model's predictions on ``X``, in the form :func:`predictions` gives, through AutoGluon's public
    ``predict_multi`` / ``predict_proba_multi``."""
    multi = predictor.predict_multi(X) if split.task == "regression" else predictor.predict_proba_multi(X)
    return by_model(multi, split)


def by_model(predicted: Mapping[str, Any], split: Split) -> dict[str, np.ndarray]:
    """Each model's predictions by its name (values on a regression target, a class-probability frame otherwise), in
    the form :func:`predictions` gives."""
    if split.task == "regression":
        return {name: np.asarray(p, dtype=float) for name, p in predicted.items()}
    return {name: class_matrix(p, split.n_classes) for name, p in predicted.items()}


def predictions(model: Any, X: pd.DataFrame, split: Split) -> np.ndarray:
    """Values on a regression target; otherwise class probabilities in code order 0..k-1."""
    if split.task == "regression":
        return np.asarray(model.predict(X), dtype=float)
    return class_matrix(model.predict_proba(X), split.n_classes)


def class_matrix(proba: pd.DataFrame, n_classes: int) -> np.ndarray:
    """Probabilities as an ``(n, k)`` matrix in class-code order, a class the model never saw at zero."""
    by_code = {int(str(c)): proba[c].to_numpy(dtype=float) for c in proba.columns}
    out = np.column_stack([by_code.get(k, np.zeros(len(proba))) for k in range(n_classes)])
    out = np.clip(out, 1e-15, 1.0)
    return out / out.sum(axis=1, keepdims=True)
