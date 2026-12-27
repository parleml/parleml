# SPDX-License-Identifier: MIT
"""parleml-fe fitted once ahead of AutoGluon, each bag fold model reading its own fold's attributes: the comparison's
parleml-fe arms (:mod:`compare_fe`).

parleml-fe comes before the model, as a user runs it: :func:`fit_ahead` fits one ``parleml_fe.FeatureEngineer`` on
the split's training rows, with the dataset's own columns and their declared roles (numbers, categories, dates,
and for a table of a suite with roles its text, token, code and messy columns and its domains), its defaults and the
run's seed, before AutoGluon trains. Its folds are the bag folds AutoGluon then trains on
(:func:`arms.bag_folds`, handed to AutoGluon as its ``groups``): parleml-fe plans on them once and fits a part of
every fold on that fold's training rows (parleml-fe's per-fold use for engines, as ParleML's own engine uses it).

Each bag fold model reads the attributes of its own fold through :class:`FeatureEngineerStage`, the model's own
feature generator (its ``ag.model_specific_feature_generator_kwargs``, :data:`arms.FEATURE_STAGE_KEY`), which fits
nothing: on the fold model's training rows it hands over that fold's training rows' attributes as the fit made them
(the label-reading ones out of fold within the fold), and every other row (the fold's held-out rows its early stopping
reads, the test rows) it transforms with the fold's part. So no fold model's validation reads a value fitted on its
own labels, and parleml-fe plans once for the fit. The stage finds its fold by the rows it is fitted on, never by
AutoGluon's ``is_train`` flag, which the forests and the neural net do not pass.
The stage finds a row's columns by its label: AutoGluon hands a model's feature generators the rows with the labels
they came with (the test rows are labelled after the training rows, :func:`compare_fe.fit_and_predict`).

AutoGluon also fits a model's own feature generators once more before each fold model trains, to estimate the fit's
memory (``estimate_memory_usage``): a copy of the stage, thrown away, whose output only sizes the estimate. There the
stage transforms the rows with the parts fitted on all training rows; nothing is fitted.

A model whose bag AutoGluon refits into one model on all training rows once the bag folds are fitted (the model's own
``refit_folds``, as AutoGluon ships TabPFN: the reference of :mod:`compare_fe`) keeps that one model alone. Its stage
is fitted on all training rows: it hands over their attributes as the parts fitted on all of them made them (the
label-reading ones out of fold within those rows, as a fold model's are within its fold) and transforms the test rows
with those parts, as new rows. That model has no validation of its own; the bag fold models before it, whose
predictions on their held-out folds AutoGluon keeps, each read their own fold, as above.

The time recorded is parleml-fe's own (:func:`fold_times`): its one fit (``fe_fit_s``) and each fold model's transform
of the test rows (``fe_transform_s``, the mean over the fold models): scores, times and column counts only.

parleml-fe hands the linear model and the neural net a finished form: for the linear family every number filled,
robust-scaled and bounded, a number of two values mapped to 0/1, every category one-hot coded and a 0/1 indicator for
each column with missing values; for the neural family the numbers mapped to a normal shape by their quantiles, the
same one-hot columns and indicators. AutoGluon's stock linear model and neural net prepare their input once more, the
way they prepare raw columns: the linear model imputes and standard-scales every number and scales the 0/1 columns to
unit variance too, which lifts a rare level's column out of reach of the L2 penalty; the neural net standardizes or
quantile-maps the numbers again and one-hot codes the 0/1 columns a second time.
So in the parleml-fe arm these two families read the form as it is (:data:`FORMED`), as ParleML's own engine reads it:
:class:`FormedLinearModel` hands the stage's output to the solver unchanged and :class:`FormedNeuralNet` passes every
column through to the network. Everything else (the solver and its settings, the network, its training and early
stopping) is AutoGluon's own. The ``autogluon`` and ``autogluon-prep`` arms train the stock models, as AutoGluon ships
them.
"""
from __future__ import annotations

import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from autogluon.features.generators import AbstractFeatureGenerator
from autogluon.tabular.models import LinearModel, TabularNeuralNetTorchModel

from arms import fold_models, fold_splits

if TYPE_CHECKING:
    from autogluon.tabular import TabularPredictor
    from parleml_fe import FeatureEngineer

    from tabarena import Split

__all__ = ["FORMED", "FeatureEngineerStage", "FormedLinearModel", "FormedNeuralNet", "fit_ahead", "fold_times",
           "stage"]


@dataclass(frozen=True)
class _Ahead:
    """parleml-fe fitted ahead of AutoGluon (:func:`fit_ahead`): the engineer, the family it made attributes for, every
    row a fold model may hand its stage (the training and the test rows, as parleml-fe reads them, by label), and the
    seconds its fit took."""

    engineer: FeatureEngineer
    family: str
    rows: pd.DataFrame
    fit_s: float


#: The parleml-fe fitted ahead for the fit running in this process, by its key (one at a time).
_AHEAD: dict[str, _Ahead] = {}


def fe_config(settings: Mapping[str, Any]) -> Any:
    """parleml-fe's ``FEConfig`` of ``settings``, each named ``section.field`` (``"interactions.max_crosses"``)
    as parleml-fe's settings name it; a setting the installed parleml-fe does not have, or a value it refuses, stops
    the run before any fit, named."""
    from dataclasses import fields

    from parleml_fe.config import FEConfig

    sections = {f.name: f.default_factory for f in fields(FEConfig)}
    given: dict[str, dict[str, Any]] = {}
    for dotted, value in settings.items():
        section, _, name = dotted.partition(".")
        kind = sections.get(section)
        if kind is None or name not in {f.name for f in fields(kind)}:           # type: ignore[arg-type]
            raise SystemExit(f"the installed parleml-fe has no setting {dotted}: the variant needs a parleml-fe that "
                             "has it")
        given.setdefault(section, {})[name] = tuple(map(tuple, value)) if isinstance(value, list) and value and \
            isinstance(value[0], list) else value
    try:
        config = FEConfig(**{section: sections[section](**values) for section, values in given.items()})  # type: ignore[misc]
        config.check()
        return config
    except Exception as exc:                            # noqa: BLE001 - parleml-fe's own refusal, said as it is
        raise SystemExit(f"parleml-fe refuses the variant's settings: {exc}") from None


def fit_ahead(family: str, split: Split, folds: np.ndarray, X_test: pd.DataFrame, *, seed: int, cpus: int,
              settings: Mapping[str, Any] | None = None) -> str:
    """Fit parleml-fe for ``family`` once on ``split``'s training rows, its folds the bag folds ``folds`` (each row's
    fold, :func:`arms.bag_folds`), and keep it for the fold models' stages with the rows they may read (the training
    rows and ``X_test``, whose labels must differ from the training rows'). The key the stages find it by
    (:func:`stage`). ``family`` is parleml-fe's name of the model the arm trains (:func:`compare_fe.fe_family`:
    ``"lightgbm_extra_trees"`` for the Prep LightGBM's settings); every setting is parleml-fe's default, the model
    trained at fixed settings, but for the settings a variant changes (``settings``, :func:`fe_config`). A table of a
    suite with roles tells parleml-fe what its text, token, code and messy columns and its domains (an e-mail address,
    a postal code ...) are (``split.roles``), as a user of the library declares them."""
    import parleml_fe as pfe

    X = split.train.drop(columns=[split.target])
    if X.index.intersection(X_test.index).size:
        raise ValueError("the test rows' labels repeat training rows' labels: the stage finds a row by its label")
    engineer = pfe.FeatureEngineer(
        folds=pfe.Folds.from_indices(fold_splits(folds), by="random"), task=split.task, family=family,
        columns=pfe.Columns(numeric=split.numeric, categorical=split.categorical, times=split.dates,
                            **split.roles),
        config=fe_config(settings) if settings else None, random_state=seed, runtime=pfe.Runtime(n_jobs=cpus))
    started = time.perf_counter()
    engineer.fit(X, split.train[split.target])
    fit_s = time.perf_counter() - started
    key = uuid.uuid4().hex
    _AHEAD.clear()
    _AHEAD[key] = _Ahead(engineer, family, pd.concat([X, X_test]), fit_s)
    return key


def _ahead(key: str) -> _Ahead:
    if key not in _AHEAD:
        raise RuntimeError("parleml-fe was not fitted ahead of this fit in this process (fe_stage.fit_ahead)")
    return _AHEAD[key]


class FeatureEngineerStage(AbstractFeatureGenerator):
    """A bag fold model's view of the parleml-fe fitted ahead (:func:`fit_ahead`), as an AutoGluon feature generator:
    its fold's training rows' attributes on its fit, its fold's part's transform of every other row (module
    docstring). It fits nothing.

    Args:
        family: The model family parleml-fe made its attributes for (``"lightgbm"``, ``"lightgbm_extra_trees"``,
            ``"xgboost"``, ``"catboost"``, ``"random_forest"``, ``"extra_trees"``, ``"linear"``, ``"neural_net"``).
        ahead: The key of the parleml-fe fitted ahead (:func:`fit_ahead`).
        **kwargs: AutoGluon's own generator settings.
    """

    def __init__(self, *, family: str, ahead: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.family = family
        self.ahead = ahead
        #: The bag fold whose part the fold model reads (its number among parleml-fe's folds); -1, the parts fitted on
        #: all training rows (AutoGluon's memory estimate, or a model fitted on all training rows); None before the fit.
        self.fold: int | None = None
        #: Whether the model trained on all training rows (AutoGluon's refit of a bag into one model, a model's own
        #: ``refit_folds``): it reads their attributes as parleml-fe's fit made them.
        self.all_rows = False

    @staticmethod
    def get_default_infer_features_in_args() -> dict:
        return {}                                       # every column the model reads

    def _fit_transform(self, X: pd.DataFrame, y: pd.Series | None, **kwargs: Any) -> tuple[pd.DataFrame, dict]:
        from parleml_fe.errors import FoldMismatchError

        run = _ahead(self.ahead)
        # Found by its rows, never by AutoGluon's ``is_train`` flag, which only some models pass (not the forests, not
        # the neural net): rows that are exactly a bag fold's training rows are that fold model training.
        try:
            fold = run.engineer.fitted_.fold_for(X.index)
        except FoldMismatchError:
            if kwargs.get("is_train"):
                raise                                   # a fold model on rows no fold was fitted on: never all rows'
            # AutoGluon's memory estimate, on a sample of the training rows: sized on the parts fitted on all training
            # rows, nothing fitted. A fold model's own fit then finds its fold.
            self.fold = -1
            return self._transform(X), {}
        # A bag fold's training rows, or all training rows: the parts fitted on all of them (index -1), whose training
        # output holds the label-reading attributes out of fold, as parleml-fe's fit made them.
        self.fold = fold.index
        self.all_rows = fold.index < 0
        return fold.fit_output(run.rows.loc[X.index], family=self.family), {}

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        run = _ahead(self.ahead)
        if self.fold is None:
            raise RuntimeError("the parleml-fe stage transforms before its fit")
        fitted = run.engineer.fitted_
        part = fitted.fold(self.fold) if self.fold >= 0 else fitted
        return part.transform(run.rows.loc[X.index], family=self.family)


class FormedLinearModel(LinearModel):
    """AutoGluon's linear model reading parleml-fe's linear form as it is (module docstring): the rows its own feature
    generators made (:class:`FeatureEngineerStage` for the ``linear`` family) reach the solver unchanged, as a float
    matrix in the stage's columns, at training and at prediction alike. AutoGluon's imputer, scalers, quantile map and
    one-hot coding are left out; the solver, its settings and its training are AutoGluon's own."""

    def _preprocess(self, X: pd.DataFrame, is_train: bool = False, **kwargs: Any) -> np.ndarray:
        return X.to_numpy(dtype=np.float64)


class FormedNeuralNet(TabularNeuralNetTorchModel):
    """AutoGluon's neural net reading parleml-fe's neural form as it is (module docstring): every column the stage
    made goes to the network unchanged, in the group AutoGluon passes through untouched (its ``bool`` group), so the
    network's own standardizing, quantile map, one-hot coding and embeddings are left out. AutoGluon still leaves out a
    column that is missing on every training row; the network and its training are AutoGluon's own."""

    def _get_types_of_features(self, df: pd.DataFrame, **kwargs: Any) -> tuple[Any, pd.DataFrame]:
        types, df = super()._get_types_of_features(df, **kwargs)
        if not isinstance(types, dict):                 # the list form AutoGluon builds for another caller
            return types, df
        return {group: list(df.columns) if group == "bool" else [] for group in types}, df


#: AutoGluon's model of each family whose parleml-fe output is a finished form, by its key in AutoGluon's
#: ``hyperparameters``, and the model that reads that form as it is in the parleml-fe arm (:mod:`compare_fe`).
FORMED: dict[str, type] = {"LR": FormedLinearModel, "NN_TORCH": FormedNeuralNet}


def stage(family: str, ahead: str) -> dict[str, Any]:
    """The model's own feature generators (the value of :data:`arms.FEATURE_STAGE_KEY`): the bag fold model's view of
    the parleml-fe fitted ahead for ``family`` (:class:`FeatureEngineerStage`, the key :func:`fit_ahead` returned), none
    of TabPrep's."""
    return {"feature_generators": [(FeatureEngineerStage, {"family": family, "ahead": ahead})]}


def fold_times(predictor: TabularPredictor, model: str, X_test: pd.DataFrame) -> dict[str, float]:
    """parleml-fe's own seconds in ``model``: its one fit ahead of AutoGluon (``fe_fit_s``) and each bag fold model's
    transform of the test rows (``fe_transform_s``, the mean over the fold models, timed here from the rows as
    AutoGluon hands them to the model: :meth:`TabularPredictor.transform_features`, then the model's own preprocessing
    ahead of its feature generators, such as LightGBM's renaming of columns with spaces or JSON characters). A bag
    refitted into one model on all training rows (module docstring) counts that one model's transform."""
    rows = predictor.transform_features(X_test)
    fits, transforms = set(), []
    children = fold_models(predictor, model)
    for child in children:
        fe = child._model_specific_feature_generators
        if not isinstance(fe, FeatureEngineerStage) or fe.fold is None:
            raise ValueError(f"{model}'s fold model {child.name} ran no parleml-fe")
        # The one model of a bag refitted on all training rows (a model's own refit_folds, as TabPFN's) has no
        # validation of its own: it reads the training rows' attributes as parleml-fe's fit made them.
        if fe.fold < 0 and not (fe.all_rows and len(children) == 1):
            raise ValueError(f"{model}'s fold model {child.name} read the parts fitted on all training rows, not its "
                             "own bag fold's: its validation would read values fitted on its own labels")
        fits.add(_ahead(fe.ahead).fit_s)
        model_rows = child.preprocess(rows, preprocess_stateful=False)
        started = time.perf_counter()
        fe.transform(model_rows)
        transforms.append(time.perf_counter() - started)
    if len(fits) != 1:
        raise ValueError(f"{model}'s fold models read {len(fits)} parleml-fe fits; one is fitted ahead per fit")
    return {"fe_fit_s": round(fits.pop(), 1), "fe_transform_s": round(float(np.mean(transforms)), 3)}
