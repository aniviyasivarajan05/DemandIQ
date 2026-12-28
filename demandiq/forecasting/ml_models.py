"""Machine learning models trained on the feature rows of all products together.

The statistical models in `models` learn from one sales history at a time. These learn one
relationship between features and units across every product, so they have their own interface:
`fit` on feature rows, then `predict` for other feature rows.
"""

import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from demandiq.errors import DatasetError
from demandiq.features.build import EVENTS, GROUPS, TARGET, feature_columns

SEED = 42
# Half of the logical processors: about one per physical core, and it leaves the computer usable.
THREADS = max(1, (os.cpu_count() or 2) // 2)
MAX_ROUNDS = 1000
PATIENCE = 50
CATEGORICAL = [*GROUPS, *EVENTS]


class Encoder:
    """Turns feature rows into numbers, with categories numbered as seen in training.

    A category that was not in the training rows becomes a missing value.
    """

    def __init__(self, rows: pd.DataFrame, horizon: int):
        self.features = feature_columns(horizon)
        self.categories = {
            name: sorted(rows[name].dropna().astype(str).unique()) for name in CATEGORICAL
        }

    def transform(self, rows: pd.DataFrame) -> np.ndarray:
        matrix = np.empty((len(rows), len(self.features)), dtype="float32")
        for position, name in enumerate(self.features):
            if name in self.categories:
                known = pd.Index(self.categories[name], dtype="object")
                column = rows[name].astype("category").cat
                labels = known.get_indexer(column.categories.astype(str).astype("object"))
                # Code -1 is a missing value; appending -1 lets it select itself.
                codes = np.append(labels, -1)[column.codes].astype("float32")
                matrix[:, position] = np.where(codes < 0, np.nan, codes)
            else:
                matrix[:, position] = rows[name].to_numpy("float32")
        return matrix

    @property
    def categorical_positions(self) -> list[int]:
        return [self.features.index(name) for name in CATEGORICAL]


class GlobalModel:
    """Base class: one model for all products. Subclasses implement the private methods."""

    name: str

    def __init__(self, settings: dict[str, Any], horizon: int):
        self.settings = settings
        self.horizon = horizon
        self.rows_used = 0
        self.encoder: Encoder | None = None

    def fit(self, rows: pd.DataFrame, stop_on: pd.DataFrame | None = None) -> "GlobalModel":
        """Train on `rows`.

        Boosting models stop adding rounds when the error on `stop_on` no longer improves, and
        keep the best number in `settings["rounds"]`. Without `stop_on` they use that number.
        """
        rows = self._select(rows)
        self.rows_used = len(rows)
        self.encoder = Encoder(rows, self.horizon)
        watched = None
        if stop_on is not None:
            watched = (self.encoder.transform(stop_on), stop_on[TARGET].to_numpy())
        self._fit(self.encoder.transform(rows), rows[TARGET].to_numpy(), watched)
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return np.asarray(self._predict(self.encoder.transform(rows)), dtype="float64")

    def importance(self) -> pd.Series:
        """Share of the total training improvement credited to each feature, largest first."""
        values = pd.Series(self._importance(), index=self.encoder.features, dtype="float64")
        return (values / values.sum()).sort_values(ascending=False, kind="stable")

    def save(self, path: Path) -> None:
        joblib.dump(self, path, compress=3)

    def _select(self, rows: pd.DataFrame) -> pd.DataFrame:
        return rows

    def _fit(self, matrix, units, watched) -> None:
        raise NotImplementedError

    def _predict(self, matrix) -> np.ndarray:
        raise NotImplementedError

    def _importance(self) -> np.ndarray:
        raise NotImplementedError


def load_model(path: Path) -> GlobalModel:
    """Load a saved model. Loading can run code, so only open files this project created."""
    try:
        model = joblib.load(path)
    except Exception as exc:  # A damaged file can fail in many ways.
        raise DatasetError(f"Cannot load model {path}: {exc}") from exc
    if not isinstance(model, GlobalModel):
        raise DatasetError(f"{path} is not a DemandIQ model")
    return model


class LightGbm(GlobalModel):
    name = "lightgbm"

    def _fit(self, matrix, units, watched):
        import lightgbm

        settings = dict(self.settings)
        rounds = settings.pop("rounds", MAX_ROUNDS)
        # Deterministic settings make results repeatable with several threads.
        parameters = {
            "metric": "rmse", "bagging_freq": 1, "seed": SEED, "deterministic": True,
            "force_row_wise": True, "num_threads": THREADS, "verbose": -1, **settings,
        }
        data = lightgbm.Dataset(
            matrix, units, categorical_feature=self.encoder.categorical_positions)
        if watched is None:
            self.booster = lightgbm.train(parameters, data, rounds)
            return
        self.booster = lightgbm.train(
            parameters, data, MAX_ROUNDS, valid_sets=[data.create_valid(*watched)],
            callbacks=[lightgbm.early_stopping(PATIENCE, verbose=False)],
        )
        self.settings = {**settings, "rounds": self.booster.best_iteration}

    def _predict(self, matrix):
        return self.booster.predict(matrix, num_iteration=self.settings.get("rounds"))

    def _importance(self):
        return self.booster.feature_importance("gain")


class XgBoost(GlobalModel):
    name = "xgboost"

    def _data(self, matrix, units=None, reference=None):
        import xgboost

        kinds = ["c" if name in CATEGORICAL else "q" for name in self.encoder.features]
        return xgboost.QuantileDMatrix(
            matrix, units, feature_types=kinds, enable_categorical=True, ref=reference,
            nthread=THREADS,
        )

    def _fit(self, matrix, units, watched):
        import xgboost

        settings = dict(self.settings)
        rounds = settings.pop("rounds", MAX_ROUNDS)
        parameters = {"eval_metric": "rmse", "seed": SEED, "nthread": THREADS, **settings}
        data = self._data(matrix, units)
        if watched is None:
            self.booster = xgboost.train(parameters, data, rounds)
            return
        booster = xgboost.train(
            parameters, data, MAX_ROUNDS, evals=[(self._data(*watched, data), "tuning")],
            early_stopping_rounds=PATIENCE, verbose_eval=False,
        )
        self.settings = {**settings, "rounds": booster.best_iteration + 1}
        self.booster = booster[: booster.best_iteration + 1]

    def _predict(self, matrix):
        import xgboost

        kinds = ["c" if name in CATEGORICAL else "q" for name in self.encoder.features]
        data = xgboost.DMatrix(matrix, feature_types=kinds, enable_categorical=True)
        return self.booster.predict(data)

    def _importance(self):
        gains = self.booster.get_score(importance_type="total_gain")
        return np.array([gains.get(f"f{i}", 0.0) for i in range(len(self.encoder.features))])


class RandomForest(GlobalModel):
    """Averages many trees. Trained on a random sample of rows, because it scales poorly.

    Categories have no order, so each becomes its own yes/no column. An unknown or missing
    category is "no" in all of them.
    """

    name = "random_forest"

    def _select(self, rows):
        limit = self.settings.get("max_rows")
        if limit is None or len(rows) <= limit:
            return rows
        return rows.sample(limit, random_state=SEED)

    def _expand(self, matrix):
        columns, self.sources = [], []
        for position, name in enumerate(self.encoder.features):
            if name in CATEGORICAL:
                for code in range(len(self.encoder.categories[name])):
                    columns.append(matrix[:, position] == code)
                    self.sources.append(position)
            else:
                columns.append(matrix[:, position])
                self.sources.append(position)
        return np.column_stack(columns).astype("float32")

    def _fit(self, matrix, units, watched):
        from sklearn.ensemble import RandomForestRegressor

        settings = {key: value for key, value in self.settings.items() if key != "max_rows"}
        self.forest = RandomForestRegressor(**settings, n_jobs=THREADS, random_state=SEED)
        self.forest.fit(self._expand(matrix), units)
        # Threads would add up the trees in a varying order, changing the last decimal places.
        self.forest.n_jobs = 1

    def _predict(self, matrix):
        return self.forest.predict(self._expand(matrix))

    def _importance(self):
        return np.bincount(
            self.sources, weights=self.forest.feature_importances_,
            minlength=len(self.encoder.features),
        )


# Tweedie and Poisson objectives suit sales that are never negative and often zero.
LIGHTGBM = {"objective": "tweedie", "tweedie_variance_power": 1.1, "learning_rate": 0.1,
            "num_leaves": 63, "min_data_in_leaf": 100, "feature_fraction": 0.8,
            "bagging_fraction": 0.8}
XGBOOST = {"objective": "reg:tweedie", "tweedie_variance_power": 1.1, "learning_rate": 0.1,
           "max_depth": 6, "min_child_weight": 50, "colsample_bytree": 0.8, "subsample": 0.8}
FOREST = {"n_estimators": 100, "min_samples_leaf": 20, "max_features": 0.33, "max_rows": 500_000}


def _poisson(settings: dict, objective: str) -> dict:
    kept = {key: value for key, value in settings.items() if key != "tweedie_variance_power"}
    return {**kept, "objective": objective}


CANDIDATES: tuple[tuple[type[GlobalModel], tuple[dict[str, Any], ...]], ...] = (
    (RandomForest, (
        FOREST,
        {**FOREST, "min_samples_leaf": 50},
        {**FOREST, "max_features": 0.2},
    )),
    (XgBoost, (
        XGBOOST,
        {**XGBOOST, "max_depth": 10},
        _poisson(XGBOOST, "count:poisson"),
        {**XGBOOST, "learning_rate": 0.05, "colsample_bytree": 0.5},
    )),
    (LightGbm, (
        LIGHTGBM,
        {**LIGHTGBM, "num_leaves": 255},
        _poisson(LIGHTGBM, "poisson"),
        {**LIGHTGBM, "learning_rate": 0.05, "feature_fraction": 0.5},
    )),
)
