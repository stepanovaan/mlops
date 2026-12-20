"""Training and storage of the used car price pipeline."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CATEGORIES = ["car_brand", "car_model", "car_transmission"]
NUMBERS = ["car_model_year", "car_driven"]


def split_cars(raw: pd.DataFrame):
    cars = raw.drop_duplicates()
    # Match the column order used for group numbering in the first notebook.
    features = cars.drop(columns="car_price")
    prices = cars["car_price"]
    groups = features.groupby(list(features.columns), observed=True, dropna=False).ngroup()
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train, test = next(split.split(features, prices, groups))
    return features.iloc[train], features.iloc[test], prices.iloc[train], prices.iloc[test]


def build_pipeline() -> Pipeline:
    encoder = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
        ("numbers", "passthrough", NUMBERS),
    ])
    model = TransformedTargetRegressor(
        regressor=RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=2),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    return Pipeline([("features", encoder), ("model", model)])


def evaluate(actual, predicted) -> dict[str, float]:
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": root_mean_squared_error(actual, predicted),
        "R2": r2_score(actual, predicted),
    }


def save_pipeline(pipeline: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(pipeline, file)


def load_pipeline(path: Path) -> Pipeline:
    """Load only a trusted file created by our training process."""
    with path.open("rb") as file:
        return pickle.load(file)
