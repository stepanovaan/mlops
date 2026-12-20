import pandas as pd
import pytest

from car_price.pipeline import build_pipeline


@pytest.fixture
def cars():
    return pd.DataFrame(
        [
            ("Toyota", "Corolla", "Automatic", 2016, 95000, 38000),
            ("Toyota", "Camry", "Automatic", 2018, 82000, 54000),
            ("Ford", "Focus", "Manual", 2013, 170000, 18000),
            ("Ford", "Fiesta", "Manual", 2014, 80000, 23000),
            ("Honda", "Civic", "CVT", 2020, 42000, 68000),
        ],
        columns=[
            "car_brand", "car_model", "car_transmission",
            "car_model_year", "car_driven", "car_price",
        ],
    )


@pytest.fixture
def fitted(cars):
    pipeline = build_pipeline().set_params(
        model__regressor__n_estimators=3, model__regressor__n_jobs=1
    )
    return pipeline.fit(cars.drop(columns="car_price"), cars.car_price)
