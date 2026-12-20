from io import BytesIO
from unittest.mock import patch

import pandas as pd

from car_price.data import load_cars
from car_price.pipeline import split_cars


def test_read_parquet_from_s3(cars, monkeypatch):
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "cars.pq")
    with patch("car_price.data.boto3.client") as client:
        get_object = client.return_value.get_object
        get_object.return_value = {"Body": BytesIO(cars.to_parquet(index=False))}
        result = load_cars()
    get_object.assert_called_once_with(Bucket="test-bucket", Key="cars.pq")
    pd.testing.assert_frame_equal(result, cars)


def test_split_removes_duplicates_and_keeps_same_cars_together(cars):
    raw = pd.concat([cars, cars, cars.assign(car_price=cars.car_price + 1)], ignore_index=True)
    train, test, y_train, y_test = split_cars(raw)
    assert len(train) + len(test) == 2 * len(cars)
    assert not train.empty and not test.empty
    assert "car_price" not in train and "car_price" not in test
    assert train.merge(test).empty
    for features, prices in [(train, y_train), (test, y_test)]:
        pd.testing.assert_series_equal(prices, raw.loc[features.index, "car_price"])
