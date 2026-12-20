import pytest
from fastapi.testclient import TestClient

from car_price.api import app
from car_price.pipeline import save_pipeline


def test_predict(cars, fitted, tmp_path, monkeypatch):
    path = tmp_path / "model.pkl"
    save_pipeline(fitted, path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    features = cars.drop(columns="car_price").iloc[:1]
    payload = features.to_dict("records")[0]
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        assert response.json()["predicted_price"] == pytest.approx(
            fitted.predict(features)[0], abs=0.005
        )
        invalid = client.post("/predict", json={**payload, "car_driven": -1})
        assert invalid.status_code == 422
