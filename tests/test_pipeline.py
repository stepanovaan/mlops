import numpy as np

from car_price.pipeline import load_pipeline, save_pipeline


def test_features_and_predictions_for_new_brand(cars, fitted):
    features = cars.drop(columns="car_price").iloc[:2].copy()
    features.loc[0, "car_brand"] = "Mazda"
    encoded = fitted.named_steps["features"].transform(features)
    # Three known brands, five models, three gearboxes and two numeric columns.
    assert encoded.shape == (2, 13)
    np.testing.assert_array_equal(encoded[0, :3], [0, 0, 0])
    np.testing.assert_array_equal(encoded[0, -2:], [2016, 95000])
    predicted = fitted.predict(features)
    assert predicted.shape == (2,)
    assert np.isfinite(predicted).all()


def test_save_and_load(cars, fitted, tmp_path):
    features = cars.drop(columns="car_price")
    path = tmp_path / "models" / "model.pkl"
    save_pipeline(fitted, path)
    restored = load_pipeline(path)
    np.testing.assert_allclose(restored.predict(features), fitted.predict(features))
