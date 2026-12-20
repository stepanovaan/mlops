"""Train once, report test metrics and save the fitted pipeline."""

import os
from pathlib import Path

from car_price.data import load_cars
from car_price.pipeline import build_pipeline, evaluate, save_pipeline, split_cars


def main() -> None:
    X_train, X_test, y_train, y_test = split_cars(load_cars())
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    print(evaluate(y_test, pipeline.predict(X_test)))
    path = Path(os.getenv("MODEL_PATH", "models/model.pkl"))
    save_pipeline(pipeline, path)
    print(f"Saved pipeline to {path}")


if __name__ == "__main__":
    main()
