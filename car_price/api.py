"""Serve predictions using a fitted pipeline from the shared volume."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from car_price.pipeline import load_pipeline


class Car(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    car_brand: str = Field(min_length=1)
    car_model: str = Field(min_length=1)
    car_model_year: int = Field(ge=1886, le=2100)
    car_driven: float = Field(ge=0, allow_inf_nan=False)
    car_transmission: Literal["Automatic", "Manual", "CVT"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.getenv("MODEL_PATH", "models/model.pkl"))
    app.state.pipeline = load_pipeline(path)
    yield


app = FastAPI(title="Used car prices", lifespan=lifespan)


@app.post("/predict")
def predict(car: Car, request: Request) -> dict[str, float]:
    features = pd.DataFrame([car.model_dump()])
    price = request.app.state.pipeline.predict(features)[0]
    return {"predicted_price": round(float(price), 2)}
