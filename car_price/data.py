"""Read public car listings from S3 without local copies or credentials."""

import os
from contextlib import closing
from io import BytesIO
from pathlib import Path

import boto3
import pandas as pd
from botocore import UNSIGNED
from botocore.config import Config
from dotenv import load_dotenv


def load_cars() -> pd.DataFrame:
    """Return the raw listings, including duplicates."""
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    client = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://data.openml.org"),
        region_name=os.getenv("AWS_DEFAULT_REGION", "us-east-1"),
        config=Config(signature_version=UNSIGNED, s3={"addressing_style": "path"}),
    )
    response = client.get_object(
        Bucket=os.getenv("S3_BUCKET", "datasets"),
        Key=os.getenv("S3_KEY", "0004/43474/dataset_43474.pq"),
    )
    with closing(response["Body"]) as body:
        return pd.read_parquet(BytesIO(body.read()))


if __name__ == "__main__":
    cars = load_cars()
    print(f"Rows: {len(cars)}, unique rows: {len(cars.drop_duplicates())}")
    print(cars.columns.tolist())
