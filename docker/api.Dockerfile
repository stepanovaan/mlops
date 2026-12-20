FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN pip install --no-cache-dir uv==0.14.0
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache
RUN uv sync --locked --no-dev --group api --no-cache

COPY car_price/__init__.py car_price/api.py car_price/pipeline.py car_price/
CMD [".venv/bin/uvicorn", "car_price.api:app", "--host", "0.0.0.0", "--port", "8000"]
