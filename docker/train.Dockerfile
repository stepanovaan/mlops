FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN pip install --no-cache-dir uv==0.14.0
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache

COPY car_price/ car_price/
CMD [".venv/bin/python", "-m", "car_price.train"]
