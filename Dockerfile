FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# lightgbm needs libgomp at runtime on Debian slim images.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1

COPY pyproject.toml README.md ./
COPY src/ src/
RUN uv pip install --system --no-cache .

COPY ui/ ui/
COPY models/ models/
COPY data/processed/pareto_curve.csv data/processed/pareto_curve.csv

EXPOSE 8000 8501
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
