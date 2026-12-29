# COD RTO decision API: built and run by Render (no Docker needed on the laptop).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 1. packages first (cached between builds when only code changes)
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# 2. code and settings
COPY src/ src/
COPY config/ config/

# 3. model files for serving: the deploy/ folder (week 8) holds only what the API needs -
#    model weights, input ranges and the slim feature store (rates, counts and hashes; no raw data)
COPY deploy/models/ models/

# Render sets $PORT; locally it defaults to 8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn src.serve.app:app --host 0.0.0.0 --port ${PORT:-8000}"]