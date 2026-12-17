# Zomato Order Intelligence API: the Part B models and the Part D assistant behind FastAPI.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# 1. Dependencies first, so this slow layer is rebuilt only when requirements.txt changes.
#    The extra index supplies the CPU-only PyTorch wheel (no CUDA libraries in the image).
COPY requirements.txt .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# 2. Code, saved models, prompts and the data files the service reads.
COPY src/ src/
COPY app/ app/
COPY guardrails/ guardrails/
COPY mlops/ mlops/
COPY models/ models/
COPY prompts/ prompts/
COPY experiments/ experiments/
COPY data/ data/
COPY scripts/partD_build_index.py scripts/partD_build_index.py

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
