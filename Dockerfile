FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SZALVETATAR_DATA_DIR=/data \
    SZALVETATAR_STATIC_DIR=/app/frontend/dist

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir \
    fastapi \
    httpx \
    numpy \
    opencv-python-headless \
    openpyxl \
    python-multipart \
    "uvicorn[standard]"

ENV PYTHONPATH=/app/src

EXPOSE 8000

CMD ["python", "-m", "szalvetatar.server", "--host", "0.0.0.0", "--port", "8000"]
