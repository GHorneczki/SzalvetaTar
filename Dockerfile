FROM node:22-alpine AS frontend-build

WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install

COPY frontend ./
RUN npm run build

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SZALVETATAR_DATA_DIR=/data \
    SZALVETATAR_STATIC_DIR=/app/frontend/dist

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY --from=frontend-build /frontend/dist /app/frontend/dist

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
