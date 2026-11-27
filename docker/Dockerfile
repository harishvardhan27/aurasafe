# Multi-stage build: one small image per service.
#   docker build -f docker/Dockerfile --target gateway -t aurasafe-gateway .
# Targets: gateway, image, text, video, trainer
ARG PYTHON_VERSION=3.10

# ---------------------------------------------------------------- base
FROM python:${PYTHON_VERSION}-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
RUN useradd --create-home --uid 1000 aurasafe
COPY requirements/base.txt requirements/base.txt
RUN pip install -r requirements/base.txt
COPY common/ common/

# CPU-only PyTorch wheels are ~5x smaller than the default CUDA ones.
FROM base AS torch
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchvision==0.26.0

# ---------------------------------------------------------------- gateway (no ML deps)
FROM base AS gateway
COPY requirements/gateway.txt requirements/
RUN pip install -r requirements/gateway.txt
COPY gateway_service/ gateway_service/
COPY frontend/ frontend/
COPY config/ config/
RUN mkdir -p logs && chown aurasafe logs
USER aurasafe
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["uvicorn", "gateway_service.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]

# ---------------------------------------------------------------- image service
FROM torch AS image
COPY requirements/image.txt requirements/
RUN pip install -r requirements/image.txt
COPY image_service/ image_service/
USER aurasafe
EXPOSE 8001
HEALTHCHECK --interval=15s --timeout=3s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/health', timeout=2)"
CMD ["uvicorn", "image_service.main:app", "--host", "0.0.0.0", "--port", "8001"]

# ---------------------------------------------------------------- text service
FROM torch AS text
COPY requirements/text.txt requirements/
RUN pip install -r requirements/text.txt
COPY text_service/ text_service/
USER aurasafe
EXPOSE 8003
HEALTHCHECK --interval=15s --timeout=3s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8003/health', timeout=2)"
CMD ["uvicorn", "text_service.main:app", "--host", "0.0.0.0", "--port", "8003"]

# ---------------------------------------------------------------- video service (ffmpeg, no torch)
FROM base AS video
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
COPY requirements/video.txt requirements/
RUN pip install -r requirements/video.txt
COPY video_service/ video_service/
USER aurasafe
EXPOSE 8002
HEALTHCHECK --interval=15s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8002/health', timeout=2)"
CMD ["uvicorn", "video_service.main:app", "--host", "0.0.0.0", "--port", "8002"]

# ---------------------------------------------------------------- trainer (docker compose --profile train)
FROM torch AS trainer
COPY requirements/ requirements/
COPY requirements.txt requirements-train.txt ./
RUN pip install -r requirements-train.txt
COPY . .
CMD ["python", "-m", "ai_pipelines.cnn_training"]
