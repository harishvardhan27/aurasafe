# AuraSafe

**Real-time explicit-content moderation for images, text and video, with per-region policies.**

AuraSafe scans content *while it uploads* and blocks it before it is ever published. A video is decoded as its bytes arrive and the upload is cut off at the first explicit frame, so the rest of the file never reaches the server.

| | |
|---|---|
| Image model | MobileNetV3-Large fine-tuned on 5 classes: **88.5% accuracy, ROC-AUC 0.959** (explicit vs not) on a held-out test set |
| Text model | DistilBERT fine-tuned on Civil Comments: **ROC-AUC 0.992**, 94.4% precision / 97.3% recall at 0.5 on a held-out test set |
| Video | ffmpeg samples a frame every 0.5 s plus every scene cut; frames are scored in batches and the upload is blocked mid-stream |
| Policy | Per-region thresholds **calibrated from data** (e.g. EU: catches 96.6% of explicit or suggestive images at 91.9% precision) |
| Platform | 4 FastAPI microservices, API-key auth, rate limiting, audit trail, Prometheus metrics, Docker, CI |

Full numbers: [`docs/MODEL_REPORT.md`](docs/MODEL_REPORT.md). Design rationale and trade-offs: [`docs/DESIGN.md`](docs/DESIGN.md).

## Architecture

```
 browser / client ──▶ Gateway :8000  (auth · region · validation · policy · audit · metrics)
                         ├──HTTP──▶ Image service :8001  (MobileNetV3 / ResNet50)
                         ├──HTTP──▶ Text service  :8003  (DistilBERT)
                         └──WS────▶ Video service :8002  (ffmpeg sampling) ──batch──▶ Image service
```

Only the gateway is exposed. The services return scores; the gateway alone decides allow or block, using the region policy in `config/region_policy.json`.

## Quick start

### Docker
```bash
cp .env.example .env            # set API_KEYS for anything beyond a local demo
docker compose up --build       # → http://localhost:8000
```
Trained weights are mounted from `./models` (see [Training](#training)). For live reload during development:
`docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build`.

### Native (Windows)
```powershell
python -m venv .venv; .venv\Scripts\activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchvision==0.26.0
pip install -r requirements.txt
winget install Gyan.FFmpeg       # video decoding
.\run.ps1                        # demo mode: no key needed, region picker enabled
```
Then open **http://localhost:8000** for the console or **http://localhost:8000/docs** for the interactive API reference.

## API

All endpoints are under `/v1` and authenticated with `X-API-Key` when keys are configured. **The key decides the region**; the request cannot override it (except in demo mode).

| Method | Path | Body | Notes |
|---|---|---|---|
| POST | `/v1/scan/image` | multipart `file` | JPEG/PNG/GIF/WEBP/BMP, ≤ 10 MB, type checked from the file's bytes |
| POST | `/v1/scan/batch` | multipart `files` (≤ 16) | one model pass for the whole batch |
| POST | `/v1/scan/text` | `{"text": "..."}` | ≤ 10,000 chars |
| POST | `/v1/scan/video` | multipart `file` | whole-file scan, ≤ 200 MB |
| WS | `/v1/ws/upload-stream?api_key=…` | see below | blocks **mid-upload** |
| GET | `/v1/config` | | what the UI needs: auth required, regions, limits |
| GET | `/health`, `/health/ready` | | liveness; readiness checks every service and model |
| GET | `/metrics` | | Prometheus |

Every scan returns the same shape:
```json
{
  "safe": false, "action": "block", "confidence": 0.93, "threshold": 0.369, "region": "US",
  "content_type": "image", "categories": {"porn": 0.91, "sexy": 0.05, "neutral": 0.02, ...},
  "model_version": "mobilenet_v3_large-20261127", "latency_ms": 84, "request_id": "4f2c9a1e0b7d4c3a"
}
```
Errors are `{"detail": "...", "request_id": "..."}`:

| Code | Meaning |
|---|---|
| 400 | Bad input |
| 401 | Missing or invalid API key |
| 413 | Too large |
| 415 | Wrong file type |
| 429 | Rate limited (includes a `Retry-After` header) |
| 502 | A backend service returned an error |
| 503 | A service is down, or its model isn't loaded |
| 504 | A backend service timed out |

**Video streaming protocol**
```
server → {"event":"connected","request_id":…}
client → {"filename":"clip.webm"}                 (JSON metadata)
client → <binary chunks>…                          (any size, e.g. 256 KB)
server → {"event":"analyzing","sample":3,"confidence":0.04,"safe":true}   per sampled frame
client → {"event":"eof"}
server → {"event":"complete", …ScanResult}  close 1000
      or {"event":"blocked",  …ScanResult}  close 1008 (sent as soon as a frame is explicit)
      or {"event":"error","message":…}      close 1011 (scan failed, so the upload is not accepted)
```
WebM and fragmented/faststart MP4 decode as they upload. A regular MP4 keeps its index at the end of the file, so it is scanned once the last byte arrives, still before the upload is accepted.

**CLI client:** `python scripts/aurasafe_client.py {text|image|video|stream|health} <target> [--api-key K] [--region EU]`

## Training

```bash
pip install -r requirements-train.txt

# Image: 5-class folder dataset (drawings/ hentai/ neutral/ porn/ sexy/)
python -m ai_pipelines.cnn_training --data-dir E:\nsfw_dataset_v1 --max-per-class 2000 --epochs 6   # ~20 min CPU
#   GPU: --arch resnet50 and no --max-per-class

# Text: builds a balanced CSV from the public Civil Comments dataset, then fine-tunes DistilBERT
python -m ai_pipelines.prepare_text_dataset --per-class 3000
python -m ai_pipelines.distilbert_tuning --epochs 1 --max-length 96

# Evaluate on held-out test sets, calibrate region thresholds, write the report
python -m ai_pipelines.evaluate image
python -m ai_pipelines.evaluate text
```
`evaluate` writes `config/region_policy.json` (loaded by the gateway) and `docs/MODEL_REPORT.md`. Region policy intent (which classes each region blocks, and the recall target) lives in `REGION_SPECS` in `ai_pipelines/evaluate.py`.

## Testing

```bash
pip install -r requirements-dev.txt
pytest                # 85 tests: unit, API, and video end-to-end (real ffmpeg + real WebSockets)
ruff check .
locust -f tests/load/locustfile.py --host http://localhost:8000    # load test
```
CI (`.github/workflows/ci.yml`) runs lint, then the tests, then builds all four Docker images.

## Configuration

See [`.env.example`](.env.example). The most important settings:

| Variable | Default | |
|---|---|---|
| `AURASAFE_ENV` | `dev` | anything else enforces API keys and refuses the region override |
| `API_KEYS` | empty | `key:REGION,key2:REGION` |
| `ALLOW_REGION_OVERRIDE` | `false` | demo only |
| `RATE_LIMIT_PER_MINUTE` | `60` | per key (per IP when anonymous) |
| `SAMPLE_INTERVAL` / `SCENE_THRESHOLD` | `0.5` / `0.4` | video sampling |
| `MAX_IMAGE_BYTES` / `MAX_VIDEO_BYTES` / `MAX_TEXT_CHARS` | 10 MB / 200 MB / 10k | |

## Project layout

```
gateway_service/   public API: auth, policy, validation, audit, metrics, WebSocket relay
image_service/     image classifier service
text_service/      text classifier service (keyword fallback when no model is trained)
video_service/     ffmpeg streaming decoder + frame sampler
common/            model definition shared by training and serving; logging/request IDs
ai_pipelines/      training, dataset preparation, evaluation and calibration
frontend/          single-page console (served by the gateway)
config/            calibrated region policy
docs/              design notes, model report
tests/             unit / api / video / load
docker/            multi-stage Dockerfile (one target per service)
```

## Limitations

- The video check uses images only: no audio, no motion or temporal context.
- The text model is English-only and trained on news comments; slang from other communities will be weaker.
- The image dataset is web-scraped, so its labels are noisy, especially between `sexy` and `porn`.
- The rate limiter is in-memory; with several gateway replicas it should move to Redis.

## License

Copyright (c) 2026 Harish Vardhan. **All rights reserved.** This code is public for viewing only; using, copying, modifying or distributing it requires written permission. See [LICENSE](LICENSE).
