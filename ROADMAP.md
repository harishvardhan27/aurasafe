# AuraSafe: Roadmap to a Complete Project

> **Status (2026-11-27): Phases 0–8 are implemented.** Remaining open items are marked `[ ]` below:
> React rewrite, cloud deployment, queue/model server, a demo GIF, and running the load test.
> Docker images are defined but have not been built on this machine (Docker isn't installed here); CI builds them.
>
> | Result | Value |
> |---|---|
> | Image model (MobileNetV3, held-out test) | 88.5% 5-class accuracy, ROC-AUC 0.959 |
> | Text model (DistilBERT, held-out test) | ROC-AUC 0.992, precision 0.944 / recall 0.973 |
> | Tests | 85 passing (unit, API, video end-to-end with ffmpeg + WebSockets) |
>
> Design differences from the plan below:
> - YOLO was removed rather than repurposed.
> - Thresholds are calibrated per region, using each region's own list of classes it blocks
>   (strict regions also block `sexy`). The `sexy` weight in the explicit score changed from 0.7 to 0.4,
>   chosen on the validation split.
> - Two-speed "tortoise and hare" sampling was replaced by time-based plus scene-cut sampling in ffmpeg.

This roadmap is based on a review of the current code (gateway, image, text and video services, training scripts, frontend).
Tasks are grouped into phases and ordered by priority. **Do Phases 0–2 first.** Until they're done, the system doesn't actually block explicit images or video.

---

## Where things stand

| Area | Status |
|---|---|
| Microservice skeleton (gateway + 3 services) | ✅ Works |
| Region-based thresholds | ✅ Works (but the client chooses the region) |
| Image detection | ❌ No trained model in `models/`, so the fallback rule never blocks |
| Text detection | ⚠️ Only an 8-word keyword list unless DistilBERT is trained |
| Video streaming detection | ❌ Often analyzes nothing (partial MP4 can't be opened; early exit) |
| Tests | ❌ None (`test_client.py` is broken) |
| Security / auth | ❌ None |
| CI/CD, monitoring | ❌ None |
| Docs | ⚠️ README is out of date |

---

## Phase 0: Cleanup (½ day)

- [x] **Fix git.** `.git` is empty. Run `git init`, then make the first commit.
- [x] Add a `.gitignore` covering `__pycache__/`, `models/*.pth`, `models/distilbert_nsfw/`, `models/torch_cache/`, `*.pt`, `results/`, `logs/`, `.venv/`, `data/`.
- [x] Delete leftovers: `main.py.bak`, `content_detector.py.bak`, `region_policy.py.bak`, root `index.html` (`frontend/index.html` is the real one).
- [x] Move `ref.md` out of the repo (it's interview notes, not project code).
- [x] Don't commit `yolov8n.pt`. Ultralytics downloads it automatically, or a script can fetch it.
- [x] Split dependencies:
  - `requirements.txt`: what the services need at runtime
  - `requirements-train.txt`: `datasets`, `pandas`, `accelerate`, `scikit-learn`
  - `requirements-dev.txt`: `pytest`, `pytest-asyncio`, `respx`, `ruff`, `locust`
- [x] Add `aiohttp`, or rewrite `test_client.py` to use `httpx`.

---

## Phase 1: Make detection actually work (2–4 days). **Highest priority.**

### 1.1 Image model
- [x] Train the ResNet50 with `ai_pipelines/cnn_training.py` and save it to `models/nsfw_resnet.pth`.
  - Also unfreeze `layer4` for fine-tuning after the first few epochs. Training only the final layer gives ~85% accuracy at best.
  - Use separate transforms for training (augmented) and validation (no augmentation). Right now validation uses `RandomHorizontalFlip` and `ColorJitter` because both splits share one transform.
  - Add class weights or a balanced sampler if the classes are uneven.
- [x] **Alternative if you have no GPU or dataset:** load a ready-made open-source NSFW classifier (e.g. a Hugging Face ViT NSFW model) behind the same `analyze_image()` interface.
- [x] Remove YOLO, or give it a real job. Right now "a person is present" pushes the score to 0.5, which is noise. Better uses: only run the NSFW classifier on crops around detected people, or drop YOLO to save latency.
- [x] Fix `models.resnet50(pretrained=False)` (deprecated) → `weights=None`.

### 1.2 Text model
- [x] Get a real dataset, e.g. Jigsaw Toxic Comments or a sexual-content subset of it, as CSV with `text,label` columns.
- [x] Fix `distilbert_tuning.py`:
  - `warmup_steps=500` is larger than the whole dummy dataset. Use `warmup_ratio=0.1`.
  - Pass a `compute_metrics` function (accuracy, precision, recall, F1).
  - Use `padding` with a `DataCollatorWithPadding` instead of `max_length` (faster).
  - Make the dataset path configurable with an environment variable.
- [x] In `text_service/classifier.py`, don't download the base DistilBERT when a custom model exists (it currently loads both).
- [x] Improve the fallback: match whole words with a regex (right now `"sex"` matches "Sussex", `"dick"` matches "Dickens").

### 1.3 Evaluation (you'll be asked about this in interviews)
- [x] Add `ai_pipelines/evaluate.py`. It should produce a confusion matrix, precision, recall, F1 and ROC-AUC on a held-out test set.
- [x] **Calibrate thresholds.** Choose the per-region thresholds in `region_policy.py` from the precision/recall curve instead of guessing.
- [x] Save the results to `docs/model_report.md`.

---

## Phase 2: Fix the video pipeline (2–3 days)

- [x] **Partial MP4s can't be decoded.** MP4 files usually store their index (the `moov` atom) at the end, so `cv2.VideoCapture` fails on a half-uploaded file. In `stream_processor.py`, the code then **returns immediately** and never analyzes the video.
  - Fix: retry opening until the upload completes instead of returning, **or**
  - Better: pipe the incoming bytes into `ffmpeg -i pipe:0 -vf fps=1 -f image2pipe ...` and decode frames as they arrive, **or**
  - Require fragmented MP4 / WebM on the client (`MediaRecorder` produces WebM).
- [x] **Pass the region threshold to the video service.** It hardcodes `>= 0.7`. For MIDDLE_EAST (0.9) it stops scanning at 0.75 without blocking, so the rest of the video goes unchecked. Send the threshold in the first WebSocket message.
- [x] **Signal the end of the upload.** The frontend never tells the server it's done. Send `{"event":"eof"}` as a text frame, have the gateway forward it, and have the video service set `upload_complete` when it arrives. Then send a final `{"event":"complete","safe":true}` to the client.
- [x] **Performance:** the tortoise analyzes *every* frame (30 HTTP calls per second of video). Replace it with:
  - Sample 1–2 frames per second, plus extra frames when the scene changes (histogram difference).
  - Batch frames (e.g. 8 at a time) into one model call.
  - Load the model inside the video service, or use gRPC, instead of one HTTP POST per frame.
- [x] Rename the "Floyd's Tortoise & Hare" wording. Call it *two-speed sampling: a coarse look-ahead plus dense sequential scanning*. It isn't Floyd's cycle detection, and interviewers will notice.
- [x] Add a `POST /scan/video` endpoint for non-streaming uploads (the README promises one).
- [x] Enforce a maximum video size and duration.

---

## Phase 3: API quality (1–2 days)

- [x] Define request and response models with Pydantic for every endpoint. Use the same response shape everywhere:
  ```json
  {"safe": false, "action": "block", "confidence": 0.91, "categories": {...}, "region": "EU", "model_version": "resnet50-v1", "latency_ms": 84}
  ```
- [x] Use one shared `httpx.AsyncClient` per service, created at startup in a FastAPI `lifespan`, with timeouts (it's currently created per request with no timeout).
- [x] Map errors properly: 400 for bad input, 413 for files that are too large, 503 when a backend service is down, 504 on timeout. Don't return `str(e)` to clients.
- [x] Check file types by their actual bytes (magic numbers), not only the `content_type` header. Reject images over ~10 MB. Guard against decompression bombs (`Image.MAX_IMAGE_PIXELS`).
- [x] Make the gateway's `/health` check all backend services and report model status.
- [x] Put the API under `/v1/`.
- [x] Optional: `POST /scan/batch` for several images at once.

---

## Phase 4: Security (1–2 days)

- [x] **Authentication:** API keys (`X-API-Key`) or JWT on the gateway. Only the gateway should be reachable from outside. Keep the internal services on the Docker network without published ports.
- [x] **Don't let the client choose the region.** Look it up from the API key or tenant config, or from GeoIP. Otherwise a client can always pick the loosest thresholds.
- [x] Rate limiting (e.g. `slowapi`, or Redis token bucket).
- [x] CORS: replace `allow_origins=["*"]` with a configured list. Also, `["*"]` combined with `allow_credentials=True` doesn't work as intended in browsers.
- [x] Privacy: never store uploaded content; delete temp video files (already done in `finally`); don't log the text being scanned.
- [x] Add an audit log of decisions (hash of the content, verdict, confidence, region, timestamp). Needed for appeals and compliance.

---

## Phase 5: Frontend (1–2 days)

- [x] Tabs for **Image / Text / Video** (only video streaming exists now).
- [x] Region dropdown (for the demo only; real enforcement happens on the server).
- [x] Upload progress bar and a confidence meter, with a clear ALLOWED or BLOCKED result.
- [x] Image preview, blurred when blocked.
- [x] Gateway URL in config instead of hardcoded `ws://localhost:8000`.
- [x] Serve the frontend from the gateway (`StaticFiles`) or an nginx container, so it isn't opened as a local `file://`.
- [ ] Optional: rebuild it in React with a component structure.

---

## Phase 6: Testing (2 days)

- [x] `tests/unit/`
  - `test_region_policy.py`: threshold boundaries, unknown region falls back to DEFAULT
  - `test_text_classifier.py`: fallback scoring, empty text, whole-word matching
  - `test_image_scoring.py`: the weighted confidence formula, capped at 1.0
- [x] `tests/api/`: gateway endpoints with backend services mocked (`respx`). Cover safe, blocked, backend down, bad file type and oversized file.
- [x] `tests/integration/`: `docker compose up`, then real requests with small sample files (safe ones only in the repo).
- [x] Video: a test that streams a short clip and checks that the `complete` and `blocked` events arrive.
- [ ] Load test with `locust`. Record requests per second and p95 latency in the README. _(locustfile written at `tests/load/locustfile.py`; not run yet)_

---

## Phase 7: DevOps and observability (1–2 days)

- [x] **CI (GitHub Actions):** `ruff` lint → `pytest` → Docker build on every push and PR.
- [x] Docker:
  - Build one smaller image per service (the text service doesn't need ultralytics or OpenCV).
  - Use CPU-only torch wheels for smaller images.
  - Add `healthcheck:` blocks in `docker-compose.yml` and use `depends_on: condition: service_healthy`.
  - Remove the hardcoded `e:/nsfw_dataset_v1` mount and use a `.env` variable instead.
  - Remove `volumes: .:/app` in production (it's fine for development).
- [x] Config: a single `settings.py` per service using `pydantic-settings`, plus a `.env.example`.
- [x] Structured JSON logging with a request ID that's passed through gateway → service.
- [x] A Prometheus `/metrics` endpoint (request count, latency, block rate per region), optionally with a Grafana dashboard.
- [ ] Optional: deploy to a cloud VM, Render or Railway so you have a live demo link for your resume.
- [ ] Optional at scale: a queue (Redis/Celery) for video jobs, and model serving with TorchServe, Triton or ONNX Runtime.

---

## Phase 8: Documentation (1 day)

- [x] Rewrite `README.md`:
  - Architecture diagram (gateway, services, models)
  - How to run (Docker and `run.ps1`), how to train, how to test
  - API reference (FastAPI's `/docs`, plus example requests)
  - Model metrics from Phase 1.3
  - Known limitations and future work
- [x] `docs/DESIGN.md`: why microservices, why WebSocket streaming, why two-speed sampling, why per-region thresholds, and the trade-offs considered.
- [ ] A screenshot or GIF of the frontend blocking a video.

---

## Definition of done

The project is "complete" when all of these are true:

1. `git clone && docker compose up` starts everything, with health checks passing.
2. Explicit images and text are **actually blocked**, with published precision and recall.
3. Video streaming blocks mid-upload **and** reports completion for safe videos.
4. Every endpoint has authentication, input validation, size limits and consistent error responses.
5. `pytest` passes in CI, with coverage of policies, classifiers and gateway routes.
6. The README matches the code, and the evaluation report and design doc exist.

## Suggested schedule (~2–3 weeks part-time)

| Week | Focus |
|---|---|
| 1 | Phase 0 → Phase 1 (models + evaluation) → Phase 2 (video fixes) |
| 2 | Phase 3 (API) → Phase 4 (security) → Phase 6 (tests) |
| 3 | Phase 5 (frontend) → Phase 7 (CI/Docker) → Phase 8 (docs) |
