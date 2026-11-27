# AuraSafe design notes

This document explains *why* the system is built the way it is, and which trade-offs were made.

## 1. Goals

1. **Block before publish.** Content is checked during upload, so explicit material never reaches storage or other users.
2. **One API for three kinds of content.** Images, text and video go through the same gateway and return the same response shape.
3. **Region-specific rules.** The same model score can be allowed in one region and blocked in another.
4. **Fail closed.** If a scan cannot be completed, the content is *not* treated as safe.

## 2. Architecture

```
                  ┌──────────────────────────── internal network ────────────────────────────┐
 browser / API    │                                                                          │
 client ──HTTPS──▶│  Gateway :8000 ──HTTP──▶ Image service :8001  (MobileNetV3/ResNet50)     │
   (X-API-Key)    │   auth, region,  ──HTTP──▶ Text service  :8003  (DistilBERT)             │
                  │   validation,    ──WS────▶ Video service :8002 ──HTTP batch──▶ Image svc   │
                  │   policy, audit,                (ffmpeg frame sampling)                  │
                  │   metrics                                                                │
                  └──────────────────────────────────────────────────────────────────────────┘
```

| Component | Owns | Does not own |
|---|---|---|
| Gateway | Authentication, rate limiting, region resolution, upload validation (size and file signature), the allow/block decision, audit log, metrics | Any ML |
| Image service | Decoding images, running the classifier, turning class probabilities into one explicit score | Policy decisions |
| Text service | Tokenising text and scoring it | Policy decisions |
| Video service | Decoding video while it arrives, sampling frames, batching them, stopping early | Scoring individual frames (it calls the image service) |

**Why microservices?** The models have very different resource needs. The image model wants a GPU; the gateway is I/O-bound. Separate services let each one scale on its own (for example 3 image replicas, 1 text replica), and the gateway image ships with no PyTorch at all. The cost is extra network hops (one call for images and text; a batched call every few frames for video) and more moving parts to deploy. That cost is why the internal calls use a shared keep-alive `httpx` client and batch endpoints.

**Why the services never decide allow/block:** the thresholds are product policy and change far more often than the models. Keeping them in one place (the gateway plus `config/region_policy.json`) means a policy change never requires retraining or redeploying a model service.

## 3. Request flows

### Image or text
1. The gateway authenticates the `X-API-Key` and looks up the key's region. Clients cannot pick a looser region; the demo override is refused at startup outside dev mode.
2. The upload is checked against size limits, and its real type is read from its first bytes (a `.png` that is really HTML gets a 415 before any model runs).
3. The service returns `{confidence, categories, model_version}`. The gateway applies `confidence >= threshold[region][type]` → block.
4. An audit line is appended with the **SHA-256 of the content**, never the content itself, plus the verdict, threshold, region, hashed key id and request id.

### Video stream (the core feature)
```
client                gateway                          video service                 image service
  │── connect ws ──────▶│ auth via ?api_key=…             │                              │
  │◀── connected ───────│                                 │                              │
  │── {filename} ──────▶│ region → threshold              │                              │
  │                     │── connect ws, {threshold} ─────▶│ spawn ffmpeg (stdin pipe)    │
  │── chunk ───────────▶│── chunk ───────────────────────▶│ → ffmpeg → 224×224 frames    │
  │                     │                                 │── batch of ≤8 JPEG frames ──▶│
  │◀── analyzing ───────│◀── frame {confidence} ──────────│◀── scores ───────────────────│
  │── chunk … ─────────▶│                                 │                              │
  │◀── blocked ─────────│◀── blocked (score ≥ threshold) ─│ kill ffmpeg                  │
  │   (socket closed 1008, rest of the upload never sent)                                │
  │── {"event":"eof"} ─▶│  …or, if nothing was explicit…  │                              │
  │◀── complete ────────│◀── complete {max, frames} ──────│                              │
```

## 4. Key decisions and trade-offs

### 4.1 Decoding video while it uploads
The original version wrote chunks to a temp file and opened it with OpenCV after 1 second. That rarely works. A normal MP4 stores its index (the `moov` atom) at the **end** of the file, so a partial MP4 cannot be opened. When it failed, the old code returned without scanning anything, and the video was effectively approved.

Now the bytes are piped into **ffmpeg's stdin** as they arrive:
- **Streamable formats** (WebM/MKV as produced by browser `MediaRecorder`, fragmented or "faststart" MP4) decode as they arrive, so blocking happens **mid-upload**. The tests check that the first verdict arrives before the upload finishes.
- **Regular MP4s** produce no frames until the end. The scanner then decodes the completed temp file. That is later, but still before the upload is accepted, so nothing explicit gets through.
- ffmpeg runs as a regular subprocess with blocking reads in worker threads, not `asyncio` subprocesses. Those behave differently on Windows event loops, and this way the same code runs natively on Windows and in Linux containers.

### 4.2 Frame sampling instead of "every frame"
The first version analysed *every* frame (30 HTTP calls per second of video) and also jumped ahead 5 seconds at a time, which it called "Floyd's tortoise and hare". It was not Floyd's cycle-detection algorithm (there is no cycle to find), and jumping ahead is impossible on a stream whose later bytes haven't arrived yet.

The replacement is one ffmpeg filter:
```
select='isnan(prev_selected_t) + gte(t - prev_selected_t, 0.5) + gt(scene, 0.4)'
```
It keeps a frame every 0.5 s **and** any frame where the scene changes sharply, so a short explicit insert between two sampled frames is still caught when it cuts in. That is about 15× fewer model calls than every frame. Frames are batched (up to 8 per request, sent as soon as any are ready, so there's no added waiting), and the image model scores a batch in one forward pass.

Trade-off: an explicit segment shorter than 0.5 s that does *not* start with a scene cut can be missed. Lower `SAMPLE_INTERVAL` for stricter tenants.

### 4.3 Per-region thresholds come from data
`ai_pipelines/evaluate.py` gives each region a **target recall** (EU 0.97 … MIDDLE_EAST 0.90). On the validation split it picks the highest threshold that still meets the target, then reports precision and recall at that threshold on the untouched test split. The result is written to `config/region_policy.json`, which the gateway loads at startup. So "EU is stricter" becomes a measurable statement: *catch ≥97% of explicit images, at a cost of X% false positives*.

> Open product question: the original thresholds made MIDDLE_EAST the *most lenient* region, and the calibration preserves that ordering. If that was not intended, change `REGION_RECALL_TARGETS` and re-run `python -m ai_pipelines.evaluate report`.

### 4.4 Image model: MobileNetV3 by default, ResNet50 optional
Both are supported by the same code (`common/nsfw_model.py`, shared by training and serving, so layer names and class order cannot drift). MobileNetV3-Large is about 5× cheaper at inference and trains on a laptop CPU in about 20 minutes on a 10k-image subset. ResNet50 (`--arch resnet50`) is the better choice with a GPU and the full dataset. Training uses ImageNet weights, trains only the new head for 2 epochs, then also unfreezes the last block with a 10× lower learning rate. Augmentation is applied only to the training split, and the loss is class-weighted.

The YOLOv8 person detector from v1 was removed. Its only effect was "a person is present → score 0.5", which adds latency and noise but no useful signal.

### 4.5 Text model
DistilBERT fine-tuned on **Civil Comments** (public, about 2M human-annotated news comments). A comment counts as explicit when `sexual_explicit ≥ 0.5` or `obscene ≥ 0.5`, and as safe when every toxicity score is under 0.1. Borderline rows are dropped. Without a trained model the service falls back to a whole-word keyword list. The old fallback used substring matching, so "Sussex" matched "sex" and "Dickens" matched "dick".

### 4.6 Failing closed
- Image model missing → **503**, not a fake "safe" score.
- Image service down during a video scan → the stream ends with `error`, not `complete`.
- Video with no decodable frames → `error`.
- Backend 5xx → **502** with no internal details. Connection refused → **503**; timeout → **504**.

### 4.7 Security
- API keys are compared in constant time; logs and the audit trail only contain a hashed key id.
- The region is tied to the API key (the client can't choose it). The override is demo-only and refused at startup in production.
- Token-bucket rate limiting per key. It lives in process memory, so with more than one gateway replica it must move to Redis.
- Upload type is checked from the file's first bytes. Size is capped on every endpoint. Pillow's pixel limit is set and its warning turned into an error, which rejects decompression bombs.
- CORS uses an explicit origin list. The analysis services are not published outside the Docker network. Containers run as a non-root user.
- No uploaded content is stored. Temp video files are deleted in `finally` blocks. The audit trail stores hashes only.

## 5. Observability
- **Logs:** one JSON object per line, including `service` and `request_id`. The gateway's `X-Request-ID` is passed to every internal call, so one upload can be traced across all four services.
- **Metrics** (`/metrics`, Prometheus): request count and latency per route, decisions per content type, region and action, backend errors by kind, open video streams, and rate-limit rejections.
- **Health:** `/health` is a liveness check; `/health/ready` also checks every backend and reports model status. Docker `depends_on` waits for the services to be healthy.

## 6. Scaling path
| Bottleneck | Next step |
|---|---|
| Image inference | GPU replicas; export to ONNX Runtime or TorchServe/Triton with dynamic batching |
| Long videos | Put video jobs on a queue (Redis/Celery or Kafka) and push results back over the socket |
| Rate limiting with replicas | Redis token bucket |
| Many tenants | Policy per tenant (not only per region) stored in a database, cached in the gateway |

## 7. Known limitations
- The video check is image-only: no audio and no temporal context (for example, motion).
- The text model is English-only and trained on news comments.
- `sexy` vs `porn` labels in the web-scraped image dataset are noisy; see `docs/MODEL_REPORT.md`.
