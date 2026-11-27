"""Incremental video scanning.

Bytes are piped into ffmpeg *while they are still arriving*. ffmpeg decodes and samples frames
(one every SAMPLE_INTERVAL seconds, plus any scene cut) and emits them as raw 224x224 RGB, which
are sent to the image service in batches. Scanning stops as soon as a frame reaches the region's
threshold, so an explicit upload is rejected mid-stream.

Container caveat: streamable formats (WebM/MKV, fragmented or "faststart" MP4) decode
incrementally. A regular MP4 stores its index (moov atom) at the end, so nothing can be decoded
until the last byte arrives; for those the scanner falls back to decoding the completed temp file.
Either way the upload is not accepted until the scan has finished.
"""
from __future__ import annotations

import asyncio
import io
import logging
import os
import shutil
import subprocess
import tempfile
from collections.abc import Awaitable, Callable

from PIL import Image

logger = logging.getLogger("video_service.scanner")

FRAME_SIZE = 224
FRAME_BYTES = FRAME_SIZE * FRAME_SIZE * 3
FFMPEG = os.getenv("FFMPEG_BIN") or shutil.which("ffmpeg") or "ffmpeg"

SAMPLE_INTERVAL = float(os.getenv("SAMPLE_INTERVAL", "0.5"))  # seconds between sampled frames
SCENE_THRESHOLD = float(os.getenv("SCENE_THRESHOLD", "0.4"))  # ffmpeg scene-change score
BATCH_SIZE = int(os.getenv("FRAME_BATCH_SIZE", "8"))
MAX_FRAMES = int(os.getenv("MAX_SAMPLED_FRAMES", "1200"))  # 10 min at 2 fps

Analyzer = Callable[[list[bytes]], Awaitable[list[float]]]
Reporter = Callable[[dict], Awaitable[None]]


def ffmpeg_command(source: str) -> list[str]:
    vf = (f"select='isnan(prev_selected_t)+gte(t-prev_selected_t\\,{SAMPLE_INTERVAL})"
          f"+gt(scene\\,{SCENE_THRESHOLD})',scale={FRAME_SIZE}:{FRAME_SIZE}")
    return [FFMPEG, "-hide_banner", "-loglevel", "error", "-i", source, "-an", "-sn", "-vf", vf,
            "-fps_mode", "vfr", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]


def frame_to_jpeg(raw: bytes) -> bytes:
    buf = io.BytesIO()
    Image.frombytes("RGB", (FRAME_SIZE, FRAME_SIZE), raw).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _read_exact(stream, n: int) -> bytes:
    """Blocking read of exactly n bytes (or fewer at EOF)."""
    parts, remaining = [], n
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            break
        parts.append(chunk)
        remaining -= len(chunk)
    return b"".join(parts)


class VideoScanner:
    """Scan one video. Call ``feed()`` with chunks, then ``finish()`` (or use ``scan_file``)."""

    def __init__(self, analyzer: Analyzer, threshold: float, report: Reporter | None = None):
        self.analyzer = analyzer
        self.threshold = threshold
        self.report = report or (lambda _msg: asyncio.sleep(0))
        self.frames_analyzed = 0
        self.max_confidence = 0.0
        self.blocked = False
        self.error: str | None = None
        self.bytes_received = 0
        self._decoded_from_stream = 0
        self._proc: subprocess.Popen | None = None
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=BATCH_SIZE * 4)
        self._tasks: list[asyncio.Task] = []
        self._tmp_path: str | None = None
        self._tmp = None

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        fd, self._tmp_path = tempfile.mkstemp(suffix=".video")
        self._tmp = os.fdopen(fd, "wb")
        self._proc = self._spawn("pipe:0")
        self._tasks = [asyncio.create_task(self._read_frames(self._proc, from_stream=True)),
                       asyncio.create_task(self._analyze_loop())]

    @property
    def done(self) -> bool:
        return self.blocked or self.error is not None

    async def feed(self, chunk: bytes) -> None:
        if self.done:
            return
        self.bytes_received += len(chunk)
        self._tmp.write(chunk)
        proc = self._proc
        if proc and proc.poll() is None:
            try:
                await asyncio.to_thread(self._write_stdin, proc, chunk)
            except (BrokenPipeError, OSError, ValueError):
                pass  # ffmpeg gave up on the stream (e.g. non-streamable MP4); the file fallback covers it

    async def finish(self) -> dict:
        """Signal end of upload, wait for remaining frames, and return the summary."""
        self._tmp.close()
        proc = self._proc
        if proc and proc.stdin and not proc.stdin.closed:
            try:
                await asyncio.to_thread(proc.stdin.close)
            except OSError:
                pass
        reader, analyzer = self._tasks
        await reader

        if not self.done and self._decoded_from_stream == 0 and self.bytes_received:
            # Nothing decodable while streaming (moov atom at end): decode the completed file.
            logger.info("No frames decoded from stream; falling back to file decode")
            file_proc = self._spawn(self._tmp_path)
            self._proc = file_proc
            await self._read_frames(file_proc, from_stream=False)

        await self._queue.put(None)  # sentinel for the analyzer
        await analyzer
        self.close()
        return self.summary()

    def close(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.kill()
        for t in self._tasks:
            if not t.done():
                t.cancel()
        if self._tmp and not self._tmp.closed:
            self._tmp.close()
        if self._tmp_path and os.path.exists(self._tmp_path):
            try:
                os.remove(self._tmp_path)
            except OSError:
                logger.warning("Could not remove temp file %s", self._tmp_path)

    def summary(self) -> dict:
        if self.error:
            return {"event": "error", "message": self.error, "frames_analyzed": self.frames_analyzed}
        if self.frames_analyzed == 0:
            return {"event": "error", "message": "No decodable video frames", "frames_analyzed": 0}
        return {"event": "blocked" if self.blocked else "complete", "safe": not self.blocked,
                "max_confidence": round(self.max_confidence, 4), "frames_analyzed": self.frames_analyzed}

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _spawn(source: str) -> subprocess.Popen:
        return subprocess.Popen(ffmpeg_command(source), stdin=subprocess.PIPE if source == "pipe:0" else
                                subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    @staticmethod
    def _write_stdin(proc: subprocess.Popen, chunk: bytes) -> None:
        proc.stdin.write(chunk)
        proc.stdin.flush()

    async def _read_frames(self, proc: subprocess.Popen, from_stream: bool) -> None:
        while not self.done:
            raw = await asyncio.to_thread(_read_exact, proc.stdout, FRAME_BYTES)
            if len(raw) < FRAME_BYTES:
                break
            if from_stream:
                self._decoded_from_stream += 1
            await self._queue.put(raw)
            if self.frames_analyzed + self._queue.qsize() >= MAX_FRAMES:
                logger.warning("Reached MAX_SAMPLED_FRAMES=%d; stopping decode", MAX_FRAMES)
                break
        if proc.poll() is None and self.done:
            proc.kill()
        await asyncio.to_thread(proc.wait)

    async def _analyze_loop(self) -> None:
        finished = False
        while not finished and not self.done:
            first = await self._queue.get()
            if first is None:
                break
            batch = [first]
            while len(batch) < BATCH_SIZE and not self._queue.empty():
                item = self._queue.get_nowait()
                if item is None:
                    finished = True
                    break
                batch.append(item)
            try:
                jpegs = await asyncio.to_thread(lambda b=batch: [frame_to_jpeg(f) for f in b])
                scores = await self.analyzer(jpegs)
            except Exception as e:  # noqa: BLE001 - fail closed: an unscannable video is not "safe"
                logger.exception("Frame analysis failed")
                self.error = f"Frame analysis failed: {e.__class__.__name__}"
                await self.report({"event": "error", "message": self.error})
                break
            for score in scores:
                idx = self.frames_analyzed
                self.frames_analyzed += 1
                self.max_confidence = max(self.max_confidence, score)
                if score >= self.threshold:
                    self.blocked = True
                    await self.report({"event": "blocked", "sample": idx, "confidence": round(score, 4)})
                    break
                await self.report({"event": "frame", "sample": idx, "confidence": round(score, 4)})
        # Drain so a producer blocked on a full queue can exit.
        while not self._queue.empty():
            self._queue.get_nowait()


async def scan_file(path: str, analyzer: Analyzer, threshold: float, report: Reporter | None = None) -> dict:
    """Scan a complete video file (used by the non-streaming HTTP endpoint)."""
    scanner = VideoScanner(analyzer, threshold, report)
    scanner._tmp_path = None
    scanner._proc = scanner._spawn(path)
    scanner._decoded_from_stream = 1  # disable the stream->file fallback
    reader = asyncio.create_task(scanner._read_frames(scanner._proc, from_stream=False))
    analyzer_task = asyncio.create_task(scanner._analyze_loop())
    await reader
    await scanner._queue.put(None)
    await analyzer_task
    if scanner._proc.poll() is None:
        scanner._proc.kill()
    return scanner.summary()
