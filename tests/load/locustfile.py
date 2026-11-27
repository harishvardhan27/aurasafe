"""Load test for the gateway.

    pip install locust
    locust -f tests/load/locustfile.py --host http://localhost:8000 -u 20 -r 5 -t 2m --headless

Set AURASAFE_API_KEY if the gateway requires keys (and raise RATE_LIMIT_PER_MINUTE for the test).
Record requests/s and p95 latency per endpoint in docs/MODEL_REPORT.md or the README.
"""
import io
import os
import random

from locust import HttpUser, between, task
from PIL import Image

HEADERS = {"X-API-Key": os.environ["AURASAFE_API_KEY"]} if os.getenv("AURASAFE_API_KEY") else {}
TEXTS = ["Have a great day!", "Meeting moved to 3pm", "This product is amazing", "Let's grab lunch tomorrow"]


def random_jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), tuple(random.randrange(256) for _ in range(3))).save(buf, "JPEG")
    return buf.getvalue()


IMAGES = [random_jpeg() for _ in range(10)]


class ModerationUser(HttpUser):
    wait_time = between(0.1, 0.5)

    @task(3)
    def scan_text(self):
        self.client.post("/v1/scan/text", json={"text": random.choice(TEXTS)}, headers=HEADERS)

    @task(2)
    def scan_image(self):
        self.client.post("/v1/scan/image", files={"file": ("x.jpg", random.choice(IMAGES), "image/jpeg")},
                         headers=HEADERS)
