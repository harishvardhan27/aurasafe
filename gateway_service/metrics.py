from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter("aurasafe_requests_total", "HTTP requests", ["route", "method", "status"])
LATENCY = Histogram("aurasafe_request_latency_seconds", "Request latency", ["route"],
                    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60))
DECISIONS = Counter("aurasafe_decisions_total", "Moderation decisions", ["content_type", "region", "action"])
BACKEND_ERRORS = Counter("aurasafe_backend_errors_total", "Backend call failures", ["service", "kind"])
ACTIVE_STREAMS = Gauge("aurasafe_active_video_streams", "Open video upload streams")
RATE_LIMITED = Counter("aurasafe_rate_limited_total", "Requests rejected by the rate limiter")
