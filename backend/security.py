"""Small, dependency-free security helpers.

- Optional password gate (``APP_PASSWORD``): when set, the Streamlit UI requires it.
  The server binds to localhost by default (.streamlit/config.toml). Set APP_PASSWORD
  before exposing the app beyond your machine.
- In-process rate limiters to protect CPU inference and the Gemini quota from flooding.
"""

from __future__ import annotations

from collections import deque
import hmac
from threading import Lock
import time

from backend.config import get_settings


def is_auth_configured() -> bool:
    """True when APP_PASSWORD is set and the login gate is active."""
    return get_settings().auth_configured


def verify_app_password(candidate: str) -> bool:
    """Constant-time password check. Returns True when auth is not configured (local mode)."""
    settings = get_settings()
    if not settings.auth_configured:
        return True
    expected = settings.app_password or ""
    return hmac.compare_digest(str(candidate).encode("utf-8"), expected.encode("utf-8"))


class RateLimiter:
    """Sliding-window in-process rate limiter (thread-safe)."""

    def __init__(self, max_calls: int, window_seconds: float):
        if max_calls <= 0 or window_seconds <= 0:
            raise ValueError("max_calls and window_seconds must be positive")
        self.max_calls = int(max_calls)
        self.window_seconds = float(window_seconds)
        self._calls: dict[str, deque[float]] = {}
        self._lock = Lock()

    def allow(self, key: str = "global", now: float | None = None) -> bool:
        """Record a call and return True if it is within the limit, else False."""
        now = time.monotonic() if now is None else float(now)
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._calls.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_calls:
                return False
            bucket.append(now)
            return True

    def reset(self) -> None:
        with self._lock:
            self._calls.clear()


# One analysis click = one call (image) or one call (video). Generous for humans, stops floods.
ANALYSIS_LIMITER = RateLimiter(max_calls=60, window_seconds=60.0)
# Protects the configured Gemini API quota from runaway loops.
GEMINI_LIMITER = RateLimiter(max_calls=10, window_seconds=60.0)
# Slows down password guessing on the optional login gate.
LOGIN_LIMITER = RateLimiter(max_calls=5, window_seconds=60.0)
