"""Configuration and environment access.

Secrets are read from environment variables only. Never hardcode or expose keys.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    # Load .env if present (local development). No-op if missing.
    load_dotenv()
except Exception:
    # python-dotenv not installed; environment variables can still be used.
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = DATA_DIR / "reports"
DB_PATH = DATA_DIR / "detections.db"

# Resource limits enforced in backend and UI (keep .streamlit/config.toml maxUploadSize in sync).
MAX_IMAGE_MB = 15
MAX_VIDEO_MB = 25
MAX_IMAGE_PIXELS = 25_000_000  # ~5000 x 5000; guards against decompression bombs


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str | None = field(repr=False)
    app_password: str | None = field(repr=False)
    gemini_model: str
    model_path: Path
    db_path: Path
    reports_dir: Path

    @property
    def gemini_configured(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key.strip())

    @property
    def auth_configured(self) -> bool:
        return bool(self.app_password and self.app_password.strip())


def _resolve_model_path() -> Path:
    raw = os.getenv("MODEL_PATH", "").strip()
    if not raw:
        return MODELS_DIR / "best_model.pth"
    path = Path(raw).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def get_settings() -> Settings:
    api_key = os.getenv("GEMINI_API_KEY")
    app_password = os.getenv("APP_PASSWORD")
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    return Settings(
        gemini_api_key=api_key.strip() if api_key else None,
        app_password=app_password.strip() if app_password else None,
        gemini_model=model_name,
        model_path=_resolve_model_path(),
        db_path=DB_PATH,
        reports_dir=REPORTS_DIR,
    )


def display_path(path: str | Path) -> str:
    """Return a safe, relative display path for UI/logs (never a full host path when avoidable)."""
    p = Path(path)
    try:
        return p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except (OSError, ValueError):
        return p.name or "configured path"


def sanitize_error(error: BaseException | str, limit: int = 400) -> str:
    """Return a short, single-line error description without local host/project paths.

    Accepts an exception (the type name is included) or an already-formatted string.
    Never pass secrets/API keys in error text; this helper only strips local paths.
    """
    if isinstance(error, BaseException):
        detail = str(error).strip()
        text = f"{type(error).__name__}: {detail}" if detail else type(error).__name__
    else:
        text = str(error).strip()

    replacements: list[tuple[str, str]] = []
    roots = {str(PROJECT_ROOT), PROJECT_ROOT.as_posix()}
    for root in roots:
        if root:
            replacements.append((root, "."))
    try:
        home = str(Path.home())
        if home:
            replacements.append((home, "~"))
    except RuntimeError:
        pass
    for var in ("TEMP", "TMP", "TMPDIR"):
        tmp = os.getenv(var, "").strip()
        if tmp:
            replacements.append((tmp, "<temp>"))
            replacements.append((tmp.replace("\\", "/"), "<temp>"))

    # Longest prefixes first so nested paths (project inside home) are stripped cleanly.
    for needle, repl in sorted(replacements, key=lambda item: len(item[0]), reverse=True):
        text = text.replace(needle, repl)

    text = " ".join(text.split())
    if len(text) > limit:
        text = text[:limit].rstrip() + " ... (truncated)"
    return text


def ensure_runtime_dirs() -> None:
    """Create runtime directories if they do not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
