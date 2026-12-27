from __future__ import annotations

from pathlib import Path

APP_NAME = "SzalvétaTár"
ORGANIZATION_NAME = "SzalvetaTar"
WINDOW_TITLE = "SzalvétaTár - Kamera teszt"

DEFAULT_WINDOW_WIDTH = 1300
DEFAULT_WINDOW_HEIGHT = 900


def _resolve_project_root() -> Path:
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").is_file():
        return candidate
    return Path.cwd()


PROJECT_ROOT = _resolve_project_root()
CAPTURES_DIR = PROJECT_ROOT / "captures"

DEFAULT_CAMERA_INDEX = 1

# Preview mode
PREVIEW_WIDTH = 1600
PREVIEW_HEIGHT = 1200
PREVIEW_FPS = 30
PREVIEW_INTERVAL_MS = 33

# Photo mode
PHOTO_WIDTH = 3264
PHOTO_HEIGHT = 2448
PHOTO_STABILIZATION_FRAMES = 8
PHOTO_JPEG_QUALITY = 95
