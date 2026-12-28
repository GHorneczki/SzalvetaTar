from __future__ import annotations

import os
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

# Preview mode (standard 4:3 full-sensor MJPG capture for low latency & Pi compatibility)
PREVIEW_WIDTH = 640
PREVIEW_HEIGHT = 480
PREVIEW_FPS = 30
PREVIEW_INTERVAL_MS = 33

# Photo mode
PHOTO_WIDTH = 3264
PHOTO_HEIGHT = 2448
PHOTO_STABILIZATION_FRAMES = 4
PHOTO_JPEG_QUALITY = 95

# ChArUco calibration board (ChArUco v2 | 10 x 10 | square 45 mm | marker 32.4 mm | DICT_5X5_100)
CHARUCO_SQUARES_X = 10
CHARUCO_SQUARES_Y = 10
CHARUCO_SQUARE_LENGTH_MM = 45.0
CHARUCO_MARKER_LENGTH_MM = 32.4
CHARUCO_DICTIONARY = "DICT_5X5_100"

# Canonical rectified board canvas
BOARD_MARGIN_MM = 35.0
RECTIFIED_PX_PER_MM = 5.0
PREVIEW_RECTIFIED_PX_PER_MM = 2.0

# Folded size measurement & taxonomy thresholds (mm)
DEFAULT_FOLD_DIVISOR = 2.0
SIZE_TOLERANCE_MM = 2.5
ELONGATED_ASPECT_RATIO = 1.15
MINI_MAX_MM = 105.0
FAGYIS_MAX_LONG_MM = 135.0
FAGYIS_MAX_SHORT_MM = 105.0
KIS_HOSSZU_MAX_SHORT_MM = 110.0
KIS_HOSSZU_MAX_LONG_MM = 190.0
NAGY_HOSSZU_MAX_SHORT_MM = 135.0
NAGY_HOSSZU_MAX_LONG_MM = 220.0
STANDARD_SQUARE_BOX_LIMITS_MM: tuple[tuple[float, str], ...] = (
    (130.0, "13"),
    (150.0, "15"),
    (175.0, "18"),
    (210.0, "21"),
    (230.0, "23"),
)

# Camera Agent service (Phase 2)
AGENT_HOST = "0.0.0.0"
AGENT_PORT = 8001
AGENT_STREAM_FPS = 20
AGENT_STREAM_MAX_WIDTH = 800
AGENT_STREAM_JPEG_QUALITY = 70
AGENT_STATE_DIR = CAPTURES_DIR / "agent_state"

# Live-crop asynchronous preview detection (Phase 6)
LIVE_DETECT_FPS = 8
LIVE_DETECT_PX_PER_MM = 0.75
LIVE_EMA_ALPHA = 0.38
LIVE_STABILITY_MM = 2.5

# Automatic classification & similarity learning (Phase 7)
MODELS_DIR = Path(os.environ.get("SZALVETATAR_MODELS_DIR", str(PROJECT_ROOT / "models")))
AUTO_TAG_PREFILL_CONFIDENCE = 0.72
CLASSIFY_KNN_TOP_K = 5
CLASSIFY_KNN_MIN_SIM = 0.80

# NAS Core Server (Phase 3)
SERVER_HOST = "0.0.0.0"
SERVER_PORT = 8000
DATA_DIR = Path(os.environ.get("SZALVETATAR_DATA_DIR", str(PROJECT_ROOT / "data")))
CAMERA_AGENT_URL = os.environ.get(
    "SZALVETATAR_CAMERA_AGENT_URL", f"http://127.0.0.1:{AGENT_PORT}"
)
FRONTEND_DIST_DIR = Path(
    os.environ.get("SZALVETATAR_STATIC_DIR", str(PROJECT_ROOT / "frontend" / "dist"))
)
THUMBNAIL_MAX_PX = 400



