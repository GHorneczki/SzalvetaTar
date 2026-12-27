from __future__ import annotations

from pydantic import BaseModel, Field

from szalvetatar.config import (
    DEFAULT_CAMERA_INDEX,
    DEFAULT_FOLD_DIVISOR,
    PREVIEW_FPS,
    PREVIEW_HEIGHT,
    PREVIEW_WIDTH,
)


class HealthResponse(BaseModel):
    status: str = "ok"
    camera_open: bool
    camera_index: int | None
    preview_resolution: tuple[int, int]
    fps: float
    fourcc: str = ""
    stream_fps: float = 0.0
    calibrated: bool
    has_empty_mat_reference: bool
    exposure_auto: bool = True
    exposure_value: float | None = None
    capturing: bool = False


class CameraExposureRequest(BaseModel):
    auto: bool | None = None
    exposure: float | None = None
    step: int | None = None


class CameraOpenRequest(BaseModel):
    camera_index: int = Field(default=DEFAULT_CAMERA_INDEX, ge=0)
    width: int = Field(default=PREVIEW_WIDTH, gt=0)
    height: int = Field(default=PREVIEW_HEIGHT, gt=0)
    fps: int | None = Field(default=PREVIEW_FPS, gt=0)


class CalibrationResponse(BaseModel):
    image_size: tuple[int, int]
    detected_markers: int
    detected_corners: int
    reprojection_error_mm: float
    px_per_mm_approx: float
    legacy_pattern_used: bool
    mat_roi_mm: list[float] | None = None


class ReferenceResponse(BaseModel):
    mat_roi_mm: list[float]
    message: str


class CaptureRequest(BaseModel):
    padding_mm: float = Field(default=2.0, ge=0.0, le=50.0)
    fold_divisor: float = Field(default=DEFAULT_FOLD_DIVISOR, gt=0.0)
    save_raw: bool = True


class CaptureResponse(BaseModel):
    capture_id: str
    shape: str
    suggested_size_category: str
    unfolded_width_mm: float
    unfolded_height_mm: float
    folded_width_cm: float
    folded_height_cm: float
    angle_deg: float
    rectangularity: float
    circularity: float
    solidity: float
    confidence: float
    notes: list[str]
    cropped_url: str
    mat_url: str
    overlay_url: str
    raw_url: str | None = None
    quad_norm: list[list[float]]
    rotation_deg: int = 0


class RecropRequest(BaseModel):
    quad_norm: list[list[float]] = Field(min_length=4, max_length=4)
    rotation_deg: int = 0
    fold_divisor: float = Field(default=DEFAULT_FOLD_DIVISOR, gt=0.0)


class RotateRequest(BaseModel):
    clockwise: bool = True


class RotateResponse(BaseModel):
    capture_id: str
    width: int
    height: int
    cropped_url: str
