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
    calibrated_at: float | None = None
    calibration_age_seconds: int | None = None
    scans_since_calibration: int = 0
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
    save_raw: bool = False


class TagSuggestionSchema(BaseModel):
    name: str
    confidence: float
    category: str = "theme"


class ClassificationSchema(BaseModel):
    material: str = "T"
    material_confidence: float = 0.5
    symmetry: str = ""
    symmetry_confidence: float = 0.0
    has_edge: bool = False
    has_corner: bool = False
    has_center: bool = True
    border_code: str = ""
    border_confidence: float = 0.0
    suggested_tags: list[TagSuggestionSchema] = Field(default_factory=list)
    dominant_colors: list[str] = Field(default_factory=list)
    similar_napkin_ids: list[int] = Field(default_factory=list)
    embedding: list[float] | None = None
    engine: str = "cv"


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
    classification: ClassificationSchema | None = None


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


class LiveStatusResponse(BaseModel):
    active: bool
    detected: bool
    stable: bool
    stability_score: float = 0.0
    shape: str | None = None
    suggested_size_category: str | None = None
    unfolded_width_mm: float | None = None
    unfolded_height_mm: float | None = None
    folded_width_cm: float | None = None
    folded_height_cm: float | None = None
    angle_deg: float | None = None
    confidence: float = 0.0
    quad_norm: list[list[float]] | None = None
    latency_ms: float = 0.0
