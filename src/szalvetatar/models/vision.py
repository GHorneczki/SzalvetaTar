from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np

from szalvetatar.config import (
    CHARUCO_DICTIONARY,
    CHARUCO_MARKER_LENGTH_MM,
    CHARUCO_SQUARE_LENGTH_MM,
    CHARUCO_SQUARES_X,
    CHARUCO_SQUARES_Y,
)
from szalvetatar.models.taxonomy import NapkinShape, SizeCategory


@dataclass(frozen=True)
class CharucoBoardSpec:
    squares_x: int = CHARUCO_SQUARES_X
    squares_y: int = CHARUCO_SQUARES_Y
    square_length_mm: float = CHARUCO_SQUARE_LENGTH_MM
    marker_length_mm: float = CHARUCO_MARKER_LENGTH_MM
    dictionary: str = CHARUCO_DICTIONARY
    legacy_pattern: bool | None = None

    @property
    def grid_width_mm(self) -> float:
        return self.squares_x * self.square_length_mm

    @property
    def grid_height_mm(self) -> float:
        return self.squares_y * self.square_length_mm

    def to_dict(self) -> dict[str, Any]:
        return {
            "squares_x": self.squares_x,
            "squares_y": self.squares_y,
            "square_length_mm": self.square_length_mm,
            "marker_length_mm": self.marker_length_mm,
            "dictionary": self.dictionary,
            "legacy_pattern": self.legacy_pattern,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CharucoBoardSpec:
        return cls(
            squares_x=int(data["squares_x"]),
            squares_y=int(data["squares_y"]),
            square_length_mm=float(data["square_length_mm"]),
            marker_length_mm=float(data["marker_length_mm"]),
            dictionary=str(data["dictionary"]),
            legacy_pattern=data.get("legacy_pattern"),
        )


@dataclass
class CameraIntrinsics:
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    image_size: tuple[int, int]
    reprojection_error: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_matrix": np.asarray(self.camera_matrix, dtype=np.float64).tolist(),
            "dist_coeffs": np.asarray(self.dist_coeffs, dtype=np.float64).tolist(),
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "reprojection_error": float(self.reprojection_error),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CameraIntrinsics:
        return cls(
            camera_matrix=np.asarray(data["camera_matrix"], dtype=np.float64),
            dist_coeffs=np.asarray(data["dist_coeffs"], dtype=np.float64),
            image_size=(int(data["image_size"][0]), int(data["image_size"][1])),
            reprojection_error=float(data["reprojection_error"]),
        )


@dataclass
class SessionCalibration:
    board_spec: CharucoBoardSpec
    image_size: tuple[int, int]
    homography_img_to_mm: np.ndarray
    px_per_mm_approx: float
    detected_markers: int
    detected_corners: int
    reprojection_error_mm: float
    legacy_pattern_used: bool = False
    intrinsics: CameraIntrinsics | None = None
    mat_roi_mm: tuple[float, float, float, float] | None = None
    calibrated_at: float | None = None
    scans_since_calibration: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "board_spec": self.board_spec.to_dict(),
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "homography_img_to_mm": np.asarray(
                self.homography_img_to_mm, dtype=np.float64
            ).tolist(),
            "px_per_mm_approx": float(self.px_per_mm_approx),
            "detected_markers": int(self.detected_markers),
            "detected_corners": int(self.detected_corners),
            "reprojection_error_mm": float(self.reprojection_error_mm),
            "legacy_pattern_used": bool(self.legacy_pattern_used),
            "intrinsics": self.intrinsics.to_dict() if self.intrinsics is not None else None,
            "mat_roi_mm": list(self.mat_roi_mm) if self.mat_roi_mm is not None else None,
            "calibrated_at": float(self.calibrated_at) if self.calibrated_at is not None else None,
            "scans_since_calibration": int(self.scans_since_calibration),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionCalibration:
        raw_roi = data.get("mat_roi_mm")
        mat_roi = (
            (float(raw_roi[0]), float(raw_roi[1]), float(raw_roi[2]), float(raw_roi[3]))
            if raw_roi is not None
            else None
        )
        raw_intrinsics = data.get("intrinsics")
        raw_cal_at = data.get("calibrated_at")
        return cls(
            board_spec=CharucoBoardSpec.from_dict(data["board_spec"]),
            image_size=(int(data["image_size"][0]), int(data["image_size"][1])),
            homography_img_to_mm=np.asarray(data["homography_img_to_mm"], dtype=np.float64),
            px_per_mm_approx=float(data["px_per_mm_approx"]),
            detected_markers=int(data["detected_markers"]),
            detected_corners=int(data["detected_corners"]),
            reprojection_error_mm=float(data["reprojection_error_mm"]),
            legacy_pattern_used=bool(data.get("legacy_pattern_used", False)),
            intrinsics=(
                CameraIntrinsics.from_dict(raw_intrinsics) if raw_intrinsics is not None else None
            ),
            mat_roi_mm=mat_roi,
            calibrated_at=float(raw_cal_at) if raw_cal_at is not None else None,
            scans_since_calibration=int(data.get("scans_since_calibration", 0)),
        )

    def save(self, path: str | Path) -> Path:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return output_path

    @classmethod
    def load(cls, path: str | Path) -> SessionCalibration:
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        cal = cls.from_dict(data)
        if cal.calibrated_at is None:
            cal.calibrated_at = p.stat().st_mtime
        return cal


@dataclass
class NapkinDetection:
    contour_px: np.ndarray
    quad_px: np.ndarray
    quad_mm: np.ndarray
    angle_deg: float
    unfolded_width_mm: float
    unfolded_height_mm: float
    folded_width_mm: float
    folded_height_mm: float
    shape: NapkinShape
    suggested_size_category: SizeCategory
    rectangularity: float
    circularity: float
    solidity: float
    confidence: float
    notes: list[str] = field(default_factory=list)


@dataclass
class ScanResult:
    cropped_image: np.ndarray
    rectified_board: np.ndarray
    mask: np.ndarray
    detection: NapkinDetection
    px_per_mm: float
    origin_x_mm: float
    origin_y_mm: float
