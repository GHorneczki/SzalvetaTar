from __future__ import annotations

import cv2
import numpy as np

from szalvetatar.config import (
    BOARD_MARGIN_MM,
    DEFAULT_FOLD_DIVISOR,
    RECTIFIED_PX_PER_MM,
)
from szalvetatar.models.vision import (
    CameraIntrinsics,
    CharucoBoardSpec,
    ScanResult,
    SessionCalibration,
)
from szalvetatar.vision.charuco import VisionError, calibrate_session
from szalvetatar.vision.detector import detect_napkin_with_mask
from szalvetatar.vision.transform import (
    crop_and_deskew_napkin,
    detect_black_mat_roi,
    rectify_board,
)


class VisionPipeline:
    """Stateful session orchestrator: ChArUco calibration -> empty mat -> napkin scan."""

    def __init__(
        self,
        board_spec: CharucoBoardSpec | None = None,
        px_per_mm: float = RECTIFIED_PX_PER_MM,
        margin_mm: float = BOARD_MARGIN_MM,
    ) -> None:
        self.board_spec = board_spec or CharucoBoardSpec()
        self.px_per_mm = float(px_per_mm)
        self.margin_mm = float(margin_mm)
        self.calibration: SessionCalibration | None = None
        self.empty_mat_rectified: np.ndarray | None = None
        self.origin_x_mm: float = -self.margin_mm
        self.origin_y_mm: float = -self.margin_mm

    def calibrate_from_charuco(
        self,
        image_bgr: np.ndarray,
        intrinsics: CameraIntrinsics | None = None,
    ) -> SessionCalibration:
        self.calibration = calibrate_session(
            image_bgr,
            spec=self.board_spec,
            intrinsics=intrinsics,
        )
        self.empty_mat_rectified = None
        return self.calibration

    def set_empty_mat_reference(
        self,
        image_bgr: np.ndarray,
        inset_mm: float = 8.0,
    ) -> tuple[float, float, float, float]:
        if self.calibration is None:
            raise VisionError(
                "Előbb ChArUco kalibráció szükséges az üres filc referencia rögzítése előtt."
            )

        rectified, origin_x_mm, origin_y_mm = rectify_board(
            image_bgr,
            self.calibration,
            px_per_mm=self.px_per_mm,
            margin_mm=self.margin_mm,
        )
        mat_roi_mm = detect_black_mat_roi(
            rectified,
            px_per_mm=self.px_per_mm,
            origin_x_mm=origin_x_mm,
            origin_y_mm=origin_y_mm,
            inset_mm=inset_mm,
            min_grid_width_mm=self.calibration.board_spec.grid_width_mm,
            min_grid_height_mm=self.calibration.board_spec.grid_height_mm,
        )
        self.empty_mat_rectified = rectified
        self.origin_x_mm = origin_x_mm
        self.origin_y_mm = origin_y_mm
        self.calibration.mat_roi_mm = mat_roi_mm
        return mat_roi_mm

    def scan_napkin(
        self,
        image_bgr: np.ndarray,
        padding_mm: float = 2.0,
        fold_divisor: float = DEFAULT_FOLD_DIVISOR,
    ) -> ScanResult:
        if self.calibration is None:
            raise VisionError("A szkenneléshez előbb ChArUco kalibráció szükséges.")

        rectified, origin_x_mm, origin_y_mm = rectify_board(
            image_bgr,
            self.calibration,
            px_per_mm=self.px_per_mm,
            margin_mm=self.margin_mm,
        )
        detection, mask = detect_napkin_with_mask(
            rectified_bgr=rectified,
            px_per_mm=self.px_per_mm,
            origin_x_mm=origin_x_mm,
            origin_y_mm=origin_y_mm,
            mat_roi_mm=self.calibration.mat_roi_mm,
            empty_mat_rectified=self.empty_mat_rectified,
            fold_divisor=fold_divisor,
        )
        cropped = crop_and_deskew_napkin(
            rectified_bgr=rectified,
            detection=detection,
            px_per_mm=self.px_per_mm,
            padding_mm=padding_mm,
        )
        return ScanResult(
            cropped_image=cropped,
            rectified_board=rectified,
            mask=mask,
            detection=detection,
            px_per_mm=self.px_per_mm,
            origin_x_mm=origin_x_mm,
            origin_y_mm=origin_y_mm,
        )

    def render_debug_overlay(self, scan_result: ScanResult) -> np.ndarray:
        """Render mat ROI (cyan), raw contour (yellow), fitted quad (green), and size label."""
        overlay = scan_result.rectified_board.copy()
        px_per_mm = scan_result.px_per_mm
        ox = scan_result.origin_x_mm
        oy = scan_result.origin_y_mm

        if self.calibration is not None and self.calibration.mat_roi_mm is not None:
            x0_mm, y0_mm, x1_mm, y1_mm = self.calibration.mat_roi_mm
            pt1 = (int(round((x0_mm - ox) * px_per_mm)), int(round((y0_mm - oy) * px_per_mm)))
            pt2 = (int(round((x1_mm - ox) * px_per_mm)), int(round((y1_mm - oy) * px_per_mm)))
            cv2.rectangle(overlay, pt1, pt2, (255, 255, 0), 3)

        det = scan_result.detection
        cv2.drawContours(overlay, [det.contour_px], -1, (0, 255, 255), 3)
        quad_int = np.round(det.quad_px).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(overlay, [quad_int], True, (0, 255, 0), 4)

        for idx, pt in enumerate(det.quad_px):
            cv2.circle(overlay, (int(round(pt[0])), int(round(pt[1]))), 10, (0, 0, 255), -1)
            cv2.putText(
                overlay,
                str(idx),
                (int(round(pt[0])) + 12, int(round(pt[1])) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        folded_w_cm = det.folded_width_mm / 10.0
        folded_h_cm = det.folded_height_mm / 10.0
        # OpenCV Hershey fonts are ASCII-only, so keep overlay label readable without mojibake.
        shape_ascii = (
            det.shape.value.replace("ö", "o").replace("á", "a").replace("é", "e")
        )
        cat_ascii = (
            det.suggested_size_category.value.replace("á", "a")
            .replace("ú", "u")
            .replace("é", "e")
            .replace("ö", "o")
        )
        label = (
            f"Osszehajtva: {folded_w_cm:.1f} x {folded_h_cm:.1f} cm | "
            f"{shape_ascii} -> doboz: {cat_ascii} | szog: {det.angle_deg:.1f} deg"
        )
        cv2.rectangle(overlay, (20, 20), (min(overlay.shape[1] - 20, 1450), 95), (0, 0, 0), -1)
        cv2.putText(
            overlay,
            label,
            (35, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (0, 255, 0),
            3,
            cv2.LINE_AA,
        )
        return overlay
