from __future__ import annotations

from dataclasses import dataclass, replace
import math
import threading
import time

import numpy as np

from szalvetatar.config import (
    BOARD_MARGIN_MM,
    DEFAULT_FOLD_DIVISOR,
    LIVE_DETECT_PX_PER_MM,
    LIVE_EMA_ALPHA,
    LIVE_STABILITY_MM,
)
from szalvetatar.models.taxonomy import classify_size_category
from szalvetatar.models.vision import SessionCalibration
from szalvetatar.vision.charuco import VisionError
from szalvetatar.vision.detector import _normalize_angle_deg, detect_napkin_with_mask
from szalvetatar.vision.transform import expand_quad, order_quad_points, rectify_board


@dataclass(frozen=True)
class LiveCropSnapshot:
    """Thread-safe snapshot of the smoothed live-crop napkin detection state."""

    detected: bool = False
    stable: bool = False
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
    updated_at: float = 0.0


def _align_quad_cyclic(
    reference_mm: np.ndarray,
    candidate_mm: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Choose the cyclic vertex shift minimizing mean distance to reference_mm."""
    best_quad = candidate_mm
    best_mean = float("inf")
    best_max = float("inf")
    for shift in range(4):
        rolled = np.roll(candidate_mm, shift, axis=0)
        dists = np.linalg.norm(rolled - reference_mm, axis=1)
        mean_dist = float(np.mean(dists))
        if mean_dist < best_mean:
            best_mean = mean_dist
            best_max = float(np.max(dists))
            best_quad = rolled
    return best_quad, best_max


def _stabilize_top_left_order(
    quad_mm: np.ndarray,
    hysteresis_mm: float = 15.0,
) -> np.ndarray:
    """Keep corner 0 as top-left without 45-degree diamond index jitter."""
    sums = quad_mm[:, 0] + quad_mm[:, 1]
    best_idx = int(np.argmin(sums))
    if best_idx != 0 and float(sums[0] - sums[best_idx]) > hysteresis_mm:
        return np.roll(quad_mm, -best_idx, axis=0)
    return quad_mm


def _quad_mm_to_norm(
    quad_mm: np.ndarray,
    calibration: SessionCalibration,
    padding_mm: float,
) -> list[list[float]]:
    x0_mm, y0_mm, x1_mm, y1_mm = (
        calibration.mat_roi_mm
        if calibration.mat_roi_mm is not None
        else (
            -15.0,
            -15.0,
            calibration.board_spec.grid_width_mm + 15.0,
            calibration.board_spec.grid_height_mm + 15.0,
        )
    )
    roi_w = max(x1_mm - x0_mm, 1.0)
    roi_h = max(y1_mm - y0_mm, 1.0)
    expanded = expand_quad(quad_mm.astype(np.float32), max(0.0, float(padding_mm)))
    out: list[list[float]] = []
    for pt in expanded:
        u = float(np.clip((float(pt[0]) - x0_mm) / roi_w, 0.0, 1.0))
        v = float(np.clip((float(pt[1]) - y0_mm) / roi_h, 0.0, 1.0))
        out.append([round(u, 6), round(v, 6)])
    return out


class LiveCropTracker:
    """Stateful EMA corner smoother and stability detector for low-res preview frames."""

    def __init__(
        self,
        ema_alpha: float = LIVE_EMA_ALPHA,
        stability_mm: float = LIVE_STABILITY_MM,
        jump_reset_mm: float = 45.0,
        max_miss_frames: int = 3,
        padding_mm: float = 2.0,
    ) -> None:
        self.ema_alpha = float(np.clip(ema_alpha, 0.05, 1.0))
        self.stability_mm = max(0.2, float(stability_mm))
        self.jump_reset_mm = max(5.0, float(jump_reset_mm))
        self.max_miss_frames = max(1, int(max_miss_frames))
        self.padding_mm = max(0.0, float(padding_mm))

        self._lock = threading.Lock()
        self._ema_quad_mm: np.ndarray | None = None
        self._prev_raw_mm: np.ndarray | None = None
        self._ema_motion_mm: float = 10.0
        self._hit_streak: int = 0
        self._miss_streak: int = 0
        self._processed_frames: int = 0
        self._snapshot: LiveCropSnapshot = LiveCropSnapshot()

    @property
    def snapshot(self) -> LiveCropSnapshot:
        with self._lock:
            return self._snapshot

    @property
    def processed_frames(self) -> int:
        with self._lock:
            return self._processed_frames

    def reset(self) -> None:
        with self._lock:
            self._ema_quad_mm = None
            self._prev_raw_mm = None
            self._ema_motion_mm = 10.0
            self._hit_streak = 0
            self._miss_streak = 0
            self._processed_frames = 0
            self._snapshot = LiveCropSnapshot()

    def update_from_frame(
        self,
        frame_bgr: np.ndarray,
        calibration: SessionCalibration,
        empty_mat_small: np.ndarray | None = None,
        px_per_mm: float = LIVE_DETECT_PX_PER_MM,
        margin_mm: float = BOARD_MARGIN_MM,
        fold_divisor: float = DEFAULT_FOLD_DIVISOR,
    ) -> LiveCropSnapshot:
        t0 = time.perf_counter()
        try:
            rectified, ox, oy = rectify_board(
                frame_bgr,
                calibration,
                px_per_mm=px_per_mm,
                margin_mm=margin_mm,
            )
            detection, _mask = detect_napkin_with_mask(
                rectified_bgr=rectified,
                px_per_mm=px_per_mm,
                origin_x_mm=ox,
                origin_y_mm=oy,
                mat_roi_mm=calibration.mat_roi_mm,
                empty_mat_rectified=empty_mat_small,
                fold_divisor=fold_divisor,
            )
        except VisionError:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            now = time.monotonic()
            with self._lock:
                self._processed_frames += 1
                self._miss_streak += 1
                self._hit_streak = 0
                if self._miss_streak < self.max_miss_frames and self._ema_quad_mm is not None:
                    self._snapshot = replace(
                        self._snapshot,
                        stable=False,
                        latency_ms=latency_ms,
                        updated_at=now,
                    )
                else:
                    self._ema_quad_mm = None
                    self._prev_raw_mm = None
                    self._ema_motion_mm = 10.0
                    self._snapshot = LiveCropSnapshot(
                        detected=False,
                        latency_ms=latency_ms,
                        updated_at=now,
                    )
                return self._snapshot

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        now = time.monotonic()
        raw_mm = order_quad_points(detection.quad_mm.astype(np.float32)).astype(np.float64)

        with self._lock:
            self._processed_frames += 1
            self._miss_streak = 0
            self._hit_streak += 1

            if self._ema_quad_mm is None:
                self._ema_quad_mm = raw_mm.copy()
                self._prev_raw_mm = raw_mm.copy()
                self._ema_motion_mm = 10.0
            else:
                aligned_raw, jump_from_ema = _align_quad_cyclic(self._ema_quad_mm, raw_mm)
                if jump_from_ema >= self.jump_reset_mm:
                    self._ema_quad_mm = raw_mm.copy()
                    self._prev_raw_mm = raw_mm.copy()
                    self._ema_motion_mm = jump_from_ema
                    self._hit_streak = 1
                else:
                    if self._prev_raw_mm is not None:
                        aligned_for_step, step_mm = _align_quad_cyclic(
                            self._prev_raw_mm, aligned_raw
                        )
                        self._prev_raw_mm = aligned_for_step.copy()
                    else:
                        step_mm = jump_from_ema
                        self._prev_raw_mm = aligned_raw.copy()

                    self._ema_motion_mm = 0.45 * step_mm + 0.55 * self._ema_motion_mm
                    blended = (
                        self.ema_alpha * aligned_raw
                        + (1.0 - self.ema_alpha) * self._ema_quad_mm
                    )
                    self._ema_quad_mm = _stabilize_top_left_order(blended)

            quad_mm = self._ema_quad_mm
            w_top = float(np.linalg.norm(quad_mm[1] - quad_mm[0]))
            w_bot = float(np.linalg.norm(quad_mm[2] - quad_mm[3]))
            h_left = float(np.linalg.norm(quad_mm[3] - quad_mm[0]))
            h_right = float(np.linalg.norm(quad_mm[2] - quad_mm[1]))
            unfolded_w_mm = 0.5 * (w_top + w_bot)
            unfolded_h_mm = 0.5 * (h_left + h_right)
            folded_w_mm = unfolded_w_mm / fold_divisor
            folded_h_mm = unfolded_h_mm / fold_divisor

            top_edge = quad_mm[1] - quad_mm[0]
            angle_deg = _normalize_angle_deg(
                math.degrees(math.atan2(float(top_edge[1]), float(top_edge[0])))
            )
            suggested = classify_size_category(folded_w_mm, folded_h_mm, detection.shape)
            quad_norm = _quad_mm_to_norm(quad_mm, calibration, self.padding_mm)

            stable = bool(self._hit_streak >= 3 and self._ema_motion_mm <= self.stability_mm)
            score = float(np.clip(1.0 - self._ema_motion_mm / 12.0, 0.0, 1.0)) * min(
                1.0, self._hit_streak / 3.0
            )

            self._snapshot = LiveCropSnapshot(
                detected=True,
                stable=stable,
                stability_score=round(score, 3),
                shape=detection.shape.value,
                suggested_size_category=suggested.value,
                unfolded_width_mm=round(unfolded_w_mm, 1),
                unfolded_height_mm=round(unfolded_h_mm, 1),
                folded_width_cm=round(folded_w_mm / 10.0, 1),
                folded_height_cm=round(folded_h_mm / 10.0, 1),
                angle_deg=round(angle_deg, 1),
                confidence=round(detection.confidence, 3),
                quad_norm=quad_norm,
                latency_ms=latency_ms,
                updated_at=now,
            )
            return self._snapshot
