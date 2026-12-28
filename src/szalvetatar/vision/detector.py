from __future__ import annotations

import math

import cv2
import numpy as np

from szalvetatar.config import DEFAULT_FOLD_DIVISOR
from szalvetatar.models.taxonomy import NapkinShape, classify_size_category
from szalvetatar.models.vision import NapkinDetection
from szalvetatar.vision.charuco import VisionError
from szalvetatar.vision.transform import order_quad_points

_MIN_NAPKIN_AREA_MM2 = 1600.0  # 40 x 40 mm


def _build_roi_mask(
    shape_hw: tuple[int, int],
    px_per_mm: float,
    origin_x_mm: float,
    origin_y_mm: float,
    mat_roi_mm: tuple[float, float, float, float] | None,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    h, w = shape_hw
    x_min_mm, y_min_mm, x_max_mm, y_max_mm = (
        mat_roi_mm if mat_roi_mm is not None else (0.0, 0.0, 450.0, 450.0)
    )
    x0 = int(np.clip(round((x_min_mm - origin_x_mm) * px_per_mm), 0, w - 1))
    y0 = int(np.clip(round((y_min_mm - origin_y_mm) * px_per_mm), 0, h - 1))
    x1 = int(np.clip(round((x_max_mm - origin_x_mm) * px_per_mm), 1, w))
    y1 = int(np.clip(round((y_max_mm - origin_y_mm) * px_per_mm), 1, h))
    mask = np.zeros((h, w), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask, (x0, y0, x1, y1)


def _estimate_ring_background(
    lab_img: np.ndarray,
    bounds_px: tuple[int, int, int, int],
    px_per_mm: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Estimate background Lab median, MAD, and upper luminance tail from the ROI perimeter."""
    x0, y0, x1, y1 = bounds_px
    roi_h, roi_w = y1 - y0, x1 - x0
    ring = max(6, int(round(12.0 * px_per_mm)))
    ring = min(ring, max(1, min(roi_h, roi_w) // 6))

    top = lab_img[y0 : y0 + ring, x0:x1].reshape(-1, 3)
    bottom = lab_img[y1 - ring : y1, x0:x1].reshape(-1, 3)
    left = lab_img[y0:y1, x0 : x0 + ring].reshape(-1, 3)
    right = lab_img[y0:y1, x1 - ring : x1].reshape(-1, 3)
    samples = np.concatenate([top, bottom, left, right], axis=0)

    # Filter out zero-padded warp pixels.
    valid = samples[:, 0] > 3.0
    if np.any(valid):
        samples = samples[valid]

    # Exclude only bright outliers (e.g., an edge-touching napkin) while keeping the full
    # background noise distribution intact.
    cutoff = float(np.percentile(samples[:, 0], 85))
    bg_samples = samples[samples[:, 0] <= cutoff]
    if len(bg_samples) < 50:
        bg_samples = samples

    median = np.median(bg_samples, axis=0)
    mad = np.median(np.abs(bg_samples - median), axis=0)
    l_p995 = float(np.percentile(bg_samples[:, 0], 99.5))
    return median.astype(np.float32), mad.astype(np.float32), l_p995


def _normalize_angle_deg(angle_deg: float) -> float:
    """Wrap an angle into (-45, 45] degrees (minimal rotation to align edges)."""
    while angle_deg <= -45.0:
        angle_deg += 90.0
    while angle_deg > 45.0:
        angle_deg -= 90.0
    return angle_deg


def _segment_napkin(
    rectified_bgr: np.ndarray,
    px_per_mm: float,
    origin_x_mm: float,
    origin_y_mm: float,
    mat_roi_mm: tuple[float, float, float, float] | None,
    empty_mat_rectified: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    roi_mask, bounds_px = _build_roi_mask(
        rectified_bgr.shape[:2], px_per_mm, origin_x_mm, origin_y_mm, mat_roi_mm
    )

    k_blur = max(3, int(round(2.1 * px_per_mm)) | 1)
    blurred = cv2.GaussianBlur(rectified_bgr, (k_blur, k_blur), 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB).astype(np.float32)

    bg_median, bg_mad, bg_l_p995 = _estimate_ring_background(lab, bounds_px, px_per_mm)
    d_c = np.hypot(lab[:, :, 1] - bg_median[1], lab[:, :, 2] - bg_median[2])

    mad_c = float(math.hypot(float(bg_mad[1]), float(bg_mad[2])))
    # Adapt threshold above both felt texture noise and mild overhead lamp falloff.
    thresh_l = max(32.0, (bg_l_p995 - float(bg_median[0])) + 14.0, 6.0 * float(bg_mad[0]))
    thresh_c = max(16.0, 5.0 * mad_c)

    if empty_mat_rectified is not None and empty_mat_rectified.shape == rectified_bgr.shape:
        empty_blurred = cv2.GaussianBlur(empty_mat_rectified, (k_blur, k_blur), 0)
        empty_lab = cv2.cvtColor(empty_blurred, cv2.COLOR_BGR2LAB).astype(np.float32)
        empty_bg_median, _empty_bg_mad, _empty_p995 = _estimate_ring_background(
            empty_lab, bounds_px, px_per_mm
        )
        exposure_shift = abs(float(bg_median[0]) - float(empty_bg_median[0]))
        gain = float(bg_median[0]) / max(float(empty_bg_median[0]), 1.0)
        scaled_empty_l = np.clip(empty_lab[:, :, 0] * gain, 0.0, 255.0)
        # Spatial vignette-compensated luminance above the empty mat baseline cancels
        # radial lamp/auto-exposure hotspots on an empty dark mat.
        d_l = np.maximum(0.0, lab[:, :, 0] - np.maximum(scaled_empty_l, float(bg_median[0])))
        diff_l = np.abs(lab[:, :, 0] - scaled_empty_l)
        diff_c = np.hypot(
            lab[:, :, 1] - empty_lab[:, :, 1],
            lab[:, :, 2] - empty_lab[:, :, 2],
        )
        gain_diff = np.hypot(diff_l, diff_c)
        # When camera auto-exposure shifts dramatically between the empty dark mat and a
        # bright napkin frame, non-linear tone curve differences inflate residual luminance
        # error across bare felt; use a stricter threshold in that regime.
        diff_thresh = (
            max(30.0, thresh_l * 1.1) if exposure_shift <= 25.0 else max(60.0, thresh_l * 1.5)
        )
        fg_bool = (d_l > thresh_l) | (d_c > thresh_c) | (gain_diff > diff_thresh)
    else:
        d_l = np.maximum(0.0, lab[:, :, 0] - bg_median[0])
        fg_bool = (d_l > thresh_l) | (d_c > thresh_c)

    mask = (fg_bool & roi_mask).astype(np.uint8) * 255

    k_open = max(3, int(round(2.5 * px_per_mm)) | 1)
    k_close = max(5, int(round(3.0 * px_per_mm)) | 1)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

    # Fill internal holes (e.g., dark printed motifs inside a light napkin).
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    min_area_px = _MIN_NAPKIN_AREA_MM2 * (px_per_mm**2)
    valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area_px]
    if not valid_contours:
        raise VisionError("Nem található szalvéta a képen.")

    largest = max(valid_contours, key=cv2.contourArea)
    cv2.drawContours(filled, [largest], -1, 255, thickness=cv2.FILLED)
    return filled, largest


def detect_napkin_with_mask(
    rectified_bgr: np.ndarray,
    px_per_mm: float,
    origin_x_mm: float,
    origin_y_mm: float,
    mat_roi_mm: tuple[float, float, float, float] | None = None,
    empty_mat_rectified: np.ndarray | None = None,
    fold_divisor: float = DEFAULT_FOLD_DIVISOR,
) -> tuple[NapkinDetection, np.ndarray]:
    """Detect the napkin on a rectified board image, returning detection metadata and mask."""
    if fold_divisor <= 0:
        raise ValueError("A hajtási osztónak pozitívnak kell lennie.")

    mask, contour = _segment_napkin(
        rectified_bgr=rectified_bgr,
        px_per_mm=px_per_mm,
        origin_x_mm=origin_x_mm,
        origin_y_mm=origin_y_mm,
        mat_roi_mm=mat_roi_mm,
        empty_mat_rectified=empty_mat_rectified,
    )

    contour_area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))

    rect = cv2.minAreaRect(contour)
    rect_w, rect_h = rect[1]
    rect_area = max(float(rect_w * rect_h), 1.0)
    rectangularity = float(np.clip(contour_area / rect_area, 0.0, 1.0))
    circularity = float(
        np.clip((4.0 * math.pi * contour_area) / max(perimeter**2, 1.0), 0.0, 1.0)
    )
    solidity = float(np.clip(contour_area / max(hull_area, 1.0), 0.0, 1.0))

    aspect = max(rect_w, rect_h) / max(min(rect_w, rect_h), 1e-6)
    notes: list[str] = []

    if rectangularity >= 0.88 and solidity >= 0.93:
        shape = NapkinShape.RECTANGULAR
    elif circularity >= 0.80 and solidity >= 0.92 and aspect <= 1.18:
        shape = NapkinShape.ROUND
    else:
        shape = NapkinShape.SHAPED
        notes.append("Figurás forma: mátrix kategorizáció nem alkalmazható.")

    quad_px = order_quad_points(cv2.boxPoints(rect))

    # For rectangular napkins, refine with 4-corner polygon approximation if clean.
    if shape == NapkinShape.RECTANGULAR:
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            approx_area = float(cv2.contourArea(approx))
            if abs(approx_area - contour_area) / max(contour_area, 1.0) <= 0.03:
                quad_px = order_quad_points(approx.reshape(4, 2))

    # Compute deskew angle from the top edge (TL -> TR).
    top_edge = quad_px[1] - quad_px[0]
    raw_angle = math.degrees(math.atan2(float(top_edge[1]), float(top_edge[0])))
    angle_deg = _normalize_angle_deg(raw_angle)

    quad_mm = np.empty_like(quad_px, dtype=np.float64)
    quad_mm[:, 0] = origin_x_mm + quad_px[:, 0] / px_per_mm
    quad_mm[:, 1] = origin_y_mm + quad_px[:, 1] / px_per_mm

    w_top = float(np.linalg.norm(quad_mm[1] - quad_mm[0]))
    w_bot = float(np.linalg.norm(quad_mm[2] - quad_mm[3]))
    h_left = float(np.linalg.norm(quad_mm[3] - quad_mm[0]))
    h_right = float(np.linalg.norm(quad_mm[2] - quad_mm[1]))
    unfolded_width_mm = 0.5 * (w_top + w_bot)
    unfolded_height_mm = 0.5 * (h_left + h_right)

    folded_width_mm = unfolded_width_mm / fold_divisor
    folded_height_mm = unfolded_height_mm / fold_divisor

    suggested_size = classify_size_category(folded_width_mm, folded_height_mm, shape)

    if shape == NapkinShape.RECTANGULAR:
        confidence = float(np.clip(0.5 * rectangularity + 0.5 * solidity, 0.0, 1.0))
    elif shape == NapkinShape.ROUND:
        confidence = float(np.clip(0.6 * circularity + 0.4 * solidity, 0.0, 1.0))
    else:
        confidence = float(np.clip(0.7 + 0.3 * (1.0 - min(rectangularity, 1.0)), 0.0, 1.0))

    detection = NapkinDetection(
        contour_px=contour,
        quad_px=quad_px,
        quad_mm=quad_mm,
        angle_deg=angle_deg,
        unfolded_width_mm=unfolded_width_mm,
        unfolded_height_mm=unfolded_height_mm,
        folded_width_mm=folded_width_mm,
        folded_height_mm=folded_height_mm,
        shape=shape,
        suggested_size_category=suggested_size,
        rectangularity=rectangularity,
        circularity=circularity,
        solidity=solidity,
        confidence=confidence,
        notes=notes,
    )
    return detection, mask


def detect_napkin(
    rectified_bgr: np.ndarray,
    px_per_mm: float,
    origin_x_mm: float,
    origin_y_mm: float,
    mat_roi_mm: tuple[float, float, float, float] | None = None,
    empty_mat_rectified: np.ndarray | None = None,
    fold_divisor: float = DEFAULT_FOLD_DIVISOR,
) -> NapkinDetection:
    """Detect the napkin on a rectified board image and return its detection metadata."""
    detection, _mask = detect_napkin_with_mask(
        rectified_bgr=rectified_bgr,
        px_per_mm=px_per_mm,
        origin_x_mm=origin_x_mm,
        origin_y_mm=origin_y_mm,
        mat_roi_mm=mat_roi_mm,
        empty_mat_rectified=empty_mat_rectified,
        fold_divisor=fold_divisor,
    )
    return detection
