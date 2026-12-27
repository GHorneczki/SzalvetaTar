from __future__ import annotations

import cv2
import numpy as np

from szalvetatar.config import BOARD_MARGIN_MM, RECTIFIED_PX_PER_MM
from szalvetatar.models.vision import CameraIntrinsics, NapkinDetection, SessionCalibration
from szalvetatar.vision.charuco import VisionError, scale_homography_for_resolution


def undistort_image(
    image_bgr: np.ndarray,
    intrinsics: CameraIntrinsics | None,
) -> np.ndarray:
    """Apply lens undistortion if camera intrinsics are available."""
    if intrinsics is None:
        return image_bgr

    h, w = image_bgr.shape[:2]
    camera_matrix = intrinsics.camera_matrix.copy()
    if (w, h) != intrinsics.image_size:
        sx = w / float(intrinsics.image_size[0])
        sy = h / float(intrinsics.image_size[1])
        camera_matrix[0, :] *= sx
        camera_matrix[1, :] *= sy

    return cv2.undistort(image_bgr, camera_matrix, intrinsics.dist_coeffs)


def rectify_board(
    image_bgr: np.ndarray,
    calibration: SessionCalibration,
    px_per_mm: float = RECTIFIED_PX_PER_MM,
    margin_mm: float = BOARD_MARGIN_MM,
) -> tuple[np.ndarray, float, float]:
    """Warp a camera image into a canonical top-down millimeter canvas."""
    working_image = undistort_image(image_bgr, calibration.intrinsics)
    img_h, img_w = working_image.shape[:2]

    h_img_to_mm = scale_homography_for_resolution(calibration, (img_w, img_h))

    origin_x_mm = -float(margin_mm)
    origin_y_mm = -float(margin_mm)

    canvas_w = int(round((calibration.board_spec.grid_width_mm + 2.0 * margin_mm) * px_per_mm))
    canvas_h = int(round((calibration.board_spec.grid_height_mm + 2.0 * margin_mm) * px_per_mm))

    mm_to_canvas = np.array(
        [
            [px_per_mm, 0.0, -origin_x_mm * px_per_mm],
            [0.0, px_per_mm, -origin_y_mm * px_per_mm],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    h_img_to_canvas = mm_to_canvas @ h_img_to_mm

    rectified = cv2.warpPerspective(
        working_image,
        h_img_to_canvas,
        (canvas_w, canvas_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    return rectified, origin_x_mm, origin_y_mm


def detect_black_mat_roi(
    rectified_empty_mat_bgr: np.ndarray,
    px_per_mm: float,
    origin_x_mm: float,
    origin_y_mm: float,
    inset_mm: float = 8.0,
) -> tuple[float, float, float, float]:
    """Detect the dark low-saturation felt scanning mat inside a rectified board canvas."""
    canvas_h, canvas_w = rectified_empty_mat_bgr.shape[:2]
    gray = cv2.cvtColor(rectified_empty_mat_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(rectified_empty_mat_bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Sample the guaranteed-mat central patch to stay resilient to auto-exposure.
    cy, cx = canvas_h // 2, canvas_w // 2
    half_patch = max(10, int(round(50.0 * px_per_mm)))
    y0, y1 = max(0, cy - half_patch), min(canvas_h, cy + half_patch)
    x0, x1 = max(0, cx - half_patch), min(canvas_w, cx + half_patch)
    val_center = float(np.median(val[y0:y1, x0:x1]))
    sat_center = float(np.median(sat[y0:y1, x0:x1]))

    val_upper = min(195.0, val_center + max(35.0, 0.45 * val_center))
    val_lower = max(6.0, val_center - max(40.0, 0.65 * val_center))
    sat_upper = min(90.0, max(50.0, sat_center + 35.0))

    mat_mask = (
        (gray > 5)
        & (val >= val_lower)
        & (val <= val_upper)
        & (sat <= sat_upper)
    ).astype(np.uint8) * 255

    ksize = max(3, int(round(3.0 * px_per_mm)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    mat_mask = cv2.morphologyEx(mat_mask, cv2.MORPH_OPEN, kernel)
    mat_mask = cv2.morphologyEx(mat_mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(mat_mask)
    if num_labels <= 1:
        raise VisionError("Nem sikerült felismerni a fekete filc hátteret a képen.")

    center_label = int(labels[cy, cx])
    if center_label == 0:
        # Fallback: pick largest non-background component.
        center_label = int(1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))

    comp_mask = (labels == center_label).astype(np.uint8)

    # Use robust row/column coverage so small edge notches don't shrink the ROI.
    row_cov = np.mean(comp_mask, axis=1)
    col_cov = np.mean(comp_mask, axis=0)
    valid_rows = np.where(row_cov >= 0.70)[0]
    valid_cols = np.where(col_cov >= 0.70)[0]

    if len(valid_rows) < 20 or len(valid_cols) < 20:
        bx, by, bw, bh = cv2.boundingRect(comp_mask)
        min_x_px, max_x_px = bx, bx + bw
        min_y_px, max_y_px = by, by + bh
    else:
        min_y_px, max_y_px = int(valid_rows[0]), int(valid_rows[-1])
        min_x_px, max_x_px = int(valid_cols[0]), int(valid_cols[-1])

    inset_px = inset_mm * px_per_mm
    x_min_px = np.clip(min_x_px + inset_px, 0.0, canvas_w - 1.0)
    x_max_px = np.clip(max_x_px - inset_px, 0.0, canvas_w - 1.0)
    y_min_px = np.clip(min_y_px + inset_px, 0.0, canvas_h - 1.0)
    y_max_px = np.clip(max_y_px - inset_px, 0.0, canvas_h - 1.0)

    if x_max_px <= x_min_px or y_max_px <= y_min_px:
        raise VisionError("A felismert filc terület túl kicsi.")

    return (
        float(origin_x_mm + x_min_px / px_per_mm),
        float(origin_y_mm + y_min_px / px_per_mm),
        float(origin_x_mm + x_max_px / px_per_mm),
        float(origin_y_mm + y_max_px / px_per_mm),
    )


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points consistently as [top-left, top-right, bottom-right, bottom-left]."""
    points = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    centroid = np.mean(points, axis=0)
    angles = np.arctan2(points[:, 1] - centroid[1], points[:, 0] - centroid[0])
    ccw = points[np.argsort(angles)]  # In image coords (y-down), increasing angle is clockwise.

    # Pick the corner with the smallest (x + y) as top-left, then keep clockwise order.
    tl_idx = int(np.argmin(ccw[:, 0] + ccw[:, 1]))
    ordered = np.roll(ccw, -tl_idx, axis=0)
    return ordered.astype(np.float32)


def _expand_quad(quad_px: np.ndarray, padding_px: float) -> np.ndarray:
    """Expand a 4-point quad outward from its center by padding_px along edge normals."""
    if padding_px <= 0:
        return quad_px.astype(np.float32)

    pts = quad_px.astype(np.float64)
    center = np.mean(pts, axis=0)
    expanded = np.empty_like(pts)
    for i in range(4):
        v = pts[i] - center
        dist = float(np.linalg.norm(v))
        if dist < 1e-6:
            expanded[i] = pts[i]
        else:
            # Corner radial expansion ~= padding * sqrt(2) for an axis-aligned rectangle.
            expanded[i] = pts[i] + (v / dist) * (padding_px * np.sqrt(2.0))
    return expanded.astype(np.float32)


def crop_and_deskew_napkin(
    rectified_bgr: np.ndarray,
    detection: NapkinDetection,
    px_per_mm: float,
    padding_mm: float = 2.0,
) -> np.ndarray:
    """Perspective-warp and crop the detected napkin into an upright rectangle."""
    padding_px = max(0.0, float(padding_mm) * px_per_mm)
    src = _expand_quad(detection.quad_px, padding_px)

    out_w = max(1, int(round((detection.unfolded_width_mm + 2.0 * padding_mm) * px_per_mm)))
    out_h = max(1, int(round((detection.unfolded_height_mm + 2.0 * padding_mm) * px_per_mm)))

    dst = np.array(
        [
            [0.0, 0.0],
            [out_w - 1.0, 0.0],
            [out_w - 1.0, out_h - 1.0],
            [0.0, out_h - 1.0],
        ],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(
        rectified_bgr,
        transform,
        (out_w, out_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def rotate_90(image_bgr: np.ndarray, clockwise: bool = True) -> np.ndarray:
    """Rotate an image by 90 degrees clockwise or counter-clockwise."""
    code = cv2.ROTATE_90_CLOCKWISE if clockwise else cv2.ROTATE_90_COUNTERCLOCKWISE
    return cv2.rotate(image_bgr, code)
