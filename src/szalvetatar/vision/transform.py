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
    min_grid_width_mm: float | None = 450.0,
    min_grid_height_mm: float | None = 450.0,
) -> tuple[float, float, float, float]:
    """Detect the dark low-saturation felt scanning mat inside a rectified board canvas."""
    canvas_h, canvas_w = rectified_empty_mat_bgr.shape[:2]
    # Exclude exact black perspective-warp padding borders.
    non_border = np.max(rectified_empty_mat_bgr, axis=2) > 4
    lab = cv2.cvtColor(rectified_empty_mat_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_ch = lab[:, :, 0]
    a_ch = lab[:, :, 1]
    b_ch = lab[:, :, 2]

    # Sample the broad guaranteed-mat interior [75..375] mm (falling back to central 50%).
    sx0 = int(round((75.0 - origin_x_mm) * px_per_mm))
    sx1 = int(round((375.0 - origin_x_mm) * px_per_mm))
    sy0 = int(round((75.0 - origin_y_mm) * px_per_mm))
    sy1 = int(round((375.0 - origin_y_mm) * px_per_mm))
    if sx0 < 0 or sy0 < 0 or sx1 > canvas_w or sy1 > canvas_h or (sx1 - sx0) < 20 or (sy1 - sy0) < 20:
        sx0, sx1 = canvas_w // 4, (3 * canvas_w) // 4
        sy0, sy1 = canvas_h // 4, (3 * canvas_h) // 4

    patch_l = l_ch[sy0:sy1, sx0:sx1]
    patch_a = a_ch[sy0:sy1, sx0:sx1]
    patch_b = b_ch[sy0:sy1, sx0:sx1]

    l_med = float(np.median(patch_l))
    l_p5 = float(np.percentile(patch_l, 5))
    l_p95 = float(np.percentile(patch_l, 95))
    a_med = float(np.median(patch_a))
    b_med = float(np.median(patch_b))

    # CIE Lab chroma distance does not explode on dark felt under lens vignette color casts
    # the way HSV saturation (max - min) / max does.
    l_upper = min(205.0, max(l_p95 + 30.0, l_med + 35.0))
    l_lower = max(4.0, min(l_p5 - 28.0, l_med * 0.35))
    d_ab = np.hypot(a_ch - a_med, b_ch - b_med)

    mat_mask = (
        non_border
        & (l_ch >= l_lower)
        & (l_ch <= l_upper)
        & (d_ab <= 26.0)
    ).astype(np.uint8) * 255

    ksize = max(3, int(round(3.0 * px_per_mm)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    mat_mask = cv2.morphologyEx(mat_mask, cv2.MORPH_OPEN, kernel)
    mat_mask = cv2.morphologyEx(mat_mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(mat_mask)
    if num_labels <= 1:
        raise VisionError("Nem sikerült felismerni a fekete filc hátteret a képen.")

    cy, cx = canvas_h // 2, canvas_w // 2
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

    x0_mm = float(origin_x_mm + min_x_px / px_per_mm + inset_mm)
    y0_mm = float(origin_y_mm + min_y_px / px_per_mm + inset_mm)
    x1_mm = float(origin_x_mm + max_x_px / px_per_mm - inset_mm)
    y1_mm = float(origin_y_mm + max_y_px / px_per_mm - inset_mm)

    # Guarantee coverage of the known ChArUco board span so lighting hotspots never shrink ROI.
    canvas_max_x_mm = float(origin_x_mm + (canvas_w - 1.0) / px_per_mm)
    canvas_max_y_mm = float(origin_y_mm + (canvas_h - 1.0) / px_per_mm)
    if min_grid_width_mm is not None and min_grid_width_mm > 20.0:
        if origin_x_mm <= 10.0 and canvas_max_x_mm >= (float(min_grid_width_mm) - 10.0):
            x0_mm = min(x0_mm, 10.0)
            x1_mm = max(x1_mm, float(min_grid_width_mm) - 10.0)
    if min_grid_height_mm is not None and min_grid_height_mm > 20.0:
        if origin_y_mm <= 10.0 and canvas_max_y_mm >= (float(min_grid_height_mm) - 10.0):
            y0_mm = min(y0_mm, 10.0)
            y1_mm = max(y1_mm, float(min_grid_height_mm) - 10.0)

    x0_mm = float(np.clip(x0_mm, origin_x_mm, canvas_max_x_mm))
    x1_mm = float(np.clip(x1_mm, origin_x_mm, canvas_max_x_mm))
    y0_mm = float(np.clip(y0_mm, origin_y_mm, canvas_max_y_mm))
    y1_mm = float(np.clip(y1_mm, origin_y_mm, canvas_max_y_mm))

    if x1_mm <= x0_mm or y1_mm <= y0_mm:
        raise VisionError("A felismert filc terület túl kicsi.")

    return (x0_mm, y0_mm, x1_mm, y1_mm)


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


def expand_quad(quad_px: np.ndarray, padding_px: float) -> np.ndarray:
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
    src = expand_quad(detection.quad_px, padding_px)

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
