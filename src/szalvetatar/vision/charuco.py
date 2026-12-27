from __future__ import annotations

import cv2
import numpy as np

from szalvetatar.models.vision import (
    CameraIntrinsics,
    CharucoBoardSpec,
    SessionCalibration,
)


class VisionError(RuntimeError):
    """Számítógépes látási és kalibrációs hiba."""


def build_charuco_board(
    spec: CharucoBoardSpec,
    legacy_pattern: bool = False,
) -> tuple[cv2.aruco.CharucoBoard, cv2.aruco.CharucoDetector]:
    """Create an OpenCV ChArUco board and detector matching the given specification."""
    if not hasattr(cv2.aruco, spec.dictionary):
        raise VisionError(f"Ismeretlen ArUco szótár: {spec.dictionary}")

    dict_id = getattr(cv2.aruco, spec.dictionary)
    dictionary = cv2.aruco.getPredefinedDictionary(dict_id)
    board = cv2.aruco.CharucoBoard(
        (spec.squares_x, spec.squares_y),
        float(spec.square_length_mm),
        float(spec.marker_length_mm),
        dictionary,
    )
    if hasattr(board, "setLegacyPattern"):
        board.setLegacyPattern(bool(legacy_pattern))

    detector_params = cv2.aruco.DetectorParameters()
    detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    charuco_params = cv2.aruco.CharucoParameters()
    detector = cv2.aruco.CharucoDetector(board, charuco_params, detector_params)
    return board, detector


def detect_charuco(
    image_bgr: np.ndarray,
    spec: CharucoBoardSpec,
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    list[np.ndarray] | None,
    np.ndarray | None,
    cv2.aruco.CharucoBoard,
    bool,
]:
    """Detect ChArUco corners and markers, auto-detecting legacyPattern if unspecified."""
    if image_bgr is None or image_bgr.size == 0:
        raise VisionError("Üres kép érkezett a ChArUco detektáláshoz.")

    gray = (
        cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        if image_bgr.ndim == 3
        else image_bgr
    )

    candidates = (
        [bool(spec.legacy_pattern)] if spec.legacy_pattern is not None else [False, True]
    )

    best_result = None
    best_corner_count = -1
    best_marker_count = -1

    for legacy in candidates:
        board, detector = build_charuco_board(spec, legacy_pattern=legacy)
        charuco_corners, charuco_ids, marker_corners, marker_ids = detector.detectBoard(gray)
        corner_count = 0 if charuco_ids is None else len(charuco_ids)
        marker_count = 0 if marker_ids is None else len(marker_ids)
        if (corner_count, marker_count) > (best_corner_count, best_marker_count):
            best_corner_count = corner_count
            best_marker_count = marker_count
            best_result = (
                charuco_corners,
                charuco_ids,
                marker_corners,
                marker_ids,
                board,
                legacy,
            )

    assert best_result is not None
    return best_result


def _estimate_px_per_mm(
    homography_img_to_mm: np.ndarray,
    spec: CharucoBoardSpec,
) -> float:
    """Estimate image pixels per millimeter around the center of the board."""
    inv_h = np.linalg.inv(homography_img_to_mm)
    cx = spec.grid_width_mm / 2.0
    cy = spec.grid_height_mm / 2.0
    span = min(spec.grid_width_mm, spec.grid_height_mm) * 0.25
    mm_pts = np.array(
        [
            [cx - span / 2.0, cy],
            [cx + span / 2.0, cy],
            [cx, cy - span / 2.0],
            [cx, cy + span / 2.0],
        ],
        dtype=np.float64,
    ).reshape(-1, 1, 2)
    img_pts = cv2.perspectiveTransform(mm_pts, inv_h).reshape(-1, 2)
    px_per_mm_x = float(np.linalg.norm(img_pts[1] - img_pts[0]) / span)
    px_per_mm_y = float(np.linalg.norm(img_pts[3] - img_pts[2]) / span)
    return 0.5 * (px_per_mm_x + px_per_mm_y)


def calibrate_session(
    image_bgr: np.ndarray,
    spec: CharucoBoardSpec | None = None,
    intrinsics: CameraIntrinsics | None = None,
) -> SessionCalibration:
    """Compute image-pixel to board-millimeter homography from a ChArUco board photo."""
    board_spec = spec or CharucoBoardSpec()

    working_image = image_bgr
    if intrinsics is not None:
        h, w = image_bgr.shape[:2]
        k = intrinsics.camera_matrix.copy()
        if (w, h) != intrinsics.image_size:
            sx = w / intrinsics.image_size[0]
            sy = h / intrinsics.image_size[1]
            k[0, :] *= sx
            k[1, :] *= sy
        working_image = cv2.undistort(image_bgr, k, intrinsics.dist_coeffs)

    charuco_corners, charuco_ids, _marker_corners, marker_ids, board, legacy_used = (
        detect_charuco(working_image, board_spec)
    )

    marker_count = 0 if marker_ids is None else int(len(marker_ids))
    corner_count = 0 if charuco_ids is None else int(len(charuco_ids))

    if charuco_corners is None or charuco_ids is None or corner_count < 4:
        raise VisionError(
            "Nem sikerült elegendő ChArUco sarokpontot felismerni "
            f"(talált markerek: {marker_count}, sarkok: {corner_count})."
        )

    all_board_corners = board.getChessboardCorners()
    ids_flat = charuco_ids.reshape(-1)
    img_pts = charuco_corners.reshape(-1, 2).astype(np.float64)
    mm_pts = all_board_corners[ids_flat, :2].astype(np.float64)

    homography, inlier_mask = cv2.findHomography(
        img_pts,
        mm_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=2.0,
    )
    if homography is None:
        raise VisionError("Nem sikerült homográfia mátrixot számítani a ChArUco pontokból.")

    projected = cv2.perspectiveTransform(img_pts.reshape(-1, 1, 2), homography).reshape(-1, 2)
    errors = np.linalg.norm(projected - mm_pts, axis=1)
    if inlier_mask is not None and np.any(inlier_mask):
        inliers = inlier_mask.reshape(-1).astype(bool)
        reproj_error_mm = float(np.mean(errors[inliers]))
    else:
        reproj_error_mm = float(np.mean(errors))

    img_h, img_w = working_image.shape[:2]
    px_per_mm_approx = _estimate_px_per_mm(homography, board_spec)

    return SessionCalibration(
        board_spec=board_spec,
        image_size=(img_w, img_h),
        homography_img_to_mm=homography,
        px_per_mm_approx=px_per_mm_approx,
        detected_markers=marker_count,
        detected_corners=corner_count,
        reprojection_error_mm=reproj_error_mm,
        legacy_pattern_used=legacy_used,
        intrinsics=intrinsics,
    )


def scale_homography_for_resolution(
    calibration: SessionCalibration,
    image_size: tuple[int, int],
) -> np.ndarray:
    """Scale homography_img_to_mm when applying calibration to another image resolution."""
    cal_w, cal_h = calibration.image_size
    new_w, new_h = image_size
    if (cal_w, cal_h) == (new_w, new_h):
        return calibration.homography_img_to_mm.copy()

    scale_new_to_cal = np.array(
        [
            [cal_w / float(new_w), 0.0, 0.0],
            [0.0, cal_h / float(new_h), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return calibration.homography_img_to_mm @ scale_new_to_cal


def calibrate_camera_intrinsics(
    images_bgr: list[np.ndarray],
    spec: CharucoBoardSpec | None = None,
) -> CameraIntrinsics:
    """Estimate camera intrinsics and distortion coefficients from multiple ChArUco views."""
    if len(images_bgr) < 3:
        raise VisionError("A kamerakalibrációhoz legalább 3 különböző ChArUco kép szükséges.")

    board_spec = spec or CharucoBoardSpec()
    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    image_size: tuple[int, int] | None = None

    for img in images_bgr:
        h, w = img.shape[:2]
        if image_size is None:
            image_size = (w, h)
        elif image_size != (w, h):
            raise VisionError(
                f"Eltérő képméretek a kalibrációs képek között: {image_size} != {(w, h)}"
            )

        charuco_corners, charuco_ids, _m_corners, _m_ids, board, _legacy = detect_charuco(
            img, board_spec
        )
        if charuco_corners is None or charuco_ids is None or len(charuco_ids) < 6:
            continue

        all_corners = board.getChessboardCorners()
        ids_flat = charuco_ids.reshape(-1)
        object_points.append(all_corners[ids_flat].astype(np.float32))
        image_points.append(charuco_corners.reshape(-1, 2).astype(np.float32))

    if len(object_points) < 3 or image_size is None:
        raise VisionError(
            "Nem sikerült legalább 3 használható nézetet kinyerni a ChArUco képekből."
        )

    reproj_error, camera_matrix, dist_coeffs, _rvecs, _tvecs = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None,
    )
    return CameraIntrinsics(
        camera_matrix=np.asarray(camera_matrix, dtype=np.float64),
        dist_coeffs=np.asarray(dist_coeffs, dtype=np.float64),
        image_size=image_size,
        reprojection_error=float(reproj_error),
    )
