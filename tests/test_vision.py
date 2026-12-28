from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cv2
import numpy as np

from szalvetatar.models.taxonomy import NapkinShape, SizeCategory
from szalvetatar.models.vision import CharucoBoardSpec, SessionCalibration
from szalvetatar.vision import (
    LiveCropTracker,
    VisionPipeline,
    build_charuco_board,
    calibrate_session,
    detect_black_mat_roi,
    detect_napkin,
    rotate_90,
)


def _make_synthetic_charuco(
    spec: CharucoBoardSpec,
    legacy_pattern: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic ChArUco board photo with a mild perspective tilt."""
    board, _ = build_charuco_board(spec, legacy_pattern=legacy_pattern)
    px_per_mm = 3
    board_w = int(spec.grid_width_mm * px_per_mm)
    board_h = int(spec.grid_height_mm * px_per_mm)
    board_gray = board.generateImage((board_w, board_h), marginSize=0, borderBits=1)
    board_bgr = cv2.cvtColor(board_gray, cv2.COLOR_GRAY2BGR)

    margin = 160
    canvas = np.full((board_h + 2 * margin, board_w + 2 * margin, 3), (180, 180, 180), np.uint8)
    src = np.array(
        [[0, 0], [board_w - 1, 0], [board_w - 1, board_h - 1], [0, board_h - 1]],
        dtype=np.float32,
    )
    dst = np.array(
        [
            [margin + 18, margin + 10],
            [margin + board_w - 15, margin + 22],
            [margin + board_w - 8, margin + board_h - 12],
            [margin + 25, margin + board_h - 24],
        ],
        dtype=np.float32,
    )
    h_mat = cv2.getPerspectiveTransform(src, dst)
    warped_board = cv2.warpPerspective(
        board_bgr, h_mat, (canvas.shape[1], canvas.shape[0]), borderValue=(180, 180, 180)
    )
    return warped_board, h_mat


def _make_rectified_mat(
    px_per_mm: float = 2.0,
    size_mm: float = 520.0,
    bg_bgr: tuple[int, int, int] = (35, 35, 35),
) -> np.ndarray:
    px = int(round(size_mm * px_per_mm))
    img = np.full((px, px, 3), bg_bgr, dtype=np.uint8)
    rng = np.random.default_rng(42)
    noise = rng.integers(-4, 5, size=img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


class VisionTests(unittest.TestCase):
    def test_charuco_calibration_and_serialization(self) -> None:
        spec = CharucoBoardSpec()
        img, _ = _make_synthetic_charuco(spec, legacy_pattern=False)
        cal = calibrate_session(img, spec=spec)

        self.assertGreaterEqual(cal.detected_corners, 50)
        self.assertLess(cal.reprojection_error_mm, 0.5)
        self.assertFalse(cal.legacy_pattern_used)
        self.assertGreater(cal.px_per_mm_approx, 2.5)
        self.assertLess(cal.px_per_mm_approx, 3.5)

        with tempfile.TemporaryDirectory() as tmpdir:
            cal_path = cal.save(Path(tmpdir) / "cal.json")
            loaded = SessionCalibration.load(cal_path)
            self.assertEqual(loaded.image_size, cal.image_size)
            self.assertEqual(loaded.detected_corners, cal.detected_corners)
            self.assertAlmostEqual(
                loaded.reprojection_error_mm, cal.reprojection_error_mm, places=6
            )
            np.testing.assert_allclose(
                loaded.homography_img_to_mm, cal.homography_img_to_mm, atol=1e-9
            )

    def test_charuco_auto_detects_legacy_pattern(self) -> None:
        spec = CharucoBoardSpec(legacy_pattern=None)
        img, _ = _make_synthetic_charuco(spec, legacy_pattern=True)
        cal = calibrate_session(img, spec=spec)

        self.assertTrue(cal.legacy_pattern_used)
        self.assertGreaterEqual(cal.detected_corners, 50)
        self.assertLess(cal.reprojection_error_mm, 0.5)

    def test_detect_rotated_square_napkin_with_exposure_shift(self) -> None:
        px_per_mm = 2.0
        origin_mm = -35.0
        empty_mat = _make_rectified_mat(px_per_mm=px_per_mm, bg_bgr=(90, 90, 90))
        scene = _make_rectified_mat(px_per_mm=px_per_mm, bg_bgr=(35, 35, 35))

        center_px = ((225.0 - origin_mm) * px_per_mm, (225.0 - origin_mm) * px_per_mm)
        rect = (center_px, (330.0 * px_per_mm, 330.0 * px_per_mm), 17.0)
        pts = np.round(cv2.boxPoints(rect)).astype(np.int32)
        cv2.fillConvexPoly(scene, pts, (235, 232, 225))
        # Dark interior motif to verify hole filling.
        cv2.circle(scene, (int(center_px[0]), int(center_px[1])), 35, (40, 40, 40), -1)

        det = detect_napkin(
            scene,
            px_per_mm=px_per_mm,
            origin_x_mm=origin_mm,
            origin_y_mm=origin_mm,
            mat_roi_mm=(0.0, 0.0, 450.0, 450.0),
            empty_mat_rectified=empty_mat,
        )
        self.assertEqual(det.shape, NapkinShape.RECTANGULAR)
        self.assertEqual(det.suggested_size_category, SizeCategory.SIZE_18)
        self.assertAlmostEqual(det.folded_width_mm, 165.0, delta=3.0)
        self.assertAlmostEqual(det.folded_height_mm, 165.0, delta=3.0)
        self.assertGreater(det.confidence, 0.9)

    def test_detect_round_napkin(self) -> None:
        px_per_mm = 2.0
        origin_mm = -35.0
        scene = _make_rectified_mat(px_per_mm=px_per_mm, bg_bgr=(30, 30, 30))
        center_px = (int((225.0 - origin_mm) * px_per_mm), int((225.0 - origin_mm) * px_per_mm))
        radius_px = int(150.0 * px_per_mm)
        cv2.circle(scene, center_px, radius_px, (240, 235, 210), -1)

        det = detect_napkin(
            scene,
            px_per_mm=px_per_mm,
            origin_x_mm=origin_mm,
            origin_y_mm=origin_mm,
            mat_roi_mm=(0.0, 0.0, 450.0, 450.0),
        )
        self.assertEqual(det.shape, NapkinShape.ROUND)
        self.assertEqual(det.suggested_size_category, SizeCategory.KEREK)
        self.assertAlmostEqual(det.folded_width_mm, 150.0, delta=4.0)

    def test_detect_shaped_napkin(self) -> None:
        px_per_mm = 2.0
        origin_mm = -35.0
        scene = _make_rectified_mat(px_per_mm=px_per_mm, bg_bgr=(30, 30, 30))
        cx = int((225.0 - origin_mm) * px_per_mm)
        cy = int((225.0 - origin_mm) * px_per_mm)
        # 4-lobed clover / die-cut shape (concave like the lemon napkin).
        for dx, dy in [(-110, -110), (110, -110), (-110, 110), (110, 110)]:
            cv2.circle(scene, (cx + dx, cy + dy), 115, (230, 230, 100), -1)
        cv2.rectangle(scene, (cx - 100, cy - 100), (cx + 100, cy + 100), (240, 240, 240), -1)

        det = detect_napkin(
            scene,
            px_per_mm=px_per_mm,
            origin_x_mm=origin_mm,
            origin_y_mm=origin_mm,
            mat_roi_mm=(0.0, 0.0, 450.0, 450.0),
        )
        self.assertEqual(det.shape, NapkinShape.SHAPED)
        self.assertEqual(det.suggested_size_category, SizeCategory.FIGURAS)

    def test_rotate_90_dimensions(self) -> None:
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        rot_cw = rotate_90(img, clockwise=True)
        rot_ccw = rotate_90(img, clockwise=False)
        self.assertEqual(rot_cw.shape, (200, 100, 3))
        self.assertEqual(rot_ccw.shape, (200, 100, 3))

    def test_pipeline_end_to_end_synthetic(self) -> None:
        spec = CharucoBoardSpec()
        charuco_img, h_mat = _make_synthetic_charuco(spec, legacy_pattern=False)
        # Build a dark mat image in the same camera view as the synthetic ChArUco board.
        board_w, board_h = int(spec.grid_width_mm * 3), int(spec.grid_height_mm * 3)
        empty_board = np.full((board_h, board_w, 3), (85, 85, 85), np.uint8)
        empty_cam = cv2.warpPerspective(
            empty_board, h_mat, (charuco_img.shape[1], charuco_img.shape[0]), borderValue=(190, 170, 140)
        )

        napkin_board = np.full((board_h, board_w, 3), (30, 30, 30), np.uint8)
        cx, cy = board_w // 2, board_h // 2
        half = int(165.0 * 3)
        cv2.rectangle(
            napkin_board,
            (cx - half, cy - half),
            (cx + half, cy + half),
            (235, 235, 235),
            -1,
        )
        napkin_cam = cv2.warpPerspective(
            napkin_board, h_mat, (charuco_img.shape[1], charuco_img.shape[0]), borderValue=(190, 170, 140)
        )

        pipeline = VisionPipeline(board_spec=spec, px_per_mm=2.0)
        pipeline.calibrate_from_charuco(charuco_img)
        roi = pipeline.set_empty_mat_reference(empty_cam)
        self.assertLess(roi[0], 30.0)
        self.assertGreater(roi[2], 420.0)

        result = pipeline.scan_napkin(napkin_cam)
        self.assertEqual(result.detection.shape, NapkinShape.RECTANGULAR)
        self.assertEqual(result.detection.suggested_size_category, SizeCategory.SIZE_18)
        self.assertAlmostEqual(result.detection.folded_width_mm, 165.0, delta=3.5)
        self.assertGreater(result.cropped_image.shape[0], 600)
        self.assertGreater(result.cropped_image.shape[1], 600)

    def test_detect_black_mat_roi_with_vignette_color_cast(self) -> None:
        px_per_mm = 2.0
        origin_mm = -35.0
        canvas_px = int(round(520.0 * px_per_mm))
        # Bright wood/tile border surrounding a dark felt mat [-15..465] mm.
        img = np.full((canvas_px, canvas_px, 3), (225, 235, 240), dtype=np.uint8)
        m0 = int(round((-15.0 - origin_mm) * px_per_mm))
        m1 = int(round((465.0 - origin_mm) * px_per_mm))
        yy, xx = np.mgrid[m0:m1, m0:m1]
        cy = 0.5 * (m0 + m1)
        cx = 0.5 * (m0 + m1)
        r_norm = np.hypot(xx - cx, yy - cy) / (0.5 * (m1 - m0))
        r_norm = np.clip(r_norm, 0.0, 1.0)
        # Simulate dark felt (V ~ 48) with radial lens vignette color cast (B-R ~ 14 at edges,
        # which blows HSV saturation up to ~75 while Lab chroma remains small).
        base = 56.0 - 12.0 * r_norm
        img[m0:m1, m0:m1, 0] = np.clip(base + 10.0 * r_norm, 0, 255).astype(np.uint8)  # B
        img[m0:m1, m0:m1, 1] = np.clip(base + 2.0 * r_norm, 0, 255).astype(np.uint8)   # G
        img[m0:m1, m0:m1, 2] = np.clip(base - 4.0 * r_norm, 0, 255).astype(np.uint8)   # R

        roi = detect_black_mat_roi(
            img,
            px_per_mm=px_per_mm,
            origin_x_mm=origin_mm,
            origin_y_mm=origin_mm,
        )
        self.assertLess(roi[0], 0.0)
        self.assertLess(roi[1], 0.0)
        self.assertGreater(roi[2], 450.0)
        self.assertGreater(roi[3], 450.0)

        live_empty = REPO_ROOT / "captures" / "agent_state" / "empty_mat_rectified.jpg"
        if live_empty.is_file():
            live_img = cv2.imread(str(live_empty), cv2.IMREAD_COLOR)
            if live_img is not None:
                live_roi = detect_black_mat_roi(
                    live_img,
                    px_per_mm=5.0,
                    origin_x_mm=-35.0,
                    origin_y_mm=-35.0,
                )
                self.assertGreater(live_roi[2] - live_roi[0], 450.0)
                self.assertGreater(live_roi[3] - live_roi[1], 450.0)

    def test_live_crop_tracker_ema_stability_and_empty_mat(self) -> None:
        data_dir = REPO_ROOT / "tests" / "data"
        charuco = cv2.imread(str(data_dir / "charuco.jpg"), cv2.IMREAD_COLOR)
        empty = cv2.imread(str(data_dir / "empty_felt_mat.jpg"), cv2.IMREAD_COLOR)
        napkin1 = cv2.imread(str(data_dir / "napkin1.jpg"), cv2.IMREAD_COLOR)

        pipeline = VisionPipeline()
        pipeline.calibrate_from_charuco(charuco)
        pipeline.set_empty_mat_reference(empty)
        cal = pipeline.calibration
        assert cal is not None and pipeline.empty_mat_rectified is not None

        px_mm = 0.75
        small_dim = int(round((cal.board_spec.grid_width_mm + 2.0 * pipeline.margin_mm) * px_mm))
        empty_small = cv2.resize(
            pipeline.empty_mat_rectified, (small_dim, small_dim), interpolation=cv2.INTER_AREA
        )
        empty_preview = cv2.resize(empty, (640, 480), interpolation=cv2.INTER_AREA)
        napkin_preview = cv2.resize(napkin1, (640, 480), interpolation=cv2.INTER_AREA)

        tracker = LiveCropTracker()
        # Vignette-compensated subtraction must reject empty mat hotspots.
        snap_empty = tracker.update_from_frame(
            empty_preview, cal, empty_mat_small=empty_small, px_per_mm=px_mm
        )
        self.assertFalse(snap_empty.detected)
        self.assertFalse(snap_empty.stable)

        # Feed napkin frames -> settles to stable after >= 3 consistent hits.
        snap1 = tracker.update_from_frame(
            napkin_preview, cal, empty_mat_small=empty_small, px_per_mm=px_mm
        )
        self.assertTrue(snap1.detected)
        self.assertFalse(snap1.stable)
        self.assertEqual(snap1.suggested_size_category, "18")
        self.assertAlmostEqual(snap1.folded_width_cm or 0.0, 16.3, delta=0.8)

        snap2 = tracker.update_from_frame(
            napkin_preview, cal, empty_mat_small=empty_small, px_per_mm=px_mm
        )
        snap3 = tracker.update_from_frame(
            napkin_preview, cal, empty_mat_small=empty_small, px_per_mm=px_mm
        )
        snap4 = tracker.update_from_frame(
            napkin_preview, cal, empty_mat_small=empty_small, px_per_mm=px_mm
        )
        self.assertTrue(snap2.detected)
        self.assertTrue(snap3.detected)
        self.assertTrue(snap4.stable)
        self.assertGreater(snap4.stability_score, 0.7)

        # Transient miss hysteresis: 1-2 empty frames keep detected=True (unstable), 3rd clears it.
        miss1 = tracker.update_from_frame(
            empty_preview, cal, empty_mat_small=empty_small, px_per_mm=px_mm
        )
        miss2 = tracker.update_from_frame(
            empty_preview, cal, empty_mat_small=empty_small, px_per_mm=px_mm
        )
        miss3 = tracker.update_from_frame(
            empty_preview, cal, empty_mat_small=empty_small, px_per_mm=px_mm
        )
        self.assertTrue(miss1.detected)
        self.assertFalse(miss1.stable)
        self.assertTrue(miss2.detected)
        self.assertFalse(miss3.detected)

        # 45-degree diamond orientation hysteresis: small noise doesn't flip corner 0 index.
        spec = CharucoBoardSpec()
        synthetic_cal = cal
        diamond_tracker = LiveCropTracker()
        # Use synthetic rectified frames via _stabilize_top_left_order check
        from szalvetatar.vision.live_crop import _stabilize_top_left_order

        q_base = np.array(
            [[225.0, 75.0], [375.0, 225.0], [225.0, 375.0], [75.0, 225.0]], dtype=np.float64
        )
        # Slightly perturb corner 3 so x+y is barely smaller than corner 0 (within 15 mm hysteresis)
        q_jitter = q_base.copy()
        q_jitter[3, 0] -= 3.0
        stabilized = _stabilize_top_left_order(q_jitter, hysteresis_mm=15.0)
        np.testing.assert_allclose(stabilized[0], q_jitter[0])
        self.assertIsNotNone(spec)
        self.assertIsNotNone(synthetic_cal)
        self.assertIsNotNone(diamond_tracker)


if __name__ == "__main__":
    unittest.main()
