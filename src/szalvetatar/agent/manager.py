from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
import json
from pathlib import Path
import threading
import time
import uuid

import cv2
import numpy as np

from szalvetatar.agent.schemas import (
    CalibrationResponse,
    CaptureResponse,
    ClassificationSchema,
    HealthResponse,
    LiveStatusResponse,
    ReferenceResponse,
    RotateResponse,
)
from szalvetatar.camera.service import CameraError, CameraService
from szalvetatar.config import (
    AGENT_STATE_DIR,
    AGENT_STREAM_FPS,
    AGENT_STREAM_JPEG_QUALITY,
    AGENT_STREAM_MAX_WIDTH,
    DEFAULT_CAMERA_INDEX,
    DEFAULT_FOLD_DIVISOR,
    LIVE_DETECT_FPS,
    LIVE_DETECT_PX_PER_MM,
    PHOTO_HEIGHT,
    PHOTO_JPEG_QUALITY,
    PHOTO_STABILIZATION_FRAMES,
    PHOTO_WIDTH,
    PREVIEW_FPS,
    PREVIEW_HEIGHT,
    PREVIEW_WIDTH,
)
from szalvetatar.models.taxonomy import NapkinShape, classify_size_category
from szalvetatar.models.vision import SessionCalibration
from szalvetatar.vision import (
    LiveCropSnapshot,
    LiveCropTracker,
    NapkinClassifier,
    VisionError,
    VisionPipeline,
    detect_black_mat_roi,
    expand_quad,
    order_quad_points,
    rectify_board,
    rotate_90,
    scale_homography_for_resolution,
)

_MAT_STREAM_SIZE = 480
_LIVE_CROP_CANVAS_BG = (22, 20, 20)  # Matches --stage (#141416) in BGR
VALID_STREAM_VIEWS: frozenset[str] = frozenset({"full", "mat", "overlay", "crop"})
_FALLBACK_QUAD_NORM: list[list[float]] = [
    [0.15, 0.15],
    [0.85, 0.15],
    [0.85, 0.85],
    [0.15, 0.85],
]


class AgentManager:
    """Thread-safe coordinator for USB camera streaming and ChArUco/napkin vision."""

    def __init__(
        self,
        camera: CameraService | None = None,
        pipeline: VisionPipeline | None = None,
        state_dir: str | Path = AGENT_STATE_DIR,
        stream_jpeg_quality: int = AGENT_STREAM_JPEG_QUALITY,
        stream_max_width: int = AGENT_STREAM_MAX_WIDTH,
        stream_fps: int = AGENT_STREAM_FPS,
    ) -> None:
        self.camera = camera if camera is not None else CameraService()
        self.pipeline = pipeline if pipeline is not None else VisionPipeline()
        self.classifier = NapkinClassifier()
        self.state_dir = Path(state_dir)
        self.captures_dir = self.state_dir / "captures"
        self.stream_jpeg_quality = int(stream_jpeg_quality)
        self.stream_max_width = int(stream_max_width)
        self.stream_fps = max(1, int(stream_fps))

        self._camera_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._frame_cond = threading.Condition()
        self._cached_camera_open = False
        self._cached_camera_index: int | None = None
        self._cached_resolution: tuple[int, int] = (0, 0)
        self._cached_fps = 0.0
        self._cached_fourcc = ""
        self._cached_exposure_auto = True
        self._cached_exposure_value: float | None = None
        self._capturing_high_res = False
        self._auto_calibrate_exposure = True
        self._latest_jpegs: dict[str, bytes | None] = {v: None for v in VALID_STREAM_VIEWS}
        self._frame_seqs: dict[str, int] = {v: 0 for v in VALID_STREAM_VIEWS}
        self._stream_subscribers: dict[str, int] = {v: 0 for v in VALID_STREAM_VIEWS}
        self._client_stream_tokens: dict[str, int] = {}
        self._stream_epoch = 0
        self._mat_warp_cache: tuple[
            tuple[int, int, int, tuple[float, float, float, float] | None],
            np.ndarray,
        ] | None = None
        self._empty_mat_small_cache: tuple[tuple[int, int, int], np.ndarray] | None = None
        self._live_tracker = LiveCropTracker()
        self._live_cond = threading.Condition()
        self._live_pending_frame: np.ndarray | None = None
        self._live_pending_seq = 0
        self._last_live_poll_ts = 0.0
        self._live_thread: threading.Thread | None = None
        self._measured_stream_fps = 0.0
        self._preview_stop = threading.Event()
        self._preview_paused = threading.Event()
        self._preview_thread: threading.Thread | None = None

        self._preview_width = PREVIEW_WIDTH
        self._preview_height = PREVIEW_HEIGHT
        self._preview_fps: int | None = PREVIEW_FPS

        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        self._try_load_persisted_state()

    def _sync_camera_cache_unlocked(self) -> None:
        """Snapshot camera status while self._camera_lock is held."""
        is_open = bool(self.camera.is_open)
        cam_idx = self.camera.camera_index if is_open else None
        resolution = self.camera.get_resolution() if is_open else (0, 0)
        fps = float(self.camera.get_fps()) if is_open else 0.0
        fourcc = getattr(self.camera, "get_fourcc", lambda: "")() if is_open else ""
        exp_auto = bool(getattr(self.camera, "exposure_auto", True)) if is_open else True
        exp_val = getattr(self.camera, "exposure_value", None) if is_open else None
        with self._state_lock:
            self._cached_camera_open = is_open
            self._cached_camera_index = cam_idx
            self._cached_resolution = (int(resolution[0]), int(resolution[1]))
            self._cached_fps = fps
            self._cached_fourcc = str(fourcc)
            self._cached_exposure_auto = exp_auto
            self._cached_exposure_value = float(exp_val) if exp_val is not None else None

    def _try_load_persisted_state(self) -> None:
        cal_path = self.state_dir / "session_calibration.json"
        if cal_path.is_file():
            try:
                self.pipeline.calibration = SessionCalibration.load(cal_path)
            except Exception:
                self.pipeline.calibration = None

        empty_path = self.state_dir / "empty_mat_rectified.jpg"
        if empty_path.is_file() and self.pipeline.calibration is not None:
            img = cv2.imread(str(empty_path), cv2.IMREAD_COLOR)
            if img is not None:
                self.pipeline.empty_mat_rectified = img
                cal = self.pipeline.calibration
                roi = cal.mat_roi_mm
                needs_heal = (
                    roi is None
                    or (roi[2] - roi[0]) < 400.0
                    or (roi[3] - roi[1]) < 400.0
                )
                if needs_heal:
                    try:
                        healed_roi = detect_black_mat_roi(
                            img,
                            px_per_mm=self.pipeline.px_per_mm,
                            origin_x_mm=self.pipeline.origin_x_mm,
                            origin_y_mm=self.pipeline.origin_y_mm,
                            min_grid_width_mm=cal.board_spec.grid_width_mm,
                            min_grid_height_mm=cal.board_spec.grid_height_mm,
                        )
                        cal.mat_roi_mm = healed_roi
                        cal.save(cal_path)
                    except Exception:
                        pass

    def health(self) -> HealthResponse:
        with self._state_lock:
            cal = self.pipeline.calibration
            cal_at = cal.calibrated_at if cal is not None else None
            cal_age = (
                max(0, int(time.time() - cal_at))
                if cal_at is not None
                else None
            )
            scans_since = int(cal.scans_since_calibration) if cal is not None else 0
            return HealthResponse(
                status="ok",
                camera_open=self._cached_camera_open,
                camera_index=self._cached_camera_index,
                preview_resolution=self._cached_resolution,
                fps=self._cached_fps,
                fourcc=self._cached_fourcc,
                stream_fps=round(self._measured_stream_fps, 1),
                calibrated=cal is not None,
                has_empty_mat_reference=self.pipeline.empty_mat_rectified is not None,
                calibrated_at=cal_at,
                calibration_age_seconds=cal_age,
                scans_since_calibration=scans_since,
                exposure_auto=self._cached_exposure_auto,
                exposure_value=self._cached_exposure_value,
                capturing=self._capturing_high_res,
            )

    def open_camera(
        self,
        camera_index: int = DEFAULT_CAMERA_INDEX,
        width: int = PREVIEW_WIDTH,
        height: int = PREVIEW_HEIGHT,
        fps: int | None = PREVIEW_FPS,
    ) -> HealthResponse:
        self.close_camera()
        with self._camera_lock:
            self._preview_width = width
            self._preview_height = height
            self._preview_fps = fps
            self._auto_calibrate_exposure = True
            self.camera.open(
                camera_index=camera_index,
                width=width,
                height=height,
                fps=fps,
            )
            self._sync_camera_cache_unlocked()
            self._live_tracker.reset()
            self._preview_stop.clear()
            self._preview_paused.clear()
            self._preview_thread = threading.Thread(
                target=self._preview_loop,
                name="szalvetatar-preview",
                daemon=True,
            )
            self._live_thread = threading.Thread(
                target=self._live_detect_loop,
                name="szalvetatar-live-crop",
                daemon=True,
            )
            self._preview_thread.start()
            self._live_thread.start()
        return self.health()

    def close_camera(self) -> HealthResponse:
        self._preview_stop.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        with self._live_cond:
            self._live_cond.notify_all()
        thread = self._preview_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        live_thread = self._live_thread
        if live_thread is not None and live_thread.is_alive():
            live_thread.join(timeout=2.0)
        with self._camera_lock:
            self._preview_thread = None
            self._live_thread = None
            self.camera.close()
            self._sync_camera_cache_unlocked()
        with self._state_lock:
            for v in VALID_STREAM_VIEWS:
                self._latest_jpegs[v] = None
                self._frame_seqs[v] = 0
            self._measured_stream_fps = 0.0
            self._mat_warp_cache = None
            self._empty_mat_small_cache = None
            self._capturing_high_res = False
        with self._live_cond:
            self._live_pending_frame = None
        self._live_tracker.reset()
        return self.health()

    def configure_exposure(
        self,
        auto: bool | None = None,
        exposure: float | None = None,
        step: int | None = None,
    ) -> HealthResponse:
        with self._camera_lock:
            if not self.camera.is_open:
                raise CameraError("A kamera nincs megnyitva.")
            if auto is not None:
                if hasattr(self.camera, "set_auto_exposure"):
                    self.camera.set_auto_exposure(bool(auto))
                self._auto_calibrate_exposure = bool(auto)
            elif exposure is not None:
                if hasattr(self.camera, "lock_exposure"):
                    self.camera.lock_exposure(float(exposure))
                self._auto_calibrate_exposure = False
            elif step is not None and step != 0:
                if hasattr(self.camera, "adjust_exposure"):
                    self.camera.adjust_exposure(int(step))
                self._auto_calibrate_exposure = False
            self._sync_camera_cache_unlocked()
        return self.health()

    def _get_mat_homography(self, frame_w: int, frame_h: int) -> np.ndarray | None:
        with self._state_lock:
            cal = self.pipeline.calibration
        if cal is None:
            return None
        cache_key = (frame_w, frame_h, id(cal), cal.mat_roi_mm)
        if self._mat_warp_cache is not None and self._mat_warp_cache[0] == cache_key:
            return self._mat_warp_cache[1]
        x0_mm, y0_mm, x1_mm, y1_mm = (
            cal.mat_roi_mm
            if cal.mat_roi_mm is not None
            else (
                -15.0,
                -15.0,
                cal.board_spec.grid_width_mm + 15.0,
                cal.board_spec.grid_height_mm + 15.0,
            )
        )
        roi_w = max(x1_mm - x0_mm, 1.0)
        roi_h = max(y1_mm - y0_mm, 1.0)
        sx = _MAT_STREAM_SIZE / roi_w
        sy = _MAT_STREAM_SIZE / roi_h
        mm_to_mat = np.array(
            [
                [sx, 0.0, -x0_mm * sx],
                [0.0, sy, -y0_mm * sy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        h_img_to_mm = scale_homography_for_resolution(cal, (frame_w, frame_h))
        h_img_to_mat = mm_to_mat @ h_img_to_mm
        self._mat_warp_cache = (cache_key, h_img_to_mat)
        return h_img_to_mat

    def _warp_preview_to_mat(self, frame: np.ndarray) -> np.ndarray:
        """Warp preview frame into a square showing only the calibrated felt mat."""
        h, w = frame.shape[:2]
        h_img_to_mat = self._get_mat_homography(w, h)
        if h_img_to_mat is None:
            side = min(h, w)
            y0 = (h - side) // 2
            x0 = (w - side) // 2
            cropped = frame[y0 : y0 + side, x0 : x0 + side]
            if side != _MAT_STREAM_SIZE:
                return cv2.resize(
                    cropped,
                    (_MAT_STREAM_SIZE, _MAT_STREAM_SIZE),
                    interpolation=cv2.INTER_LINEAR,
                )
            return cropped

        return cv2.warpPerspective(
            frame,
            h_img_to_mat,
            (_MAT_STREAM_SIZE, _MAT_STREAM_SIZE),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

    def _get_empty_mat_small(
        self,
        cal: SessionCalibration,
        px_per_mm: float = LIVE_DETECT_PX_PER_MM,
    ) -> np.ndarray | None:
        with self._state_lock:
            empty = self.pipeline.empty_mat_rectified
            margin_mm = self.pipeline.margin_mm
        if empty is None:
            return None
        target_w = int(round((cal.board_spec.grid_width_mm + 2.0 * margin_mm) * px_per_mm))
        target_h = int(round((cal.board_spec.grid_height_mm + 2.0 * margin_mm) * px_per_mm))
        cache_key = (id(empty), target_w, target_h)
        if self._empty_mat_small_cache is not None and self._empty_mat_small_cache[0] == cache_key:
            return self._empty_mat_small_cache[1]
        resized = cv2.resize(empty, (target_w, target_h), interpolation=cv2.INTER_AREA)
        self._empty_mat_small_cache = (cache_key, resized)
        return resized

    def _is_live_detection_needed(self) -> bool:
        with self._frame_cond:
            need_view = (
                self._stream_subscribers["overlay"] > 0
                or self._stream_subscribers["crop"] > 0
            )
        recently_polled = (time.monotonic() - self._last_live_poll_ts) < 3.0
        with self._state_lock:
            calibrated = self.pipeline.calibration is not None
        return calibrated and (need_view or recently_polled)

    def _live_detect_loop(self) -> None:
        min_interval = 1.0 / float(max(1, LIVE_DETECT_FPS))
        last_seen_seq = -1
        last_run_at = 0.0

        while not self._preview_stop.is_set():
            with self._live_cond:
                while (
                    not self._preview_stop.is_set()
                    and (
                        self._preview_paused.is_set()
                        or self._live_pending_frame is None
                        or self._live_pending_seq == last_seen_seq
                    )
                ):
                    self._live_cond.wait(timeout=0.25)
                if self._preview_stop.is_set():
                    break
                if self._preview_paused.is_set():
                    continue
                frame = self._live_pending_frame
                seq = self._live_pending_seq

            if frame is None or seq == last_seen_seq:
                continue

            wait_s = min_interval - (time.monotonic() - last_run_at)
            if wait_s > 0.0:
                time.sleep(min(wait_s, 0.1))

            with self._state_lock:
                cal = self.pipeline.calibration
                margin_mm = self.pipeline.margin_mm
            if cal is None:
                last_seen_seq = seq
                continue

            empty_small = self._get_empty_mat_small(cal, px_per_mm=LIVE_DETECT_PX_PER_MM)
            self._live_tracker.update_from_frame(
                frame_bgr=frame,
                calibration=cal,
                empty_mat_small=empty_small,
                px_per_mm=LIVE_DETECT_PX_PER_MM,
                margin_mm=margin_mm,
            )
            last_seen_seq = seq
            last_run_at = time.monotonic()

    def _render_live_overlay_frame(
        self,
        mat_frame: np.ndarray,
        snap: LiveCropSnapshot,
    ) -> np.ndarray:
        out = mat_frame.copy()
        if not snap.detected or not snap.quad_norm or len(snap.quad_norm) != 4:
            return out
        h, w = out.shape[:2]
        pts = np.array(
            [
                [
                    int(np.clip(round(p[0] * (w - 1)), 0, w - 1)),
                    int(np.clip(round(p[1] * (h - 1)), 0, h - 1)),
                ]
                for p in snap.quad_norm
            ],
            dtype=np.int32,
        )
        # Green when stable (#22c55e), amber while settling (#f59e0b) in BGR.
        color = (94, 197, 34) if snap.stable else (11, 158, 245)
        cv2.polylines(out, [pts.reshape(-1, 1, 2)], True, color, 2, cv2.LINE_AA)
        cv2.line(out, tuple(pts[0]), tuple(pts[1]), (94, 197, 34), 3, cv2.LINE_AA)
        for pt in pts:
            center = (int(pt[0]), int(pt[1]))
            cv2.circle(out, center, 5, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(out, center, 5, (24, 24, 27), 1, cv2.LINE_AA)
        return out

    def _render_live_crop_frame(
        self,
        raw_frame: np.ndarray,
        mat_frame: np.ndarray | None,
        snap: LiveCropSnapshot,
    ) -> np.ndarray:
        if not snap.detected or not snap.quad_norm or len(snap.quad_norm) != 4:
            base = mat_frame if mat_frame is not None else self._warp_preview_to_mat(raw_frame)
            return cv2.convertScaleAbs(base, alpha=0.58, beta=0)

        src_mat = np.array(
            [[p[0] * _MAT_STREAM_SIZE, p[1] * _MAT_STREAM_SIZE] for p in snap.quad_norm],
            dtype=np.float32,
        )
        w_mm = snap.unfolded_width_mm or 1.0
        h_mm = snap.unfolded_height_mm or 1.0
        aspect = float(np.clip(w_mm / max(h_mm, 1.0), 0.2, 5.0))
        max_dim = 464.0
        if aspect >= 1.0:
            raw_w = max_dim
            raw_h = max(64.0, max_dim / aspect)
        else:
            raw_h = max_dim
            raw_w = max(64.0, max_dim * aspect)
        out_w = max(64, int(round(raw_w / 4.0)) * 4)
        out_h = max(64, int(round(raw_h / 4.0)) * 4)
        x_off = 0.5 * (_MAT_STREAM_SIZE - out_w)
        y_off = 0.5 * (_MAT_STREAM_SIZE - out_h)
        dst_canvas = np.array(
            [
                [x_off, y_off],
                [x_off + out_w - 1.0, y_off],
                [x_off + out_w - 1.0, y_off + out_h - 1.0],
                [x_off, y_off + out_h - 1.0],
            ],
            dtype=np.float32,
        )
        h_mat_to_canvas = cv2.getPerspectiveTransform(src_mat, dst_canvas)
        h_img_to_mat = self._get_mat_homography(raw_frame.shape[1], raw_frame.shape[0])
        if h_img_to_mat is not None:
            h_cam_to_canvas = h_mat_to_canvas @ h_img_to_mat
            return cv2.warpPerspective(
                raw_frame,
                h_cam_to_canvas,
                (_MAT_STREAM_SIZE, _MAT_STREAM_SIZE),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=_LIVE_CROP_CANVAS_BG,
            )

        base = mat_frame if mat_frame is not None else self._warp_preview_to_mat(raw_frame)
        return cv2.warpPerspective(
            base,
            h_mat_to_canvas,
            (_MAT_STREAM_SIZE, _MAT_STREAM_SIZE),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=_LIVE_CROP_CANVAS_BG,
        )

    def _run_immediate_live_pass(self, frame: np.ndarray) -> LiveCropSnapshot:
        with self._state_lock:
            cal = self.pipeline.calibration
            margin_mm = self.pipeline.margin_mm
        if cal is None:
            return LiveCropSnapshot()
        empty_small = self._get_empty_mat_small(cal, px_per_mm=LIVE_DETECT_PX_PER_MM)
        return self._live_tracker.update_from_frame(
            frame_bgr=frame,
            calibration=cal,
            empty_mat_small=empty_small,
            px_per_mm=LIVE_DETECT_PX_PER_MM,
            margin_mm=margin_mm,
        )

    def live_status(self) -> LiveStatusResponse:
        self._last_live_poll_ts = time.monotonic()
        with self._live_cond:
            self._live_cond.notify_all()
        with self._state_lock:
            active = (
                self._cached_camera_open
                and self.pipeline.calibration is not None
                and not self._capturing_high_res
            )
        if active and self._live_tracker.processed_frames == 0:
            frame: np.ndarray | None = None
            with self._live_cond:
                if self._live_pending_frame is not None:
                    frame = self._live_pending_frame
            if frame is None:
                with self._camera_lock:
                    if self.camera.is_open:
                        frame = self.camera.read_frame()
            if frame is not None:
                self._run_immediate_live_pass(frame)

        snap = self._live_tracker.snapshot
        return LiveStatusResponse(
            active=active,
            detected=snap.detected,
            stable=snap.stable,
            stability_score=snap.stability_score,
            shape=snap.shape,
            suggested_size_category=snap.suggested_size_category,
            unfolded_width_mm=snap.unfolded_width_mm,
            unfolded_height_mm=snap.unfolded_height_mm,
            folded_width_cm=snap.folded_width_cm,
            folded_height_cm=snap.folded_height_cm,
            angle_deg=snap.angle_deg,
            confidence=snap.confidence,
            quad_norm=snap.quad_norm,
            latency_ms=snap.latency_ms,
        )

    def _preview_loop(self) -> None:
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, self.stream_jpeg_quality]
        encode_interval = 1.0 / float(self.stream_fps)
        last_encode_time = 0.0
        use_grab_retrieve = hasattr(self.camera, "grab_frame") and hasattr(
            self.camera, "retrieve_frame"
        )

        while not self._preview_stop.is_set():
            if self._preview_paused.is_set():
                time.sleep(0.02)
                continue

            with self._frame_cond:
                need_full = (
                    self._stream_subscribers["full"] > 0
                    or self._latest_jpegs["full"] is None
                )
                need_mat = (
                    self._stream_subscribers["mat"] > 0
                    or self._latest_jpegs["mat"] is None
                )
                need_overlay = self._stream_subscribers["overlay"] > 0
                need_crop = self._stream_subscribers["crop"] > 0

            need_live_detect = self._is_live_detection_needed()
            need_any_encode = need_full or need_mat or need_overlay or need_crop

            # Continuously drain hardware frames without sleeping so DirectShow/V4L2
            # FIFO buffers never accumulate stale frames (zero-lag preview).
            t0 = time.monotonic()
            frame: np.ndarray | None = None
            with self._camera_lock:
                if not self.camera.is_open:
                    break
                if use_grab_retrieve:
                    grabbed = self.camera.grab_frame()
                    now = time.monotonic()
                    if (
                        grabbed
                        and (need_any_encode or need_live_detect)
                        and (now - last_encode_time) >= encode_interval
                    ):
                        frame = self.camera.retrieve_frame()
                else:
                    frame = self.camera.read_frame()
                    now = time.monotonic()

            grab_dt = time.monotonic() - t0

            if frame is not None:
                if need_live_detect:
                    with self._live_cond:
                        self._live_pending_frame = frame
                        self._live_pending_seq += 1
                        self._live_cond.notify_all()

                # Resize and JPEG-encode outside locks so camera controls stay responsive.
                encoded_map: dict[str, bytes] = {}
                mat_frame: np.ndarray | None = None

                if need_full:
                    stream_frame = frame
                    if self.stream_max_width > 0 and frame.shape[1] > self.stream_max_width:
                        scale = self.stream_max_width / float(frame.shape[1])
                        new_h = max(1, int(round(frame.shape[0] * scale)))
                        stream_frame = cv2.resize(
                            frame,
                            (self.stream_max_width, new_h),
                            interpolation=cv2.INTER_LINEAR,
                        )
                    ok, encoded = cv2.imencode(".jpg", stream_frame, encode_params)
                    if ok:
                        encoded_map["full"] = encoded.tobytes()

                if need_mat or need_overlay:
                    mat_frame = self._warp_preview_to_mat(frame)
                    if need_mat:
                        ok_m, encoded_m = cv2.imencode(".jpg", mat_frame, encode_params)
                        if ok_m:
                            encoded_map["mat"] = encoded_m.tobytes()

                if need_overlay or need_crop:
                    snap = self._live_tracker.snapshot
                    if need_overlay and mat_frame is not None:
                        overlay_frame = self._render_live_overlay_frame(mat_frame, snap)
                        ok_o, encoded_o = cv2.imencode(".jpg", overlay_frame, encode_params)
                        if ok_o:
                            encoded_map["overlay"] = encoded_o.tobytes()
                    if need_crop:
                        crop_frame = self._render_live_crop_frame(frame, mat_frame, snap)
                        ok_c, encoded_c = cv2.imencode(".jpg", crop_frame, encode_params)
                        if ok_c:
                            encoded_map["crop"] = encoded_c.tobytes()

                if encoded_map:
                    encoded_at = time.monotonic()
                    if last_encode_time > 0.0:
                        inst_fps = 1.0 / max(encoded_at - last_encode_time, 1e-4)
                        if self._measured_stream_fps <= 0.0:
                            self._measured_stream_fps = inst_fps
                        else:
                            self._measured_stream_fps = (
                                0.8 * self._measured_stream_fps + 0.2 * inst_fps
                            )
                    last_encode_time = encoded_at
                    with self._frame_cond:
                        for view_key, payload in encoded_map.items():
                            self._latest_jpegs[view_key] = payload
                            self._frame_seqs[view_key] += 1
                        self._frame_cond.notify_all()

            # Guard against busy-spinning when driven by a non-blocking in-memory test stub.
            if grab_dt < 0.002:
                time.sleep(0.005)

    def add_stream_subscriber(self, view: str = "full") -> None:
        self.register_stream(view=view, client_id=None)

    def register_stream(
        self,
        view: str = "full",
        client_id: str | None = None,
    ) -> tuple[int, int]:
        if view not in VALID_STREAM_VIEWS:
            raise VisionError(
                f"Érvénytelen nézet: {view!r} (támogatott: 'full', 'mat', 'overlay', 'crop')"
            )
        with self._frame_cond:
            self._stream_subscribers[view] += 1
            token = 0
            if client_id:
                token = self._client_stream_tokens.get(client_id, 0) + 1
                self._client_stream_tokens[client_id] = token
            epoch = self._stream_epoch
            self._frame_cond.notify_all()
        if view in {"overlay", "crop"}:
            with self._live_cond:
                self._live_cond.notify_all()
        return epoch, token

    def is_stream_current(
        self,
        client_id: str | None,
        stream_epoch: int,
        client_token: int,
    ) -> bool:
        with self._frame_cond:
            if self._preview_stop.is_set() or not self._cached_camera_open:
                return False
            if stream_epoch != self._stream_epoch:
                return False
            if client_id and self._client_stream_tokens.get(client_id) != client_token:
                return False
            return True

    def remove_stream_subscriber(self, view: str = "full") -> None:
        if view not in VALID_STREAM_VIEWS:
            return
        with self._frame_cond:
            self._stream_subscribers[view] = max(0, self._stream_subscribers[view] - 1)

    def wait_next_mjpeg_chunk(
        self,
        view: str,
        last_seq: int,
        sent_first: bool,
        timeout_s: float = 0.4,
    ) -> tuple[bytes | None, int, bool]:
        """Wait briefly for the next MJPEG chunk so async callers can check disconnect state."""
        if view not in VALID_STREAM_VIEWS:
            return None, last_seq, sent_first
        with self._frame_cond:
            if self._preview_stop.is_set() or not self._cached_camera_open:
                return None, last_seq, sent_first
            cur_jpeg = self._latest_jpegs[view]
            cur_seq = self._frame_seqs[view]
            if cur_jpeg is None or cur_seq == last_seq:
                self._frame_cond.wait(timeout=timeout_s)
                if self._preview_stop.is_set() or not self._cached_camera_open:
                    return None, last_seq, sent_first
                cur_jpeg = self._latest_jpegs[view]
                cur_seq = self._frame_seqs[view]
                if cur_jpeg is None or cur_seq == last_seq:
                    return None, last_seq, sent_first
            payload = cur_jpeg
            next_seq = cur_seq

        prefix = b"--frame\r\n" if not sent_first else b""
        chunk = (
            prefix
            + b"Content-Type: image/jpeg\r\n"
            + f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii")
            + payload
            + b"\r\n--frame\r\n"
        )
        return chunk, next_seq, True

    def iter_mjpeg_frames(self, view: str = "full", timeout_s: float = 5.0) -> Iterator[bytes]:
        """Yield multipart/x-mixed-replace JPEG frames formatted for immediate browser flush."""
        self.add_stream_subscriber(view)
        try:
            last_seq = -1
            sent_first = False
            while not self._preview_stop.is_set() and self._cached_camera_open:
                chunk, last_seq, sent_first = self.wait_next_mjpeg_chunk(
                    view=view,
                    last_seq=last_seq,
                    sent_first=sent_first,
                    timeout_s=timeout_s,
                )
                if chunk is None:
                    continue
                yield chunk
        finally:
            self.remove_stream_subscriber(view)

    def _capture_high_res_frame(
        self,
        lock_exposure_after_capture: bool = False,
        unlock_exposure_before_capture: bool = False,
    ) -> np.ndarray:
        self._preview_paused.set()
        with self._frame_cond:
            self._stream_epoch += 1
            self._frame_cond.notify_all()
        with self._state_lock:
            self._capturing_high_res = True
        try:
            with self._camera_lock:
                if not self.camera.is_open:
                    raise CameraError("A kamera nincs megnyitva.")
                try:
                    if unlock_exposure_before_capture and hasattr(self.camera, "set_auto_exposure"):
                        self.camera.set_auto_exposure(True)
                        self.camera.flush_frames(count=3, delay=0.0)
                    frame = self.camera.capture_high_resolution(
                        width=PHOTO_WIDTH,
                        height=PHOTO_HEIGHT,
                        stabilization_frames=PHOTO_STABILIZATION_FRAMES,
                    )
                    if lock_exposure_after_capture and hasattr(self.camera, "lock_exposure"):
                        self.camera.lock_exposure()
                    return frame
                finally:
                    if self.camera.is_open:
                        try:
                            self.camera.set_resolution(
                                self._preview_width,
                                self._preview_height,
                                fps=self._preview_fps,
                            )
                            self.camera.flush_frames(count=2, delay=0.0)
                        except CameraError:
                            pass
                    self._sync_camera_cache_unlocked()
        finally:
            with self._state_lock:
                self._capturing_high_res = False
            self._preview_paused.clear()
            with self._frame_cond:
                self._frame_cond.notify_all()

    def _record_calibration_scan(self) -> None:
        cal = self.pipeline.calibration
        if cal is None:
            return
        cal.scans_since_calibration = int(cal.scans_since_calibration) + 1
        try:
            cal.save(self.state_dir / "session_calibration.json")
        except OSError:
            pass

    def calibrate_from_image(self, image_bgr: np.ndarray) -> CalibrationResponse:
        with self._state_lock:
            cal = self.pipeline.calibrate_from_charuco(image_bgr)
            cal.calibrated_at = time.time()
            cal.scans_since_calibration = 0
            self._mat_warp_cache = None
            self._empty_mat_small_cache = None
            self._live_tracker.reset()
            cal.save(self.state_dir / "session_calibration.json")
            empty_path = self.state_dir / "empty_mat_rectified.jpg"
            if empty_path.is_file():
                empty_path.unlink()
            return CalibrationResponse(
                image_size=cal.image_size,
                detected_markers=cal.detected_markers,
                detected_corners=cal.detected_corners,
                reprojection_error_mm=cal.reprojection_error_mm,
                px_per_mm_approx=cal.px_per_mm_approx,
                legacy_pattern_used=cal.legacy_pattern_used,
                mat_roi_mm=list(cal.mat_roi_mm) if cal.mat_roi_mm is not None else None,
            )

    def calibrate_from_camera(self) -> CalibrationResponse:
        # Keep native camera Auto-Exposure and Auto-White-Balance active for bright natural colors.
        frame = self._capture_high_res_frame()
        return self.calibrate_from_image(frame)

    def set_empty_mat_from_image(self, image_bgr: np.ndarray) -> ReferenceResponse:
        with self._state_lock:
            roi = self.pipeline.set_empty_mat_reference(image_bgr)
            self._mat_warp_cache = None
            self._empty_mat_small_cache = None
            self._live_tracker.reset()
            if self.pipeline.calibration is not None:
                self.pipeline.calibration.save(self.state_dir / "session_calibration.json")
            if self.pipeline.empty_mat_rectified is not None:
                cv2.imwrite(
                    str(self.state_dir / "empty_mat_rectified.jpg"),
                    self.pipeline.empty_mat_rectified,
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )
            return ReferenceResponse(
                mat_roi_mm=[float(v) for v in roi],
                message="Üres fekete filc referencia sikeresen rögzítve.",
            )

    def capture_empty_mat_from_camera(self) -> ReferenceResponse:
        frame = self._capture_high_res_frame()
        return self.set_empty_mat_from_image(frame)

    def _slice_mat_image(
        self,
        rectified: np.ndarray,
        origin_x_mm: float,
        origin_y_mm: float,
        px_per_mm: float,
    ) -> tuple[np.ndarray, int, int]:
        rec_h, rec_w = rectified.shape[:2]
        cal = self.pipeline.calibration
        if cal is not None and cal.mat_roi_mm is not None:
            x0_mm, y0_mm, x1_mm, y1_mm = cal.mat_roi_mm
            rx0 = int(np.clip(round((x0_mm - origin_x_mm) * px_per_mm), 0, rec_w - 1))
            ry0 = int(np.clip(round((y0_mm - origin_y_mm) * px_per_mm), 0, rec_h - 1))
            rx1 = int(np.clip(round((x1_mm - origin_x_mm) * px_per_mm), rx0 + 1, rec_w))
            ry1 = int(np.clip(round((y1_mm - origin_y_mm) * px_per_mm), ry0 + 1, rec_h))
            return rectified[ry0:ry1, rx0:rx1], rx0, ry0
        return rectified, 0, 0

    def scan_from_image(
        self,
        image_bgr: np.ndarray,
        padding_mm: float = 2.0,
        fold_divisor: float = DEFAULT_FOLD_DIVISOR,
        save_raw: bool = False,
    ) -> CaptureResponse:
        with self._state_lock:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            capture_id = f"{timestamp}_{uuid.uuid4().hex[:6]}"
            cropped_path = self.captures_dir / f"{capture_id}_cropped.jpg"
            mat_path = self.captures_dir / f"{capture_id}_mat.jpg"
            meta_path = self.captures_dir / f"{capture_id}_meta.json"

            try:
                result = self.pipeline.scan_napkin(
                    image_bgr,
                    padding_mm=padding_mm,
                    fold_divisor=fold_divisor,
                )
            except VisionError:
                cal = self.pipeline.calibration
                if cal is None:
                    raise
                px_per_mm = float(self.pipeline.px_per_mm)
                rectified, origin_x_mm, origin_y_mm = rectify_board(
                    image_bgr,
                    cal,
                    px_per_mm=px_per_mm,
                    margin_mm=self.pipeline.margin_mm,
                )
                mat_img, _rx0, _ry0 = self._slice_mat_image(
                    rectified, origin_x_mm, origin_y_mm, px_per_mm
                )
                mat_h, mat_w = mat_img.shape[:2]
                quad_norm = [list(pt) for pt in _FALLBACK_QUAD_NORM]
                quad_px = np.array(
                    [[pt[0] * mat_w, pt[1] * mat_h] for pt in quad_norm],
                    dtype=np.float32,
                )
                out_w = max(16, int(round(mat_w * 0.70)))
                out_h = max(16, int(round(mat_h * 0.70)))
                dst = np.array(
                    [
                        [0.0, 0.0],
                        [out_w - 1.0, 0.0],
                        [out_w - 1.0, out_h - 1.0],
                        [0.0, out_h - 1.0],
                    ],
                    dtype=np.float32,
                )
                cropped_image = cv2.warpPerspective(
                    mat_img,
                    cv2.getPerspectiveTransform(quad_px, dst),
                    (out_w, out_h),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                unfolded_w_mm = out_w / px_per_mm
                unfolded_h_mm = out_h / px_per_mm
                folded_w_mm = unfolded_w_mm / fold_divisor
                folded_h_mm = unfolded_h_mm / fold_divisor
                shape = NapkinShape.RECTANGULAR
                suggested = classify_size_category(folded_w_mm, folded_h_mm, shape)
                notes = [
                    "Automatikus körvonal nem található — húzd a 4 sarokpontot a szalvéta sarkaira."
                ]

                cv2.imwrite(
                    str(cropped_path),
                    cropped_image,
                    [cv2.IMWRITE_JPEG_QUALITY, PHOTO_JPEG_QUALITY],
                )
                cv2.imwrite(str(mat_path), mat_img, [cv2.IMWRITE_JPEG_QUALITY, 92])

                raw_url: str | None = None
                if save_raw:
                    raw_path = self.captures_dir / f"{capture_id}_raw.jpg"
                    cv2.imwrite(
                        str(raw_path),
                        image_bgr,
                        [cv2.IMWRITE_JPEG_QUALITY, PHOTO_JPEG_QUALITY],
                    )
                    raw_url = f"/captures/{capture_id}/raw"

                meta = {
                    "capture_id": capture_id,
                    "mat_width": mat_w,
                    "mat_height": mat_h,
                    "px_per_mm": px_per_mm,
                    "fold_divisor": float(fold_divisor),
                    "shape": shape.value,
                    "angle_deg": 0.0,
                    "rectangularity": 0.0,
                    "circularity": 0.0,
                    "solidity": 0.0,
                    "confidence": 0.0,
                    "notes": notes,
                    "quad_norm": quad_norm,
                    "rotation_deg": 0,
                    "has_raw": save_raw,
                }
                meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
                cls_data = self.classify_image(cropped_image, shape=shape.value)
                self._record_calibration_scan()
                self._prune_old_captures()

                return CaptureResponse(
                    capture_id=capture_id,
                    shape=shape.value,
                    suggested_size_category=suggested.value,
                    unfolded_width_mm=round(unfolded_w_mm, 2),
                    unfolded_height_mm=round(unfolded_h_mm, 2),
                    folded_width_cm=round(folded_w_mm / 10.0, 2),
                    folded_height_cm=round(folded_h_mm / 10.0, 2),
                    angle_deg=0.0,
                    rectangularity=0.0,
                    circularity=0.0,
                    solidity=0.0,
                    confidence=0.0,
                    notes=notes,
                    cropped_url=f"/captures/{capture_id}/cropped",
                    mat_url=f"/captures/{capture_id}/mat",
                    overlay_url=f"/captures/{capture_id}/overlay",
                    raw_url=raw_url,
                    quad_norm=quad_norm,
                    rotation_deg=0,
                    classification=cls_data,
                )

            # Slice the rectified board to the detected mat ROI for interactive corner editing.
            mat_img, rx0, ry0 = self._slice_mat_image(
                result.rectified_board,
                result.origin_x_mm,
                result.origin_y_mm,
                result.px_per_mm,
            )

            mat_h, mat_w = mat_img.shape[:2]
            expanded_quad = expand_quad(result.detection.quad_px, max(0.0, float(padding_mm)) * result.px_per_mm)
            quad_norm = []
            for pt in expanded_quad:
                u = float(np.clip((float(pt[0]) - rx0) / max(mat_w, 1), 0.0, 1.0))
                v = float(np.clip((float(pt[1]) - ry0) / max(mat_h, 1), 0.0, 1.0))
                quad_norm.append([round(u, 6), round(v, 6)])

            cv2.imwrite(
                str(cropped_path),
                result.cropped_image,
                [cv2.IMWRITE_JPEG_QUALITY, PHOTO_JPEG_QUALITY],
            )
            cv2.imwrite(
                str(mat_path),
                mat_img,
                [cv2.IMWRITE_JPEG_QUALITY, 92],
            )

            raw_url = None
            if save_raw:
                raw_path = self.captures_dir / f"{capture_id}_raw.jpg"
                cv2.imwrite(
                    str(raw_path),
                    image_bgr,
                    [cv2.IMWRITE_JPEG_QUALITY, PHOTO_JPEG_QUALITY],
                )
                raw_url = f"/captures/{capture_id}/raw"

            det = result.detection
            meta = {
                "capture_id": capture_id,
                "mat_width": mat_w,
                "mat_height": mat_h,
                "px_per_mm": float(result.px_per_mm),
                "fold_divisor": float(fold_divisor),
                "shape": det.shape.value,
                "angle_deg": float(det.angle_deg),
                "rectangularity": float(det.rectangularity),
                "circularity": float(det.circularity),
                "solidity": float(det.solidity),
                "confidence": float(det.confidence),
                "notes": list(det.notes),
                "quad_norm": quad_norm,
                "rotation_deg": 0,
                "has_raw": save_raw,
            }
            meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            cls_data = self.classify_image(result.cropped_image, shape=det.shape.value)
            self._record_calibration_scan()
            self._prune_old_captures()

            return CaptureResponse(
                capture_id=capture_id,
                shape=det.shape.value,
                suggested_size_category=det.suggested_size_category.value,
                unfolded_width_mm=round(det.unfolded_width_mm, 2),
                unfolded_height_mm=round(det.unfolded_height_mm, 2),
                folded_width_cm=round(det.folded_width_mm / 10.0, 2),
                folded_height_cm=round(det.folded_height_mm / 10.0, 2),
                angle_deg=round(det.angle_deg, 2),
                rectangularity=round(det.rectangularity, 4),
                circularity=round(det.circularity, 4),
                solidity=round(det.solidity, 4),
                confidence=round(det.confidence, 4),
                notes=list(det.notes),
                cropped_url=f"/captures/{capture_id}/cropped",
                mat_url=f"/captures/{capture_id}/mat",
                overlay_url=f"/captures/{capture_id}/overlay",
                raw_url=raw_url,
                quad_norm=quad_norm,
                rotation_deg=0,
                classification=cls_data,
            )

    def classify_image(
        self,
        image_bgr: np.ndarray,
        shape: str = "szögletes",
    ) -> ClassificationSchema:
        result = self.classifier.classify(image_bgr, shape=shape)
        return ClassificationSchema.model_validate(result.to_dict(include_embedding=True))

    def scan_from_camera(
        self,
        padding_mm: float = 2.0,
        fold_divisor: float = DEFAULT_FOLD_DIVISOR,
        save_raw: bool = False,
    ) -> CaptureResponse:
        frame = self._capture_high_res_frame()
        return self.scan_from_image(
            frame,
            padding_mm=padding_mm,
            fold_divisor=fold_divisor,
            save_raw=save_raw,
        )

    def get_capture_image_path(self, capture_id: str, variant: str) -> Path:
        if variant not in {"cropped", "mat", "overlay", "raw"}:
            raise VisionError(f"Érvénytelen képtípus: {variant!r}")
        if "/" in capture_id or "\\" in capture_id or ".." in capture_id:
            raise VisionError("Érvénytelen capture azonosító.")
        path = self.captures_dir / f"{capture_id}_{variant}.jpg"
        if not path.is_file() and variant == "overlay":
            # Overlay is no longer eagerly generated on capture to reduce Pi 400 CPU/SD load.
            fallback = self.captures_dir / f"{capture_id}_mat.jpg"
            if fallback.is_file():
                return fallback
        if not path.is_file():
            raise FileNotFoundError(f"A kért kép nem található: {capture_id}/{variant}")
        return path

    def delete_capture(self, capture_id: str) -> bool:
        if "/" in capture_id or "\\" in capture_id or ".." in capture_id:
            raise VisionError("Érvénytelen capture azonosító.")
        removed = False
        with self._state_lock:
            for suffix in ("_cropped.jpg", "_mat.jpg", "_overlay.jpg", "_raw.jpg", "_meta.json"):
                target = self.captures_dir / f"{capture_id}{suffix}"
                if target.is_file():
                    try:
                        target.unlink()
                        removed = True
                    except OSError:
                        pass
        return removed

    def _prune_old_captures(self, max_keep: int = 12) -> None:
        meta_files = sorted(
            self.captures_dir.glob("*_meta.json"),
            key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
            reverse=True,
        )
        for stale in meta_files[max_keep:]:
            cid = stale.name[: -len("_meta.json")]
            self.delete_capture(cid)

    def recrop_capture(
        self,
        capture_id: str,
        quad_norm: list[list[float]],
        rotation_deg: int = 0,
        fold_divisor: float = DEFAULT_FOLD_DIVISOR,
    ) -> CaptureResponse:
        with self._state_lock:
            mat_path = self.get_capture_image_path(capture_id, "mat")
            meta_path = self.captures_dir / f"{capture_id}_meta.json"
            if not meta_path.is_file():
                raise FileNotFoundError(f"A metaadat nem található: {capture_id}")
            if len(quad_norm) != 4 or any(len(pt) != 2 for pt in quad_norm):
                raise VisionError("Pontosan 4 darab [x, y] sarokpont szükséges.")

            rot = rotation_deg % 360
            if rot not in {0, 90, 180, 270}:
                raise VisionError("A forgatás csak 0, 90, 180 vagy 270 fok lehet.")

            mat_img = cv2.imread(str(mat_path), cv2.IMREAD_COLOR)
            if mat_img is None:
                raise VisionError("Nem sikerült beolvasni a filc képet.")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

            mat_h, mat_w = mat_img.shape[:2]
            px_per_mm = float(meta["px_per_mm"])
            clamped_norm: list[list[float]] = [
                [float(np.clip(p[0], 0.0, 1.0)), float(np.clip(p[1], 0.0, 1.0))]
                for p in quad_norm
            ]
            quad_px = np.array(
                [[p[0] * mat_w, p[1] * mat_h] for p in clamped_norm],
                dtype=np.float32,
            )
            ordered_px = order_quad_points(quad_px)
            ordered_norm = [
                [round(float(p[0] / max(mat_w, 1)), 6), round(float(p[1] / max(mat_h, 1)), 6)]
                for p in ordered_px
            ]

            w_top = float(np.linalg.norm(ordered_px[1] - ordered_px[0]))
            w_bot = float(np.linalg.norm(ordered_px[2] - ordered_px[3]))
            h_left = float(np.linalg.norm(ordered_px[3] - ordered_px[0]))
            h_right = float(np.linalg.norm(ordered_px[2] - ordered_px[1]))
            out_w = max(16, int(round(0.5 * (w_top + w_bot))))
            out_h = max(16, int(round(0.5 * (h_left + h_right))))

            dst = np.array(
                [[0.0, 0.0], [out_w - 1.0, 0.0], [out_w - 1.0, out_h - 1.0], [0.0, out_h - 1.0]],
                dtype=np.float32,
            )
            transform = cv2.getPerspectiveTransform(ordered_px, dst)
            warped = cv2.warpPerspective(
                mat_img,
                transform,
                (out_w, out_h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
            if rot == 90:
                warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
            elif rot == 180:
                warped = cv2.rotate(warped, cv2.ROTATE_180)
            elif rot == 270:
                warped = cv2.rotate(warped, cv2.ROTATE_90_COUNTERCLOCKWISE)

            cropped_path = self.captures_dir / f"{capture_id}_cropped.jpg"
            cv2.imwrite(
                str(cropped_path),
                warped,
                [cv2.IMWRITE_JPEG_QUALITY, PHOTO_JPEG_QUALITY],
            )

            unfolded_w_mm = out_w / px_per_mm
            unfolded_h_mm = out_h / px_per_mm
            if rot in {90, 270}:
                unfolded_w_mm, unfolded_h_mm = unfolded_h_mm, unfolded_w_mm

            folded_w_mm = unfolded_w_mm / fold_divisor
            folded_h_mm = unfolded_h_mm / fold_divisor
            shape = NapkinShape(str(meta.get("shape", NapkinShape.RECTANGULAR.value)))
            suggested = classify_size_category(folded_w_mm, folded_h_mm, shape)

            meta["quad_norm"] = ordered_norm
            meta["rotation_deg"] = rot
            meta["fold_divisor"] = float(fold_divisor)
            meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

            raw_url = f"/captures/{capture_id}/raw" if meta.get("has_raw") else None
            cls_data = self.classify_image(warped, shape=shape.value)
            return CaptureResponse(
                capture_id=capture_id,
                shape=shape.value,
                suggested_size_category=suggested.value,
                unfolded_width_mm=round(unfolded_w_mm, 2),
                unfolded_height_mm=round(unfolded_h_mm, 2),
                folded_width_cm=round(folded_w_mm / 10.0, 2),
                folded_height_cm=round(folded_h_mm / 10.0, 2),
                angle_deg=round(float(meta.get("angle_deg", 0.0)), 2),
                rectangularity=round(float(meta.get("rectangularity", 0.0)), 4),
                circularity=round(float(meta.get("circularity", 0.0)), 4),
                solidity=round(float(meta.get("solidity", 0.0)), 4),
                confidence=round(float(meta.get("confidence", 1.0)), 4),
                notes=list(meta.get("notes", [])),
                cropped_url=f"/captures/{capture_id}/cropped",
                mat_url=f"/captures/{capture_id}/mat",
                overlay_url=f"/captures/{capture_id}/overlay",
                raw_url=raw_url,
                quad_norm=ordered_norm,
                rotation_deg=rot,
                classification=cls_data,
            )

    def rotate_capture(self, capture_id: str, clockwise: bool = True) -> RotateResponse:
        with self._state_lock:
            path = self.get_capture_image_path(capture_id, "cropped")
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise VisionError("Nem sikerült beolvasni a forgatandó képet.")
            rotated = rotate_90(image, clockwise=clockwise)
            cv2.imwrite(
                str(path),
                rotated,
                [cv2.IMWRITE_JPEG_QUALITY, PHOTO_JPEG_QUALITY],
            )
            meta_path = self.captures_dir / f"{capture_id}_meta.json"
            if meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                delta = 90 if clockwise else -90
                meta["rotation_deg"] = (int(meta.get("rotation_deg", 0)) + delta) % 360
                meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

            h, w = rotated.shape[:2]
            return RotateResponse(
                capture_id=capture_id,
                width=w,
                height=h,
                cropped_url=f"/captures/{capture_id}/cropped",
            )
