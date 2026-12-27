from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
import threading
import time
import uuid

import cv2
import numpy as np

from szalvetatar.agent.schemas import (
    CalibrationResponse,
    CaptureResponse,
    HealthResponse,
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
    PHOTO_HEIGHT,
    PHOTO_JPEG_QUALITY,
    PHOTO_STABILIZATION_FRAMES,
    PHOTO_WIDTH,
    PREVIEW_FPS,
    PREVIEW_HEIGHT,
    PREVIEW_WIDTH,
)
from szalvetatar.models.vision import SessionCalibration
from szalvetatar.vision import VisionError, VisionPipeline, rotate_90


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
        self.state_dir = Path(state_dir)
        self.captures_dir = self.state_dir / "captures"
        self.stream_jpeg_quality = int(stream_jpeg_quality)
        self.stream_max_width = int(stream_max_width)
        self.stream_fps = max(1, int(stream_fps))

        self._lock = threading.RLock()
        self._frame_cond = threading.Condition()
        self._latest_jpeg: bytes | None = None
        self._frame_seq = 0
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

    def health(self) -> HealthResponse:
        with self._lock:
            is_open = self.camera.is_open
            resolution = self.camera.get_resolution() if is_open else (0, 0)
            fps = self.camera.get_fps() if is_open else 0.0
            return HealthResponse(
                status="ok",
                camera_open=is_open,
                camera_index=self.camera.camera_index,
                preview_resolution=resolution,
                fps=fps,
                fourcc=getattr(self.camera, "get_fourcc", lambda: "")() if is_open else "",
                stream_fps=round(self._measured_stream_fps, 1),
                calibrated=self.pipeline.calibration is not None,
                has_empty_mat_reference=self.pipeline.empty_mat_rectified is not None,
            )

    def open_camera(
        self,
        camera_index: int = DEFAULT_CAMERA_INDEX,
        width: int = PREVIEW_WIDTH,
        height: int = PREVIEW_HEIGHT,
        fps: int | None = PREVIEW_FPS,
    ) -> HealthResponse:
        self.close_camera()
        with self._lock:
            self._preview_width = width
            self._preview_height = height
            self._preview_fps = fps
            self.camera.open(
                camera_index=camera_index,
                width=width,
                height=height,
                fps=fps,
            )
            self._preview_stop.clear()
            self._preview_paused.clear()
            self._preview_thread = threading.Thread(
                target=self._preview_loop,
                name="szalvetatar-preview",
                daemon=True,
            )
            self._preview_thread.start()
        return self.health()

    def close_camera(self) -> HealthResponse:
        self._preview_stop.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        thread = self._preview_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        with self._lock:
            self._preview_thread = None
            self.camera.close()
            self._latest_jpeg = None
            self._measured_stream_fps = 0.0
        return self.health()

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

            # Continuously drain hardware frames without sleeping so DirectShow/V4L2
            # FIFO buffers never accumulate stale frames (zero-lag preview).
            t0 = time.monotonic()
            frame: np.ndarray | None = None
            with self._lock:
                if not self.camera.is_open:
                    break
                if use_grab_retrieve:
                    grabbed = self.camera.grab_frame()
                    now = time.monotonic()
                    if grabbed and (now - last_encode_time) >= encode_interval:
                        frame = self.camera.retrieve_frame()
                else:
                    frame = self.camera.read_frame()
                    now = time.monotonic()

            grab_dt = time.monotonic() - t0

            if frame is not None:
                # Resize and JPEG-encode outside self._lock so camera controls stay responsive.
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
                        self._latest_jpeg = encoded.tobytes()
                        self._frame_seq += 1
                        self._frame_cond.notify_all()

            # Guard against busy-spinning when driven by a non-blocking in-memory test stub.
            if grab_dt < 0.002:
                time.sleep(0.005)

    def iter_mjpeg_frames(self, timeout_s: float = 5.0) -> Iterator[bytes]:
        """Yield multipart/x-mixed-replace JPEG frames formatted for immediate browser flush."""
        last_seq = -1
        sent_first = False
        while not self._preview_stop.is_set() and self.camera.is_open:
            with self._frame_cond:
                if self._latest_jpeg is not None and self._frame_seq != last_seq:
                    payload = self._latest_jpeg
                    last_seq = self._frame_seq
                else:
                    self._frame_cond.wait(timeout=timeout_s)
                    if self._preview_stop.is_set() or not self.camera.is_open:
                        break
                    if self._latest_jpeg is None or self._frame_seq == last_seq:
                        continue
                    payload = self._latest_jpeg
                    last_seq = self._frame_seq

            # End every part with the next boundary so Chromium displays each frame immediately
            # instead of holding it back until the following frame arrives.
            prefix = b"--frame\r\n" if not sent_first else b""
            sent_first = True
            yield (
                prefix
                + b"Content-Type: image/jpeg\r\n"
                + f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii")
                + payload
                + b"\r\n--frame\r\n"
            )

    def _capture_high_res_frame(self) -> np.ndarray:
        self._preview_paused.set()
        try:
            with self._lock:
                if not self.camera.is_open:
                    raise CameraError("A kamera nincs megnyitva.")
                try:
                    return self.camera.capture_high_resolution(
                        width=PHOTO_WIDTH,
                        height=PHOTO_HEIGHT,
                        stabilization_frames=PHOTO_STABILIZATION_FRAMES,
                    )
                finally:
                    if self.camera.is_open:
                        try:
                            self.camera.set_resolution(
                                self._preview_width,
                                self._preview_height,
                                fps=self._preview_fps,
                            )
                            self.camera.flush_frames(count=4, delay=0.0)
                        except CameraError:
                            pass
        finally:
            self._preview_paused.clear()

    def calibrate_from_image(self, image_bgr: np.ndarray) -> CalibrationResponse:
        with self._lock:
            cal = self.pipeline.calibrate_from_charuco(image_bgr)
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
        frame = self._capture_high_res_frame()
        return self.calibrate_from_image(frame)

    def set_empty_mat_from_image(self, image_bgr: np.ndarray) -> ReferenceResponse:
        with self._lock:
            roi = self.pipeline.set_empty_mat_reference(image_bgr)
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

    def scan_from_image(
        self,
        image_bgr: np.ndarray,
        padding_mm: float = 2.0,
        fold_divisor: float = DEFAULT_FOLD_DIVISOR,
        save_raw: bool = True,
    ) -> CaptureResponse:
        with self._lock:
            result = self.pipeline.scan_napkin(
                image_bgr,
                padding_mm=padding_mm,
                fold_divisor=fold_divisor,
            )
            overlay = self.pipeline.render_debug_overlay(result)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            capture_id = f"{timestamp}_{uuid.uuid4().hex[:6]}"

            cropped_path = self.captures_dir / f"{capture_id}_cropped.jpg"
            overlay_path = self.captures_dir / f"{capture_id}_overlay.jpg"
            cv2.imwrite(
                str(cropped_path),
                result.cropped_image,
                [cv2.IMWRITE_JPEG_QUALITY, PHOTO_JPEG_QUALITY],
            )
            cv2.imwrite(
                str(overlay_path),
                overlay,
                [cv2.IMWRITE_JPEG_QUALITY, 90],
            )

            raw_url: str | None = None
            if save_raw:
                raw_path = self.captures_dir / f"{capture_id}_raw.jpg"
                cv2.imwrite(
                    str(raw_path),
                    image_bgr,
                    [cv2.IMWRITE_JPEG_QUALITY, PHOTO_JPEG_QUALITY],
                )
                raw_url = f"/captures/{capture_id}/raw"

            det = result.detection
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
                overlay_url=f"/captures/{capture_id}/overlay",
                raw_url=raw_url,
            )

    def scan_from_camera(
        self,
        padding_mm: float = 2.0,
        fold_divisor: float = DEFAULT_FOLD_DIVISOR,
        save_raw: bool = True,
    ) -> CaptureResponse:
        frame = self._capture_high_res_frame()
        return self.scan_from_image(
            frame,
            padding_mm=padding_mm,
            fold_divisor=fold_divisor,
            save_raw=save_raw,
        )

    def get_capture_image_path(self, capture_id: str, variant: str) -> Path:
        if variant not in {"cropped", "overlay", "raw"}:
            raise VisionError(f"Érvénytelen képtípus: {variant!r}")
        if "/" in capture_id or "\\" in capture_id or ".." in capture_id:
            raise VisionError("Érvénytelen capture azonosító.")
        path = self.captures_dir / f"{capture_id}_{variant}.jpg"
        if not path.is_file():
            raise FileNotFoundError(f"A kért kép nem található: {capture_id}/{variant}")
        return path

    def rotate_capture(self, capture_id: str, clockwise: bool = True) -> RotateResponse:
        with self._lock:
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
            h, w = rotated.shape[:2]
            return RotateResponse(
                capture_id=capture_id,
                width=w,
                height=h,
                cropped_url=f"/captures/{capture_id}/cropped",
            )
