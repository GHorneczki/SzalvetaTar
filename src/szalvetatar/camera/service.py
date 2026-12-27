from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys
import time

import cv2
import numpy as np


class CameraError(RuntimeError):
    """Kamera-kezelés közben fellépő hiba."""


class CameraService:
    _FALLBACK_4_3_RESOLUTIONS: tuple[tuple[int, int], ...] = (
        (640, 480),
        (1280, 960),
        (1600, 1200),
    )

    def __init__(self) -> None:
        self._capture: cv2.VideoCapture | None = None
        self._camera_index: int | None = None
        self._last_frame: np.ndarray | None = None
        self._exposure_auto: bool = True
        self._locked_exposure: float | None = None
        self._locked_gain: float | None = None

    @staticmethod
    def _is_approx_4_3(width: int, height: int) -> bool:
        if width <= 0 or height <= 0:
            return False
        return abs((width / float(height)) - (4.0 / 3.0)) < 0.05

    @staticmethod
    def _open_capture_device(
        camera_index: int,
        open_params: list[int],
    ) -> cv2.VideoCapture | None:
        if sys.platform == "win32":
            attempts: list[tuple[int, list[int] | None]] = [
                (cv2.CAP_DSHOW, open_params),
                (cv2.CAP_DSHOW, None),
                (cv2.CAP_MSMF, None),
                (cv2.CAP_ANY, None),
            ]
        else:
            attempts = [
                (cv2.CAP_ANY, open_params),
                (cv2.CAP_ANY, None),
            ]

        for backend, params in attempts:
            try:
                cap = (
                    cv2.VideoCapture(camera_index, backend, params)
                    if params is not None
                    else cv2.VideoCapture(camera_index, backend)
                )
            except Exception:
                continue
            if cap.isOpened():
                return cap
            cap.release()
        return None

    def open(
        self,
        camera_index: int,
        width: int,
        height: int,
        fps: int | None = None,
    ) -> None:
        """
        Kamera megnyitása adott felbontással.
        """

        self.close()

        mjpg = int(cv2.VideoWriter_fourcc(*"MJPG"))
        open_params: list[int] = [
            cv2.CAP_PROP_FOURCC, mjpg,
            cv2.CAP_PROP_FRAME_WIDTH, int(width),
            cv2.CAP_PROP_FRAME_HEIGHT, int(height),
            cv2.CAP_PROP_BUFFERSIZE, 1,
        ]
        if fps is not None:
            open_params.extend([cv2.CAP_PROP_FPS, int(fps)])

        capture = self._open_capture_device(camera_index, open_params)
        if capture is None:
            raise CameraError(
                f"Nem sikerült megnyitni a(z) {camera_index}. kamerát. "
                "Ellenőrizd, hogy csatlakoztatva van-e, nem foglalja-e másik folyamat "
                "(pl. egy korábbi python.exe), és szükség esetén húzd ki majd dugd vissza az USB kábelt."
            )

        self._capture = capture
        self._camera_index = camera_index
        self._exposure_auto = True
        self._locked_exposure = None
        self._locked_gain = None
        # Explicitly restore hardware auto-exposure and auto-white-balance on open
        # because USB UVC cameras keep manual register values in RAM across restarts.
        self.set_auto_exposure(True)

        actual_w, actual_h = self.get_resolution()
        actual_fourcc = self.get_fourcc().upper()
        if (actual_w, actual_h) != (int(width), int(height)) or actual_fourcc not in {"MJPG", ""}:
            actual_w, actual_h = self.set_resolution(width, height, fps=fps)

        # Ensure a 4:3 request does not silently snap to a vertically cropped 16:9 mode.
        if self._is_approx_4_3(width, height) and not self._is_approx_4_3(actual_w, actual_h):
            for fb_w, fb_h in self._FALLBACK_4_3_RESOLUTIONS:
                if fb_w == width and fb_h == height:
                    continue
                cand_w, cand_h = self.set_resolution(fb_w, fb_h, fps=fps)
                if self._is_approx_4_3(cand_w, cand_h):
                    break

        # Néhány frame eldobása indulás után.
        self.flush_frames(3, delay=0.0)

    @property
    def is_open(self) -> bool:
        return self._capture is not None and self._capture.isOpened()

    @property
    def camera_index(self) -> int | None:
        return self._camera_index

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()

        self._capture = None
        self._camera_index = None
        self._last_frame = None
        self._exposure_auto = True
        self._locked_exposure = None
        self._locked_gain = None

    @property
    def exposure_auto(self) -> bool:
        return self._exposure_auto

    @property
    def exposure_value(self) -> float | None:
        if not self._exposure_auto and self._locked_exposure is not None:
            return self._locked_exposure
        if not self.is_open or self._capture is None:
            return None
        try:
            val = float(self._capture.get(cv2.CAP_PROP_EXPOSURE))
            return val if np.isfinite(val) else None
        except Exception:
            return None

    def _reapply_exposure_if_locked(self) -> None:
        if (
            not self.is_open
            or self._capture is None
            or self._exposure_auto
            or self._locked_exposure is None
        ):
            return
        if sys.platform == "win32":
            if not self._capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.0):
                self._capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        else:
            self._capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1.0)
        self._capture.set(cv2.CAP_PROP_EXPOSURE, float(self._locked_exposure))
        if self._locked_gain is not None:
            self._capture.set(cv2.CAP_PROP_GAIN, float(self._locked_gain))
        self._capture.set(cv2.CAP_PROP_AUTO_WB, 0.0)

    def set_auto_exposure(self, enabled: bool = True) -> None:
        """Automatikus expozíció ki- vagy bekapcsolása (Windows DirectShow és Linux V4L2)."""
        if not self.is_open or self._capture is None:
            return
        if enabled:
            self._exposure_auto = True
            self._locked_exposure = None
            self._locked_gain = None
            if sys.platform == "win32":
                if not self._capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1.0):
                    self._capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
            else:
                self._capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3.0)
            self._capture.set(cv2.CAP_PROP_AUTO_WB, 1.0)
        else:
            self.lock_exposure()

    def lock_exposure(self, explicit_value: float | None = None) -> float | None:
        """Expozíció és fehéregyensúly rögzítése (pl. fehér ChArUco lap alatt)."""
        if not self.is_open or self._capture is None:
            return None
        cur_exp = float(self._capture.get(cv2.CAP_PROP_EXPOSURE))
        cur_gain = float(self._capture.get(cv2.CAP_PROP_GAIN))

        if sys.platform == "win32":
            if explicit_value is not None:
                target = float(np.clip(explicit_value, -13.0, -2.0))
            elif -13.0 <= cur_exp <= -3.0:
                target = float(round(cur_exp))
            else:
                target = -6.0
            if not self._capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.0):
                self._capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            self._capture.set(cv2.CAP_PROP_EXPOSURE, target)
        else:
            if explicit_value is not None:
                target = float(np.clip(explicit_value, 10.0, 1000.0))
            elif 10.0 <= cur_exp <= 600.0:
                target = float(round(cur_exp))
            else:
                target = 160.0
            self._capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1.0)
            self._capture.set(cv2.CAP_PROP_EXPOSURE, target)

        if explicit_value is None and 0.0 <= cur_gain <= 255.0:
            self._locked_gain = cur_gain
            self._capture.set(cv2.CAP_PROP_GAIN, cur_gain)
        elif explicit_value is None:
            self._locked_gain = None
        self._capture.set(cv2.CAP_PROP_AUTO_WB, 0.0)

        self._exposure_auto = False
        self._locked_exposure = target
        return target

    def adjust_exposure(self, step: int) -> float | None:
        """Manuális expozíció finomállítása relatív lépésekkel (-/+)."""
        if not self.is_open or self._capture is None:
            return None
        if self._exposure_auto or self._locked_exposure is None:
            self.lock_exposure()
        if sys.platform == "win32":
            base = self._locked_exposure if self._locked_exposure is not None else -6.0
            next_val = float(np.clip(base + float(step), -12.0, -2.0))
        else:
            base = self._locked_exposure if self._locked_exposure is not None else 160.0
            next_val = float(np.clip(base + float(step) * 40.0, 10.0, 1000.0))
        return self.lock_exposure(next_val)

    def grab_frame(self) -> bool:
        if not self.is_open or self._capture is None:
            return False
        return bool(self._capture.grab())

    def retrieve_frame(self) -> np.ndarray | None:
        if not self.is_open or self._capture is None:
            return None
        ok, frame = self._capture.retrieve()
        if not ok or frame is None:
            return None
        return frame

    def read_frame(self) -> np.ndarray | None:
        if not self.is_open or self._capture is None:
            return None

        ok, frame = self._capture.read()

        if not ok or frame is None:
            return None

        return frame

    def set_resolution(
        self,
        width: int,
        height: int,
        fps: int | None = None,
    ) -> tuple[int, int]:
        """
        Felbontás beállítása.
        A visszatérési érték a kamera által ténylegesen elfogadott
        felbontás.
        """

        if not self.is_open or self._capture is None:
            raise CameraError("A kamera nincs megnyitva.")

        cur_w, cur_h = self.get_resolution()
        cur_fourcc = self.get_fourcc().upper()
        if (cur_w, cur_h) == (int(width), int(height)) and cur_fourcc in {"MJPG", ""}:
            return cur_w, cur_h

        mjpg = int(cv2.VideoWriter_fourcc(*"MJPG"))
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        # Set MJPG once after height so 3264x2448 is guaranteed to use compressed MJPG
        # on CAP_DSHOW rather than slow uncompressed YUY2.
        self._capture.set(cv2.CAP_PROP_FOURCC, mjpg)
        if fps is not None and self.get_fps() < 15.0:
            self._capture.set(cv2.CAP_PROP_FPS, int(fps))
        self._capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._reapply_exposure_if_locked()

        actual_width = int(
            self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )
        actual_height = int(
            self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        return actual_width, actual_height

    def get_fourcc(self) -> str:
        if not self.is_open or self._capture is None:
            return ""
        code = int(self._capture.get(cv2.CAP_PROP_FOURCC))
        if code == 0:
            return ""
        chars = [chr((code >> (8 * i)) & 0xFF) for i in range(4)]
        text = "".join(chars)
        return text if text.isprintable() else ""

    def get_resolution(self) -> tuple[int, int]:
        if not self.is_open or self._capture is None:
            return 0, 0

        width = int(
            self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )
        height = int(
            self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        return width, height

    def get_fps(self) -> float:
        if not self.is_open or self._capture is None:
            return 0.0

        return float(
            self._capture.get(cv2.CAP_PROP_FPS)
        )

    def flush_frames(
        self,
        count: int = 5,
        delay: float = 0.0,
    ) -> None:
        """
        Néhány frame eldobása.

        Felbontásváltás után időt adunk a kamerának,
        hogy stabilizálja az exposure/focus beállításokat.
        """

        if not self.is_open or self._capture is None:
            return

        for _ in range(count):
            self._capture.grab()

            if delay > 0:
                time.sleep(delay)

    def capture_high_resolution(
        self,
        width: int,
        height: int,
        stabilization_frames: int = 4,
    ) -> np.ndarray:
        """
        Nagyfelbontású kép készítése.

        A hívó felelőssége, hogy utána visszaállítsa
        a preview felbontást.
        """

        if not self.is_open or self._capture is None:
            raise CameraError("A kamera nincs megnyitva.")

        actual_width, actual_height = self.set_resolution(
            width,
            height,
        )

        if (
            actual_width != width
            or actual_height != height
        ):
            raise CameraError(
                "A kamera nem fogadta el a kért "
                f"{width} × {height} felbontást.\n"
                f"Tényleges felbontás: "
                f"{actual_width} × {actual_height}"
            )

        frames_to_flush = max(2, int(stabilization_frames))
        self.flush_frames(
            count=frames_to_flush,
            delay=0.0,
        )

        frame: np.ndarray | None = None
        for _ in range(3):
            ok, candidate = self._capture.read()
            if ok and candidate is not None:
                frame = candidate
                break

        if frame is None and self._camera_index is not None:
            cam_idx = self._camera_index
            mjpg = int(cv2.VideoWriter_fourcc(*"MJPG"))
            open_params: list[int] = [
                cv2.CAP_PROP_FOURCC, mjpg,
                cv2.CAP_PROP_FRAME_WIDTH, int(width),
                cv2.CAP_PROP_FRAME_HEIGHT, int(height),
                cv2.CAP_PROP_BUFFERSIZE, 1,
            ]
            try:
                self._capture.release()
            except Exception:
                pass
            self._capture = None
            reopened = self._open_capture_device(cam_idx, open_params)
            if reopened is not None:
                self._capture = reopened
                self.set_resolution(width, height)
                self.flush_frames(count=3, delay=0.0)
                ok, candidate = self._capture.read()
                if ok and candidate is not None:
                    frame = candidate

        if frame is None:
            raise CameraError(
                "Nem sikerült nagyfelbontású képet készíteni."
            )

        return frame

    @staticmethod
    def save_image(
        image: np.ndarray,
        output_directory: str | Path,
        jpeg_quality: int = 95,
    ) -> Path:
        output_directory = Path(output_directory)
        output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        output_path = (
            output_directory
            / f"capture_{timestamp}.jpg"
        )

        parameters = [
            cv2.IMWRITE_JPEG_QUALITY,
            int(jpeg_quality),
        ]

        success = cv2.imwrite(
            str(output_path),
            image,
            parameters,
        )

        if not success:
            raise CameraError(
                f"Nem sikerült elmenteni a képet:\n"
                f"{output_path}"
            )

        return output_path