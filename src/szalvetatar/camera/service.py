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

    @staticmethod
    def _is_approx_4_3(width: int, height: int) -> bool:
        if width <= 0 or height <= 0:
            return False
        return abs((width / float(height)) - (4.0 / 3.0)) < 0.05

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

        capture: cv2.VideoCapture
        if sys.platform == "win32":
            capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW, open_params)
            if not capture.isOpened():
                capture.release()
                capture = cv2.VideoCapture(camera_index, cv2.CAP_ANY, open_params)
        else:
            capture = cv2.VideoCapture(camera_index, cv2.CAP_ANY, open_params)

        if not capture.isOpened():
            raise CameraError(
                f"Nem sikerült megnyitni a(z) {camera_index}. kamerát."
            )

        self._capture = capture
        self._camera_index = camera_index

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

        mjpg = int(cv2.VideoWriter_fourcc(*"MJPG"))
        self._capture.set(cv2.CAP_PROP_FOURCC, mjpg)
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        # Re-apply MJPG after resolution change because CAP_DSHOW restarts the
        # device and can silently revert the media subtype back to YUY2.
        self._capture.set(cv2.CAP_PROP_FOURCC, mjpg)
        if fps is not None:
            self._capture.set(cv2.CAP_PROP_FPS, int(fps))
        self._capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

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
        stabilization_frames: int = 8,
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

        self.flush_frames(
            count=stabilization_frames,
            delay=0.05,
        )

        ok, frame = self._capture.read()

        if not ok or frame is None:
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