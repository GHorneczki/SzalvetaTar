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
from fastapi.testclient import TestClient
import numpy as np

from szalvetatar.agent import AgentManager, create_app
from szalvetatar.camera.service import CameraError

DATA_DIR = REPO_ROOT / "tests" / "data"


class FakeCameraService:
    """In-memory camera stub backed by real test photos for deterministic API tests."""

    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = frames
        self._idx = 0
        self._open = False
        self._camera_index: int | None = None
        self._width = 1600
        self._height = 1200
        self._fps = 30.0

    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def camera_index(self) -> int | None:
        return self._camera_index

    def open(
        self,
        camera_index: int,
        width: int,
        height: int,
        fps: int | None = None,
    ) -> None:
        self._open = True
        self._camera_index = camera_index
        self._width = width
        self._height = height
        self._fps = float(fps or 30)

    def close(self) -> None:
        self._open = False
        self._camera_index = None

    def grab_frame(self) -> bool:
        return self._open and bool(self._frames)

    def retrieve_frame(self) -> np.ndarray | None:
        return self.read_frame()

    def read_frame(self) -> np.ndarray | None:
        if not self._open or not self._frames:
            return None
        return self._frames[min(self._idx, len(self._frames) - 1)].copy()

    def set_resolution(
        self,
        width: int,
        height: int,
        fps: int | None = None,
    ) -> tuple[int, int]:
        if not self._open:
            raise CameraError("A kamera nincs megnyitva.")
        self._width = width
        self._height = height
        if fps is not None:
            self._fps = float(fps)
        return width, height

    def get_fourcc(self) -> str:
        return "MJPG" if self._open else ""

    def get_resolution(self) -> tuple[int, int]:
        return (self._width, self._height) if self._open else (0, 0)

    def get_fps(self) -> float:
        return self._fps if self._open else 0.0

    def flush_frames(self, count: int = 5, delay: float = 0.03) -> None:
        pass

    def capture_high_resolution(
        self,
        width: int,
        height: int,
        stabilization_frames: int = 8,
    ) -> np.ndarray:
        if not self._open:
            raise CameraError("A kamera nincs megnyitva.")
        frame = self._frames[min(self._idx, len(self._frames) - 1)].copy()
        self._idx += 1
        return frame


class AgentApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.charuco_path = DATA_DIR / "charuco.jpg"
        cls.empty_path = DATA_DIR / "empty_felt_mat.jpg"
        cls.napkin1_path = DATA_DIR / "napkin1.jpg"
        cls.napkin2_path = DATA_DIR / "napkin2.jpg"
        cls.charuco_img = cv2.imread(str(cls.charuco_path), cv2.IMREAD_COLOR)
        cls.empty_img = cv2.imread(str(cls.empty_path), cv2.IMREAD_COLOR)
        cls.napkin1_img = cv2.imread(str(cls.napkin1_path), cv2.IMREAD_COLOR)
        cls.napkin2_img = cv2.imread(str(cls.napkin2_path), cv2.IMREAD_COLOR)

    def test_camera_workflow_end_to_end(self) -> None:
        fake_cam = FakeCameraService(
            [self.charuco_img, self.empty_img, self.napkin1_img, self.napkin2_img]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = AgentManager(camera=fake_cam, state_dir=Path(tmpdir))
            app = create_app(manager=manager)
            with TestClient(app) as client:
                # Initially closed and uncalibrated
                r = client.get("/health")
                self.assertEqual(r.status_code, 200)
                self.assertFalse(r.json()["camera_open"])
                self.assertFalse(r.json()["calibrated"])

                # Stream returns 503 when camera is closed
                self.assertEqual(client.get("/stream").status_code, 503)

                # Open camera
                r = client.post("/camera/open", json={"camera_index": 1})
                self.assertEqual(r.status_code, 200)
                self.assertTrue(r.json()["camera_open"])
                self.assertEqual(r.json()["camera_index"], 1)
                self.assertEqual(r.json()["fourcc"], "MJPG")

                # Verify MJPEG frame chunk formatting (opening & trailing boundary)
                first_chunk = next(manager.iter_mjpeg_frames(view="full", timeout_s=2.0))
                self.assertTrue(first_chunk.startswith(b"--frame\r\n"))
                self.assertIn(b"\xff\xd8", first_chunk)
                self.assertIn(b"\xff\xd9", first_chunk)
                self.assertTrue(first_chunk.endswith(b"\r\n--frame\r\n"))

                # Verify /stream anti-buffering headers and view parameter validation
                self.assertEqual(client.get("/stream?view=invalid").status_code, 400)
                with client.stream("GET", "/stream?view=full") as stream_resp:
                    self.assertEqual(stream_resp.status_code, 200)
                    self.assertIn(
                        "no-store", stream_resp.headers.get("cache-control", "")
                    )
                    self.assertEqual(stream_resp.headers.get("x-accel-buffering"), "no")
                    stream_resp.close()

                # Calibrate from ChArUco
                r = client.post("/calibrate")
                self.assertEqual(r.status_code, 200)
                cal = r.json()
                self.assertEqual(cal["detected_markers"], 50)
                self.assertEqual(cal["detected_corners"], 81)
                self.assertLess(cal["reprojection_error_mm"], 1.0)

                # Empty mat reference
                r = client.post("/reference")
                self.assertEqual(r.status_code, 200)
                self.assertEqual(len(r.json()["mat_roi_mm"]), 4)

                # Verify calibrated mat stream view returns a valid square JPEG
                mat_chunk = next(manager.iter_mjpeg_frames(view="mat", timeout_s=2.0))
                self.assertTrue(mat_chunk.startswith(b"--frame\r\n"))
                self.assertIn(b"\xff\xd8", mat_chunk)
                self.assertIn(b"\xff\xd9", mat_chunk)
                self.assertTrue(mat_chunk.endswith(b"\r\n--frame\r\n"))

                # Capture square Christmas napkin (napkin1.jpg)
                r = client.post("/capture", json={"padding_mm": 2.0, "save_raw": True})
                self.assertEqual(r.status_code, 200)
                cap1 = r.json()
                self.assertEqual(cap1["shape"], "szögletes")
                self.assertEqual(cap1["suggested_size_category"], "18")
                self.assertIsNotNone(cap1["raw_url"])
                self.assertTrue(cap1["mat_url"].endswith("/mat"))
                self.assertEqual(len(cap1["quad_norm"]), 4)

                # Fetch mat image
                mat_resp = client.get(cap1["mat_url"])
                self.assertEqual(mat_resp.status_code, 200)
                self.assertEqual(mat_resp.headers["content-type"], "image/jpeg")

                # Fetch cropped JPEG
                img_resp = client.get(cap1["cropped_url"])
                self.assertEqual(img_resp.status_code, 200)
                self.assertEqual(img_resp.headers["content-type"], "image/jpeg")
                decoded = cv2.imdecode(np.frombuffer(img_resp.content, np.uint8), cv2.IMREAD_COLOR)
                self.assertIsNotNone(decoded)
                orig_h, orig_w = decoded.shape[:2]

                # Rotate 90 degrees clockwise
                rot = client.post(
                    f"/captures/{cap1['capture_id']}/rotate",
                    json={"clockwise": True},
                )
                self.assertEqual(rot.status_code, 200)
                self.assertEqual(rot.json()["width"], orig_h)
                self.assertEqual(rot.json()["height"], orig_w)

                # Interactive corner recrop
                recrop = client.post(
                    f"/captures/{cap1['capture_id']}/recrop",
                    json={
                        "quad_norm": [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]],
                        "rotation_deg": 90,
                    },
                )
                self.assertEqual(recrop.status_code, 200)
                self.assertEqual(recrop.json()["rotation_deg"], 90)
                self.assertGreater(recrop.json()["folded_width_cm"], 10.0)

                # Capture shaped lemon napkin (napkin2.jpg)
                r = client.post("/capture", json={"padding_mm": 2.0, "save_raw": False})
                self.assertEqual(r.status_code, 200)
                cap2 = r.json()
                self.assertEqual(cap2["shape"], "figurás")
                self.assertEqual(cap2["suggested_size_category"], "figurás")
                self.assertIsNone(cap2["raw_url"])

                # Close camera
                r = client.post("/camera/close")
                self.assertEqual(r.status_code, 200)
                self.assertFalse(r.json()["camera_open"])

    def test_upload_endpoints_without_camera(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = AgentManager(camera=FakeCameraService([]), state_dir=Path(tmpdir))
            app = create_app(manager=manager)
            with TestClient(app) as client:
                with self.charuco_path.open("rb") as f:
                    r = client.post("/calibrate/upload", files={"file": ("charuco.jpg", f, "image/jpeg")})
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json()["detected_corners"], 81)

                with self.empty_path.open("rb") as f:
                    r = client.post("/reference/upload", files={"file": ("empty.jpg", f, "image/jpeg")})
                self.assertEqual(r.status_code, 200)

                with self.napkin1_path.open("rb") as f:
                    r = client.post("/capture/upload", files={"file": ("napkin1.jpg", f, "image/jpeg")})
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json()["suggested_size_category"], "18")


if __name__ == "__main__":
    unittest.main()
