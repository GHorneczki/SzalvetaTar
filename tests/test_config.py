from __future__ import annotations

from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import app as root_app
import szalvetatar
from szalvetatar import config


class ConfigTests(unittest.TestCase):
    def test_version_is_defined(self) -> None:
        self.assertIsInstance(szalvetatar.__version__, str)
        self.assertTrue(szalvetatar.__version__)

    def test_project_root_and_captures_dir(self) -> None:
        self.assertEqual(config.PROJECT_ROOT, REPO_ROOT)
        self.assertTrue((config.PROJECT_ROOT / "pyproject.toml").is_file())
        self.assertEqual(config.CAPTURES_DIR, config.PROJECT_ROOT / "captures")

    def test_camera_and_photo_defaults_are_sane(self) -> None:
        self.assertGreaterEqual(config.DEFAULT_CAMERA_INDEX, 0)
        self.assertGreater(config.PREVIEW_WIDTH, 0)
        self.assertGreater(config.PREVIEW_HEIGHT, 0)
        self.assertGreater(config.PREVIEW_FPS, 0)
        self.assertGreater(config.PREVIEW_INTERVAL_MS, 0)
        self.assertGreater(config.PHOTO_WIDTH, 0)
        self.assertGreater(config.PHOTO_HEIGHT, 0)
        self.assertGreater(config.PHOTO_STABILIZATION_FRAMES, 0)
        self.assertGreaterEqual(config.PHOTO_JPEG_QUALITY, 1)
        self.assertLessEqual(config.PHOTO_JPEG_QUALITY, 100)

    def test_app_launcher_adds_src_to_sys_path(self) -> None:
        src_str = str(SRC_DIR)
        original_path = sys.path[:]
        try:
            sys.path = [p for p in sys.path if p != src_str]
            self.assertNotIn(src_str, sys.path)

            root_app._ensure_src_on_path()

            self.assertEqual(sys.path[0], src_str)
        finally:
            sys.path = original_path


if __name__ == "__main__":
    unittest.main()
