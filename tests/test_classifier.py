from __future__ import annotations

from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cv2
import numpy as np

from szalvetatar.models.taxonomy import NapkinShape
from szalvetatar.vision import NapkinClassifier, VisionPipeline

DATA_DIR = REPO_ROOT / "tests" / "data"


def _make_blank(bgr: tuple[int, int, int] = (242, 242, 242), size: int = 320) -> np.ndarray:
    return np.full((size, size, 3), bgr, dtype=np.uint8)


class ClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.classifier = NapkinClassifier()
        pipe = VisionPipeline()
        pipe.calibrate_from_charuco(cv2.imread(str(DATA_DIR / "charuco.jpg"), cv2.IMREAD_COLOR))
        pipe.set_empty_mat_reference(
            cv2.imread(str(DATA_DIR / "empty_felt_mat.jpg"), cv2.IMREAD_COLOR)
        )
        cls.napkin1_res = pipe.scan_napkin(
            cv2.imread(str(DATA_DIR / "napkin1.jpg"), cv2.IMREAD_COLOR)
        )
        cls.napkin2_res = pipe.scan_napkin(
            cv2.imread(str(DATA_DIR / "napkin2.jpg"), cv2.IMREAD_COLOR)
        )

    def test_real_christmas_square_napkin(self) -> None:
        res = self.classifier.classify(
            self.napkin1_res.cropped_image, shape=self.napkin1_res.detection.shape
        )
        tag_names = {t.name for t in res.suggested_tags}
        self.assertEqual(res.symmetry, "4E")
        self.assertEqual(res.border_code, "NVT")
        self.assertTrue(res.has_corner)
        self.assertTrue(res.has_center)
        self.assertFalse(res.has_edge)
        self.assertIn("Csillag", tag_names)
        self.assertIn("Karácsony", tag_names)
        self.assertIn("Fehér", tag_names)
        self.assertNotIn("Kockás", tag_names)
        self.assertEqual(len(res.embedding), 96)

    def test_real_shaped_lemon_napkin_skips_matrix_and_masks_felt(self) -> None:
        res = self.classifier.classify(
            self.napkin2_res.cropped_image, shape=self.napkin2_res.detection.shape
        )
        tag_names = {t.name for t in res.suggested_tags}
        self.assertEqual(res.symmetry, "")
        self.assertEqual(res.border_code, "")
        self.assertNotIn("Fekete", res.dominant_colors)
        self.assertIn("Citrom", res.dominant_colors)
        self.assertIn("Zöld", res.dominant_colors)
        self.assertIn("Gyümölcs", tag_names)

    def test_solid_red_napkin(self) -> None:
        img = _make_blank((30, 35, 200))
        res = self.classifier.classify(img, shape=NapkinShape.RECTANGULAR)
        tag_names = {t.name for t in res.suggested_tags}
        self.assertEqual(res.symmetry, "egyszínű")
        self.assertEqual(res.border_code, "NN∅")
        self.assertIn("Egyszínű", tag_names)
        self.assertIn("Piros", tag_names)

    def test_striped_blue_napkin(self) -> None:
        img = _make_blank((245, 245, 245))
        for x in range(0, img.shape[1], 32):
            img[:, x : x + 14] = (200, 90, 30)  # Blue stripes (BGR)
        res = self.classifier.classify(img, shape=NapkinShape.RECTANGULAR)
        tag_names = {t.name for t in res.suggested_tags}
        self.assertIn("Csíkos", tag_names)
        self.assertIn("Kék", tag_names)

    def test_checkered_green_napkin(self) -> None:
        img = _make_blank((245, 245, 245))
        for y in range(0, img.shape[0], 32):
            for x in range(0, img.shape[1], 32):
                if ((x // 32) + (y // 32)) % 2 == 0:
                    img[y : y + 32, x : x + 32] = (60, 170, 50)
        res = self.classifier.classify(img, shape=NapkinShape.RECTANGULAR)
        tag_names = {t.name for t in res.suggested_tags}
        self.assertIn("Kockás", tag_names)
        self.assertIn("Zöld", tag_names)

    def test_polka_dot_pink_napkin(self) -> None:
        img = _make_blank((245, 245, 245))
        for y in range(28, 300, 48):
            for x in range(28, 300, 48):
                cv2.circle(img, (x, y), 10, (165, 110, 235), -1)
        res = self.classifier.classify(img, shape=NapkinShape.RECTANGULAR)
        tag_names = {t.name for t in res.suggested_tags}
        self.assertIn("Pöttyös", tag_names)

    def test_synthetic_symmetry_patterns(self) -> None:
        # 1 o. (only top-left quadrant printed)
        q1 = _make_blank()
        cv2.circle(q1, (80, 80), 34, (40, 40, 210), -1)
        self.assertEqual(self.classifier.classify(q1).symmetry, "1 o.")

        # 2+2Á (diagonal pairs identical)
        d22 = _make_blank()
        cv2.circle(d22, (80, 80), 34, (40, 40, 210), -1)
        cv2.circle(d22, (240, 240), 34, (40, 40, 210), -1)
        cv2.rectangle(d22, (206, 46), (274, 114), (210, 90, 30), -1)
        cv2.rectangle(d22, (46, 206), (114, 274), (210, 90, 30), -1)
        self.assertEqual(self.classifier.classify(d22).symmetry, "2+2Á")

        # 2+2Sz (adjacent pairs identical)
        a22 = _make_blank()
        cv2.circle(a22, (80, 80), 34, (40, 40, 210), -1)
        cv2.circle(a22, (240, 80), 34, (40, 40, 210), -1)
        cv2.rectangle(a22, (46, 206), (114, 274), (210, 90, 30), -1)
        cv2.rectangle(a22, (206, 206), (274, 274), (210, 90, 30), -1)
        self.assertEqual(self.classifier.classify(a22).symmetry, "2+2Sz")

        # 3+1 (3 identical + 1 distinct quadrant)
        p31 = _make_blank()
        cv2.circle(p31, (80, 80), 34, (40, 40, 210), -1)
        cv2.circle(p31, (240, 80), 34, (40, 40, 210), -1)
        cv2.circle(p31, (240, 240), 34, (40, 40, 210), -1)
        cv2.rectangle(p31, (46, 206), (114, 274), (30, 175, 40), -1)
        self.assertEqual(self.classifier.classify(p31).symmetry, "3+1")


if __name__ == "__main__":
    unittest.main()
