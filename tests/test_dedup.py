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

from szalvetatar.storage import CatalogDedupIndex, CatalogRepository, Database, MediaStore
from szalvetatar.vision import (
    compute_rotation_hashes,
    compute_sift_comparison,
    match_prepared_sift,
    min_hamming_distances_u64,
    prepare_sift_image,
    structural_similarity_4rot,
)

DATA_DIR = REPO_ROOT / "tests" / "data"


def _make_striped_napkin(color_bgr: tuple[int, int, int]) -> np.ndarray:
    img = np.full((256, 256, 3), (245, 245, 245), dtype=np.uint8)
    for y in range(20, 236, 32):
        img[y : y + 14, 16:240] = color_bgr
    return img


class DedupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.napkin1 = cv2.imread(str(DATA_DIR / "napkin1.jpg"), cv2.IMREAD_COLOR)
        cls.napkin2 = cv2.imread(str(DATA_DIR / "napkin2.jpg"), cv2.IMREAD_COLOR)
        assert cls.napkin1 is not None and cls.napkin2 is not None

    def test_rotation_hashes_and_vectorized_hamming(self) -> None:
        p0, c0 = compute_rotation_hashes(self.napkin1, shape="szögletes")
        self.assertEqual(len(p0), 4)
        self.assertEqual(len(c0), 4)

        rot90 = cv2.rotate(self.napkin1, cv2.ROTATE_90_CLOCKWISE)
        p90, c90 = compute_rotation_hashes(rot90, shape="szögletes")

        p_mat = np.array([p0], dtype=np.uint64)
        c_mat = np.array([c0], dtype=np.uint64)
        self.assertLessEqual(int(min_hamming_distances_u64(p_mat, p90[0])[0]), 6)
        self.assertLessEqual(int(min_hamming_distances_u64(c_mat, c90[0])[0]), 6)

    def test_red_vs_blue_identical_geometry_not_flagged(self) -> None:
        red = _make_striped_napkin((40, 40, 220))
        blue = _make_striped_napkin((220, 60, 40))

        sim = structural_similarity_4rot(red, blue, shape="szögletes")
        self.assertLess(sim, 0.82)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            db = Database(tmp / "test.db")
            db.initialize(seed_tags=True)
            repo = CatalogRepository(db)
            media = MediaStore(tmp)
            dedup = CatalogDedupIndex(repo, media)

            ok, enc = cv2.imencode(".jpg", red)
            self.assertTrue(ok)
            paths = media.save_napkin_media(cropped_bytes=enc.tobytes())
            saved = repo.create_napkin(
                width_mm=165.0,
                height_mm=165.0,
                size_category="18",
                cropped_path=str(paths["cropped_path"]),
                thumbnail_path=str(paths["thumbnail_path"]),
            )
            dedup.index_napkin_image(saved["id"], red, shape="szögletes")

            self.assertEqual(dedup.find_duplicates(blue, shape="szögletes"), [])

    def test_rotated_matches_and_different_napkin_does_not(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            db = Database(tmp / "test.db")
            db.initialize(seed_tags=True)
            repo = CatalogRepository(db)
            media = MediaStore(tmp)
            dedup = CatalogDedupIndex(repo, media)

            ok, enc = cv2.imencode(".jpg", self.napkin1)
            self.assertTrue(ok)
            paths = media.save_napkin_media(cropped_bytes=enc.tobytes())
            saved = repo.create_napkin(
                name="Karácsonyi",
                width_mm=165.0,
                height_mm=165.0,
                size_category="18",
                material="T",
                quantity=3,
                box_code="126",
                cropped_path=str(paths["cropped_path"]),
                thumbnail_path=str(paths["thumbnail_path"]),
            )
            dedup.index_napkin_image(saved["id"], self.napkin1, shape="szögletes")

            for rot_code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180):
                rotated = cv2.rotate(self.napkin1, rot_code)
                matches = dedup.find_duplicates(
                    rotated,
                    shape="szögletes",
                    folded_width_cm=16.5,
                    folded_height_cm=16.5,
                )
                self.assertEqual(len(matches), 1)
                self.assertEqual(matches[0]["napkin_id"], saved["id"])
                self.assertEqual(matches[0]["box_code"], "126")
                self.assertEqual(matches[0]["quantity"], 3)
                self.assertEqual(matches[0]["material"], "T")
                self.assertAlmostEqual(matches[0]["width_mm"], 165.0, delta=0.1)
                self.assertAlmostEqual(matches[0]["height_mm"], 165.0, delta=0.1)
                self.assertGreaterEqual(matches[0]["similarity"], 0.90)

            diff_matches = dedup.find_duplicates(self.napkin2, shape="figurás")
            self.assertEqual(diff_matches, [])

    def test_sift_comparison_rotated_napkin(self) -> None:
        rot90 = cv2.rotate(self.napkin1, cv2.ROTATE_90_CLOCKWISE)
        result = compute_sift_comparison(self.napkin1, rot90)
        self.assertGreaterEqual(result["inlier_count"], 10)
        self.assertGreater(len(result["matches"]), 0)
        for m in result["matches"]:
            for coord in ("x1", "y1", "x2", "y2"):
                self.assertGreaterEqual(m[coord], 0.0)
                self.assertLessEqual(m[coord], 1.0)

        prep_a = prepare_sift_image(self.napkin1)
        prep_b = prepare_sift_image(rot90)
        reused = match_prepared_sift(prep_a, prep_b)
        self.assertEqual(reused["inlier_count"], result["inlier_count"])
        self.assertEqual(len(reused["matches"]), len(result["matches"]))


if __name__ == "__main__":
    unittest.main()
