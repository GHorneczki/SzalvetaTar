from __future__ import annotations

from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from szalvetatar.models.taxonomy import (
    BorderCode,
    NapkinShape,
    SizeCategory,
    classify_size_category,
    normalize_border_code,
)


class TaxonomyTests(unittest.TestCase):
    def test_border_code_normalization(self) -> None:
        self.assertEqual(normalize_border_code("VVT"), BorderCode.VVT)
        self.assertEqual(normalize_border_code("nvs"), BorderCode.NV_EMPTY)
        self.assertEqual(normalize_border_code("NV∅"), BorderCode.NV_EMPTY)
        self.assertEqual(normalize_border_code("NVÆ"), BorderCode.NV_EMPTY)
        self.assertEqual(normalize_border_code("vvs"), BorderCode.VV_EMPTY)
        self.assertEqual(normalize_border_code("nns"), BorderCode.NN_EMPTY)
        self.assertEqual(normalize_border_code("egyszínű"), BorderCode.NN_EMPTY)
        self.assertEqual(normalize_border_code("Egyszinu"), BorderCode.NN_EMPTY)
        with self.assertRaises(ValueError):
            normalize_border_code("XYZ")

    def test_special_shapes_override_dimensions(self) -> None:
        self.assertEqual(
            classify_size_category(165.0, 165.0, NapkinShape.ROUND),
            SizeCategory.KEREK,
        )
        self.assertEqual(
            classify_size_category(165.0, 165.0, NapkinShape.SHAPED),
            SizeCategory.FIGURAS,
        )

    def test_square_box_sizes_and_next_larger_rule(self) -> None:
        self.assertEqual(
            classify_size_category(95.0, 95.0, NapkinShape.RECTANGULAR),
            SizeCategory.MINI,
        )
        self.assertEqual(
            classify_size_category(125.0, 125.0, NapkinShape.RECTANGULAR),
            SizeCategory.SIZE_13,
        )
        self.assertEqual(
            classify_size_category(148.0, 150.0, NapkinShape.RECTANGULAR),
            SizeCategory.SIZE_15,
        )
        # 18 box fits up to 17.5 cm (175 mm)
        self.assertEqual(
            classify_size_category(165.0, 165.0, NapkinShape.RECTANGULAR),
            SizeCategory.SIZE_18,
        )
        self.assertEqual(
            classify_size_category(175.0, 175.0, NapkinShape.RECTANGULAR),
            SizeCategory.SIZE_18,
        )
        # Slightly larger than 17.5 cm (+ tolerance) goes to next larger box (21)
        self.assertEqual(
            classify_size_category(180.0, 180.0, NapkinShape.RECTANGULAR),
            SizeCategory.SIZE_21,
        )
        self.assertEqual(
            classify_size_category(208.0, 208.0, NapkinShape.RECTANGULAR),
            SizeCategory.SIZE_21,
        )
        self.assertEqual(
            classify_size_category(225.0, 225.0, NapkinShape.RECTANGULAR),
            SizeCategory.SIZE_23,
        )
        self.assertEqual(
            classify_size_category(250.0, 250.0, NapkinShape.RECTANGULAR),
            SizeCategory.EXTRA_NAGY,
        )

    def test_elongated_sizes(self) -> None:
        self.assertEqual(
            classify_size_category(125.0, 95.0, NapkinShape.RECTANGULAR),
            SizeCategory.FAGYIS,
        )
        self.assertEqual(
            classify_size_category(105.0, 185.0, NapkinShape.RECTANGULAR),
            SizeCategory.KIS_HOSSZU,
        )
        self.assertEqual(
            classify_size_category(110.0, 190.0, NapkinShape.RECTANGULAR),
            SizeCategory.KIS_HOSSZU,
        )
        self.assertEqual(
            classify_size_category(125.0, 205.0, NapkinShape.RECTANGULAR),
            SizeCategory.NAGY_HOSSZU,
        )
        self.assertEqual(
            classify_size_category(135.0, 220.0, NapkinShape.RECTANGULAR),
            SizeCategory.NAGY_HOSSZU,
        )
        # Wider than the 13.5 x 22 cm long box -> falls through to standard square box by long side
        self.assertEqual(
            classify_size_category(150.0, 180.0, NapkinShape.RECTANGULAR),
            SizeCategory.SIZE_21,
        )


if __name__ == "__main__":
    unittest.main()
