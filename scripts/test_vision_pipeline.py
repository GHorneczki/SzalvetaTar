from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cv2

from szalvetatar.config import BOARD_MARGIN_MM, DEFAULT_FOLD_DIVISOR, RECTIFIED_PX_PER_MM
from szalvetatar.vision import VisionPipeline


def _load_image(path: Path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Nem sikerült beolvasni a képet: {path}")
    return image


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Test SzalvétaTár Phase 1 ChArUco calibration & napkin vision pipeline."
    )
    parser.add_argument("--charuco", required=True, type=Path, help="ChArUco calibration photo.")
    parser.add_argument(
        "--empty-mat",
        type=Path,
        default=None,
        help="Optional empty black felt mat reference photo.",
    )
    parser.add_argument(
        "--napkin",
        nargs="+",
        required=True,
        type=Path,
        help="One or more napkin photos (unfolded).",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output directory for cropped images, overlays, and calibration JSON.",
    )
    parser.add_argument("--px-per-mm", type=float, default=RECTIFIED_PX_PER_MM)
    parser.add_argument("--margin-mm", type=float, default=BOARD_MARGIN_MM)
    parser.add_argument("--padding-mm", type=float, default=2.0)
    parser.add_argument("--fold-divisor", type=float, default=DEFAULT_FOLD_DIVISOR)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    pipeline = VisionPipeline(px_per_mm=args.px_per_mm, margin_mm=args.margin_mm)

    charuco_img = _load_image(args.charuco)
    cal = pipeline.calibrate_from_charuco(charuco_img)
    print(f"ChArUco calibration: {args.charuco.name}")
    print(f"  Image size:        {cal.image_size[0]} x {cal.image_size[1]}")
    print(f"  Legacy pattern:    {cal.legacy_pattern_used}")
    print(f"  Detected markers:  {cal.detected_markers}")
    print(f"  Detected corners:  {cal.detected_corners}")
    print(f"  Reproj error:      {cal.reprojection_error_mm:.3f} mm")
    print(f"  Scale approx:      {cal.px_per_mm_approx:.3f} px/mm")

    if args.empty_mat is not None:
        empty_img = _load_image(args.empty_mat)
        roi = pipeline.set_empty_mat_reference(empty_img)
        print(f"Empty mat ROI (mm): x=[{roi[0]:.1f}, {roi[2]:.1f}], y=[{roi[1]:.1f}, {roi[3]:.1f}]")
        cv2.imwrite(str(args.out / "empty_mat_rectified.jpg"), pipeline.empty_mat_rectified)

    cal_path = cal.save(args.out / "session_calibration.json")
    print(f"Saved calibration JSON: {cal_path}")

    for napkin_path in args.napkin:
        print("-" * 60)
        print(f"Scanning napkin: {napkin_path.name}")
        napkin_img = _load_image(napkin_path)
        result = pipeline.scan_napkin(
            napkin_img,
            padding_mm=args.padding_mm,
            fold_divisor=args.fold_divisor,
        )
        det = result.detection
        print(f"  Shape:             {det.shape.value}")
        print(f"  Suggested box:     {det.suggested_size_category.value}")
        print(
            f"  Unfolded size:     {det.unfolded_width_mm:.1f} x {det.unfolded_height_mm:.1f} mm"
        )
        print(
            f"  Folded size:       {det.folded_width_mm / 10:.2f} x "
            f"{det.folded_height_mm / 10:.2f} cm"
        )
        print(f"  Deskew angle:      {det.angle_deg:.2f} deg")
        print(f"  Rectangularity:    {det.rectangularity:.3f}")
        print(f"  Circularity:       {det.circularity:.3f}")
        print(f"  Solidity:          {det.solidity:.3f}")
        print(f"  Confidence:        {det.confidence:.3f}")
        if det.notes:
            print(f"  Notes:             {'; '.join(det.notes)}")

        stem = napkin_path.stem
        crop_path = args.out / f"{stem}_cropped.jpg"
        overlay_path = args.out / f"{stem}_overlay.jpg"
        mask_path = args.out / f"{stem}_mask.png"

        cv2.imwrite(str(crop_path), result.cropped_image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        overlay = pipeline.render_debug_overlay(result)
        cv2.imwrite(str(overlay_path), overlay, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(str(mask_path), result.mask)
        print(f"  Saved crop:        {crop_path}")
        print(f"  Saved overlay:     {overlay_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
