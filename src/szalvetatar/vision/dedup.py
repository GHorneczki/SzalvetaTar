from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from szalvetatar.vision.classifier import compute_foreground_mask

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_ROTATIONS = (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE)


def _rotate_img(img: np.ndarray, rot_code: int | None) -> np.ndarray:
    return img if rot_code is None else cv2.rotate(img, rot_code)


def _pack_64bits(bits: np.ndarray) -> int:
    flat = np.asarray(bits, dtype=np.uint8).reshape(-1)
    if flat.size != 64:
        raise ValueError(f"Expected 64 bits, got {flat.size}")
    packed = np.packbits(flat)
    return int.from_bytes(packed.tobytes(), byteorder="big", signed=False)


def _mask_felt_background(image_bgr: np.ndarray, shape: str) -> tuple[np.ndarray, np.ndarray]:
    """Return masked BGR image (dark felt replaced with neutral gray) and bool fg mask."""
    h, w = image_bgr.shape[:2]
    if h != 128 or w != 128:
        im = cv2.resize(image_bgr, (128, 128), interpolation=cv2.INTER_AREA)
    else:
        im = image_bgr.copy()
    fg = compute_foreground_mask(im, shape)
    if not np.all(fg):
        im[~fg] = (128, 128, 128)
    return im, fg


def _compute_single_phash(img_bgr: np.ndarray) -> int:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)
    block = dct[:8, :8].copy()
    ac_median = float(np.median(block.reshape(-1)[1:]))
    bits = (block > ac_median).astype(np.uint8)
    bits[0, 0] = 0
    return _pack_64bits(bits)


def _compute_single_chash(img_bgr: np.ndarray) -> int:
    small = cv2.resize(img_bgr, (4, 4), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_ch = lab[:, :, 0].reshape(-1)
    a_ch = lab[:, :, 1].reshape(-1) - 128.0
    b_ch = lab[:, :, 2].reshape(-1) - 128.0
    chroma = np.hypot(a_ch, b_ch)

    l_med = float(np.median(l_ch))
    bits = np.concatenate(
        [
            (a_ch > 0.0).astype(np.uint8),
            (b_ch > 0.0).astype(np.uint8),
            (l_ch > l_med).astype(np.uint8),
            (chroma > 12.0).astype(np.uint8),
        ]
    )
    return _pack_64bits(bits)


def compute_rotation_hashes(
    image_bgr: np.ndarray,
    shape: str = "szögletes",
) -> tuple[list[int], list[int]]:
    """Compute 4-rotation (0/90/180/270) 64-bit DCT pHashes and 64-bit CIE Lab color hashes."""
    masked, _fg = _mask_felt_background(image_bgr, shape)
    p_hashes: list[int] = []
    c_hashes: list[int] = []
    for rot in _ROTATIONS:
        rotated = _rotate_img(masked, rot)
        p_hashes.append(_compute_single_phash(rotated))
        c_hashes.append(_compute_single_chash(rotated))
    return p_hashes, c_hashes


def min_hamming_distances_u64(matrix_u64: np.ndarray, query_hash: int) -> np.ndarray:
    """Return the minimum Hamming distance between query_hash and each row of (N, 4) uint64."""
    if matrix_u64.size == 0:
        return np.empty((0,), dtype=np.int32)
    q = np.uint64(int(query_hash) & 0xFFFFFFFFFFFFFFFF)
    xor = np.bitwise_xor(matrix_u64, q)
    bytes_view = xor.view(np.uint8).reshape(matrix_u64.shape[0], matrix_u64.shape[1], 8)
    dists = _POPCOUNT_LUT[bytes_view].sum(axis=2, dtype=np.int32)
    return dists.min(axis=1)


def _norm_corr(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - float(np.mean(a))
    b0 = b - float(np.mean(b))
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    if denom <= 1e-6:
        # Both patches nearly flat: compare closeness of means directly.
        diff = abs(float(np.mean(a)) - float(np.mean(b)))
        return float(np.clip(1.0 - diff / 45.0, 0.0, 1.0))
    # Map Pearson correlation to [0, 1] strictly with 0 -> 0.0 so uncorrelated
    # patterns never get a free 0.5 baseline score.
    return float(np.clip(float(np.dot(a0, b0)) / denom, 0.0, 1.0))


def structural_similarity_4rot(
    img_a_bgr: np.ndarray,
    img_b_bgr: np.ndarray,
    shape: str = "szögletes",
    size: int = 48,
) -> float:
    """Compute best 4-rotation CIE Lab structural + color similarity in [0, 1]."""
    a_128, fg_a_128 = _mask_felt_background(img_a_bgr, shape)
    b_128, fg_b_128 = _mask_felt_background(img_b_bgr, shape)

    a_small = cv2.resize(a_128, (size, size), interpolation=cv2.INTER_AREA)
    b_small = cv2.resize(b_128, (size, size), interpolation=cv2.INTER_AREA)
    fg_a = cv2.resize(fg_a_128.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST) > 0
    fg_b = cv2.resize(fg_b_128.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST) > 0

    lab_a = cv2.cvtColor(a_small, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_b_base = cv2.cvtColor(b_small, cv2.COLOR_BGR2LAB).astype(np.float32)

    best = 0.0
    for rot in _ROTATIONS:
        lab_b = _rotate_img(lab_b_base, rot)
        mask_b = _rotate_img(fg_b.astype(np.uint8), rot) > 0
        overlap = fg_a & mask_b
        if float(np.mean(overlap)) < 0.2:
            overlap = np.ones((size, size), dtype=bool)

        la = lab_a[:, :, 0][overlap]
        lb = lab_b[:, :, 0][overlap]
        aa = lab_a[:, :, 1][overlap]
        ab = lab_b[:, :, 1][overlap]
        ba = lab_a[:, :, 2][overlap]
        bb = lab_b[:, :, 2][overlap]
        da = aa - ab
        db = ba - bb

        corr_l = _norm_corr(la, lb)
        corr_a = _norm_corr(aa, ab)
        corr_b = _norm_corr(ba, bb)
        # Keep color correlation balanced with luminance correlation (robust for both
        # colorful and monochrome/neutral motifs).
        struct_corr = 0.60 * corr_l + 0.20 * corr_a + 0.20 * corr_b

        l_mae = float(np.mean(np.abs(la - lb)))
        l_score = float(np.clip(1.0 - l_mae / 80.0, 0.0, 1.0))

        delta_ab = float(np.mean(np.hypot(da, db)))
        color_score = float(np.exp(-delta_ab / 22.0))

        # Gate strongly on color difference so identical geometry in red vs blue never matches.
        raw_sim = 0.50 * struct_corr + 0.35 * color_score + 0.15 * l_score
        if delta_ab > 18.0:
            raw_sim *= float(np.exp(-(delta_ab - 18.0) / 30.0))

        if raw_sim > best:
            best = raw_sim

    return float(np.clip(best, 0.0, 1.0))


def _fit_resize(img_bgr: np.ndarray, max_dim: int) -> tuple[np.ndarray, float, float]:
    """Resize image preserving aspect ratio inside max_dim x max_dim; return (resized, ox, oy)."""
    h, w = img_bgr.shape[:2]
    scale = min(max_dim / float(max(w, 1)), max_dim / float(max(h, 1)))
    nw = max(16, int(round(w * scale)))
    nh = max(16, int(round(h * scale)))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    ox = (max_dim - nw) * 0.5
    oy = (max_dim - nh) * 0.5
    return resized, ox, oy


@dataclass
class PreparedSiftImage:
    """Precomputed SIFT keypoints and descriptors inside a max_dim x max_dim box."""

    small_bgr: np.ndarray
    keypoints: tuple[Any, ...]
    descriptors: np.ndarray | None
    ox: float
    oy: float
    max_dim: int


def prepare_sift_image(
    img_bgr: np.ndarray,
    max_dim: int = 320,
    nfeatures: int = 280,
) -> PreparedSiftImage:
    """Resize preserving aspect ratio and extract SIFT keypoints once for fast reuse."""
    im, ox, oy = _fit_resize(img_bgr, max_dim)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=nfeatures)
    kp, desc = sift.detectAndCompute(gray, None)
    return PreparedSiftImage(
        small_bgr=im,
        keypoints=tuple(kp) if kp is not None else (),
        descriptors=desc,
        ox=ox,
        oy=oy,
        max_dim=max_dim,
    )


def match_prepared_sift(
    prep_a: PreparedSiftImage,
    prep_b: PreparedSiftImage,
    max_matches: int = 28,
) -> dict[str, Any]:
    """Match two precomputed SIFT feature sets with Lowe ratio test and RANSAC inliers."""
    kp1, d1 = prep_a.keypoints, prep_a.descriptors
    kp2, d2 = prep_b.keypoints, prep_b.descriptors
    if d1 is None or d2 is None or len(kp1) < 2 or len(kp2) < 2:
        return {
            "matches": [],
            "inlier_count": 0,
            "good_match_count": 0,
            "keypoints_new": len(kp1),
            "keypoints_existing": len(kp2),
        }

    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn = bf.knnMatch(d1, d2, k=2)
    good: list[cv2.DMatch] = []
    for pair in knn:
        if len(pair) == 2 and pair[0].distance < 0.76 * pair[1].distance:
            good.append(pair[0])

    inliers: list[cv2.DMatch] = []
    if len(good) >= 4:
        pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        _H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 6.0)
        if mask is not None:
            inliers = [m for m, flag in zip(good, mask.ravel().tolist()) if flag]

    pool = sorted(inliers if len(inliers) >= 4 else good, key=lambda m: m.distance)

    selected: list[cv2.DMatch] = []
    selected_pts: list[tuple[float, float]] = []
    min_dist_sq = 14.0 * 14.0
    for m in pool:
        if len(selected) >= max_matches:
            break
        px, py = kp1[m.queryIdx].pt
        if all((px - sx) ** 2 + (py - sy) ** 2 >= min_dist_sq for sx, sy in selected_pts):
            selected.append(m)
            selected_pts.append((px, py))

    target_min = min(10, len(pool))
    if len(selected) < target_min:
        seen = {(m.queryIdx, m.trainIdx) for m in selected}
        for m in pool:
            if len(selected) >= target_min:
                break
            key = (m.queryIdx, m.trainIdx)
            if key not in seen:
                selected.append(m)
                seen.add(key)

    out_matches: list[dict[str, float]] = []
    inv_a = 1.0 / float(max(prep_a.max_dim, 1))
    inv_b = 1.0 / float(max(prep_b.max_dim, 1))
    for m in selected:
        p1 = kp1[m.queryIdx].pt
        p2 = kp2[m.trainIdx].pt
        out_matches.append(
            {
                "x1": round(float(np.clip((prep_a.ox + p1[0]) * inv_a, 0.0, 1.0)), 4),
                "y1": round(float(np.clip((prep_a.oy + p1[1]) * inv_a, 0.0, 1.0)), 4),
                "x2": round(float(np.clip((prep_b.ox + p2[0]) * inv_b, 0.0, 1.0)), 4),
                "y2": round(float(np.clip((prep_b.oy + p2[1]) * inv_b, 0.0, 1.0)), 4),
                "score": round(float(np.exp(-m.distance / 220.0)), 3),
            }
        )

    return {
        "matches": out_matches,
        "inlier_count": len(inliers),
        "good_match_count": len(good),
        "keypoints_new": len(kp1),
        "keypoints_existing": len(kp2),
    }


def compute_sift_comparison(
    img_a_bgr: np.ndarray,
    img_b_bgr: np.ndarray,
    max_dim: int = 320,
    max_matches: int = 28,
) -> dict[str, Any]:
    """Compute rotation-invariant SIFT keypoint matches normalized inside max_dim x max_dim."""
    prep_a = prepare_sift_image(img_a_bgr, max_dim=max_dim, nfeatures=280)
    prep_b = prepare_sift_image(img_b_bgr, max_dim=max_dim, nfeatures=280)
    return match_prepared_sift(prep_a, prep_b, max_matches=max_matches)
