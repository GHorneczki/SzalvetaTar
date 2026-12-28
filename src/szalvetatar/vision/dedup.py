from __future__ import annotations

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
