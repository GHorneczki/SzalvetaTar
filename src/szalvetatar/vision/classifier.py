from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import threading
from typing import Any

import cv2
import numpy as np

from szalvetatar.config import MODELS_DIR
from szalvetatar.models.taxonomy import BorderCode, NapkinShape, SymmetryPattern


@dataclass(frozen=True)
class SuggestedTag:
    """A single Hungarian tag recommendation with confidence in [0, 1]."""

    name: str
    confidence: float
    category: str = "theme"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "confidence": round(float(np.clip(self.confidence, 0.0, 1.0)), 3),
            "category": self.category,
        }


@dataclass(frozen=True)
class NapkinClassification:
    """Offline automatic classification result for a cropped unfolded napkin."""

    material: str = "T"
    material_confidence: float = 0.50
    symmetry: str = ""
    symmetry_confidence: float = 0.0
    has_edge: bool = False
    has_corner: bool = False
    has_center: bool = True
    border_code: str = ""
    border_confidence: float = 0.0
    suggested_tags: list[SuggestedTag] = field(default_factory=list)
    dominant_colors: list[str] = field(default_factory=list)
    embedding: list[float] = field(default_factory=list)
    similar_napkin_ids: list[int] = field(default_factory=list)
    engine: str = "cv"

    def to_dict(self, include_embedding: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "material": self.material,
            "material_confidence": round(float(np.clip(self.material_confidence, 0.0, 1.0)), 3),
            "symmetry": self.symmetry,
            "symmetry_confidence": round(float(np.clip(self.symmetry_confidence, 0.0, 1.0)), 3),
            "has_edge": bool(self.has_edge),
            "has_corner": bool(self.has_corner),
            "has_center": bool(self.has_center),
            "border_code": self.border_code,
            "border_confidence": round(float(np.clip(self.border_confidence, 0.0, 1.0)), 3),
            "suggested_tags": [t.to_dict() for t in self.suggested_tags],
            "dominant_colors": list(self.dominant_colors),
            "similar_napkin_ids": list(self.similar_napkin_ids),
            "engine": self.engine,
        }
        if include_embedding:
            data["embedding"] = [round(float(v), 5) for v in self.embedding]
        return data


def _coerce_shape(shape: NapkinShape | str) -> NapkinShape:
    if isinstance(shape, NapkinShape):
        return shape
    cleaned = str(shape or "").strip().casefold()
    if cleaned in {"figurás", "figuras", "shaped"}:
        return NapkinShape.SHAPED
    if cleaned in {"kerek", "round"}:
        return NapkinShape.ROUND
    return NapkinShape.RECTANGULAR


def compute_foreground_mask(
    im_bgr_256: np.ndarray,
    shape: NapkinShape | str = NapkinShape.RECTANGULAR,
) -> np.ndarray:
    """Return a boolean foreground mask excluding border-connected dark felt background."""
    h, w = im_bgr_256.shape[:2]
    parsed_shape = _coerce_shape(shape)
    if parsed_shape == NapkinShape.RECTANGULAR:
        # Mild 1% border trim skips residual crop edges while keeping corner motifs intact.
        mask = np.zeros((h, w), dtype=bool)
        pad_y = max(1, int(round(0.01 * h)))
        pad_x = max(1, int(round(0.01 * w)))
        mask[pad_y : h - pad_y, pad_x : w - pad_x] = True
        return mask

    lab = cv2.cvtColor(im_bgr_256, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)
    dark_neutral = ((lab[:, :, 0] < 48.0) & (chroma < 20.0)).astype(np.uint8)
    _num, labels = cv2.connectedComponents(dark_neutral)
    border_labels = (
        set(np.unique(labels[0, :]).tolist())
        | set(np.unique(labels[-1, :]).tolist())
        | set(np.unique(labels[:, 0]).tolist())
        | set(np.unique(labels[:, -1]).tolist())
    )
    border_labels.discard(0)
    if not border_labels:
        return np.ones((h, w), dtype=bool)

    bg_felt = np.isin(labels, list(border_labels))
    fg = ~bg_felt
    # Safety guard: if an actually black napkin filled almost everything, keep it.
    if float(np.mean(fg)) < 0.15:
        return np.ones((h, w), dtype=bool)
    return fg


# Canonical Hungarian catalog color labels matching DEFAULT_HUNGARIAN_TAGS.
_CHROMATIC_COLOR_NAMES = (
    "Piros",
    "Bordó",
    "Rózsaszín",
    "Barack",
    "Narancs",
    "Citrom",
    "Arany",
    "Zöld",
    "Türkiz",
    "Kék",
    "Lila",
    "Barna",
)


def _classify_pixels_hu(lab: np.ndarray, hsv: np.ndarray) -> dict[str, float]:
    """Compute share of each canonical Hungarian color across a 1D pixel slice."""
    if lab.shape[0] == 0:
        return {}
    l_ch = lab[:, 0]
    a_ch = lab[:, 1] - 128.0
    b_ch = lab[:, 2] - 128.0
    chroma = np.hypot(a_ch, b_ch)

    hue = hsv[:, 0].astype(np.float32)  # [0..179]
    sat = hsv[:, 1].astype(np.float32)  # [0..255]
    val = hsv[:, 2].astype(np.float32)  # [0..255]

    total = float(lab.shape[0])
    counts: dict[str, float] = {}

    is_neutral = (chroma < 16.5) | (sat < 42.0)
    is_white = is_neutral & (l_ch >= 182.0) & (b_ch <= 14.0)
    is_black = is_neutral & (l_ch < 58.0)
    is_drapp = (
        ((is_neutral & (l_ch >= 132.0) & (l_ch < 215.0) & (b_ch > 7.0)) |
         ((chroma >= 11.0) & (chroma < 26.0) & (l_ch >= 150.0) & (hue >= 12.0) & (hue <= 28.0)))
        & ~is_white
        & ~is_black
    )
    is_silver = is_neutral & (l_ch >= 95.0) & (l_ch < 182.0) & ~is_drapp & ~is_white

    counts["Fehér"] = float(np.sum(is_white)) / total
    counts["Fekete"] = float(np.sum(is_black)) / total
    counts["Drapp"] = float(np.sum(is_drapp)) / total
    counts["Ezüst"] = float(np.sum(is_silver)) / total

    chrom = (~is_neutral) & (~is_drapp) & (~is_white) & (~is_black)
    is_red_hue = (hue <= 8.0) | (hue >= 166.0)
    is_pink = chrom & ((hue >= 150.0) | (hue <= 8.0)) & (l_ch >= 150.0) & (sat < 165.0)
    is_bordo = chrom & is_red_hue & (l_ch < 105.0)
    is_red = chrom & is_red_hue & ~is_pink & ~is_bordo

    is_brown = chrom & (hue >= 6.0) & (hue <= 25.0) & (l_ch < 118.0) & ~is_bordo
    is_peach = chrom & (hue >= 5.0) & (hue <= 20.0) & (l_ch >= 168.0) & (sat < 150.0) & ~is_pink
    is_orange = chrom & (hue > 8.0) & (hue <= 21.0) & ~is_brown & ~is_peach

    is_gold = chrom & (hue > 18.0) & (hue <= 32.0) & (l_ch >= 100.0) & (l_ch < 186.0) & (sat >= 55.0) & ~is_brown
    is_yellow = chrom & (hue > 21.0) & (hue <= 38.0) & (l_ch >= 160.0) & ~is_gold
    is_green = chrom & (hue > 38.0) & (hue <= 84.0)
    is_turquoise = chrom & (hue > 84.0) & (hue <= 102.0)
    is_blue = chrom & (hue > 102.0) & (hue <= 132.0)
    is_purple = chrom & (hue > 132.0) & (hue < 158.0) & ~is_pink

    counts["Piros"] = float(np.sum(is_red)) / total
    counts["Bordó"] = float(np.sum(is_bordo)) / total
    counts["Rózsaszín"] = float(np.sum(is_pink)) / total
    counts["Barack"] = float(np.sum(is_peach)) / total
    counts["Narancs"] = float(np.sum(is_orange)) / total
    counts["Citrom"] = float(np.sum(is_yellow)) / total
    counts["Arany"] = float(np.sum(is_gold)) / total
    counts["Zöld"] = float(np.sum(is_green)) / total
    counts["Türkiz"] = float(np.sum(is_turquoise)) / total
    counts["Kék"] = float(np.sum(is_blue)) / total
    counts["Lila"] = float(np.sum(is_purple)) / total
    counts["Barna"] = float(np.sum(is_brown)) / total
    return counts


def extract_dominant_colors(
    im_bgr_256: np.ndarray,
    fg_mask: np.ndarray,
    max_colors: int = 3,
) -> tuple[list[str], dict[str, float]]:
    """Return top Hungarian dominant color names and full color share map."""
    lab_full = cv2.cvtColor(im_bgr_256, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv_full = cv2.cvtColor(im_bgr_256, cv2.COLOR_BGR2HSV)
    shares = _classify_pixels_hu(lab_full[fg_mask], hsv_full[fg_mask])

    candidates: list[tuple[str, float, float]] = []
    for name, share in shares.items():
        if name in _CHROMATIC_COLOR_NAMES:
            if share >= 0.035:
                # Slight boost for salient motif colors on white/neutral paper.
                candidates.append((name, share, share * 1.35))
        else:
            if name == "Fehér" and share >= 0.25:
                candidates.append((name, share, share))
            elif name == "Fekete" and share >= 0.12:
                candidates.append((name, share, share))
            elif name in {"Drapp", "Ezüst"} and share >= 0.18:
                candidates.append((name, share, share * 0.9))

    candidates.sort(key=lambda item: -item[2])
    top_names = [c[0] for c in candidates[:max_colors]]
    if not top_names and shares:
        best = max(shares.items(), key=lambda kv: kv[1])[0]
        top_names = [best]
    return top_names, shares


def _estimate_paper_base_lab(lab: np.ndarray, fg_mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Estimate background paper Lab from modal low-gradient foreground pixels."""
    l_ch = lab[:, :, 0]
    gx = cv2.Sobel(l_ch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(l_ch, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)

    fg_grad = grad[fg_mask]
    if fg_grad.size < 100:
        pts = lab[fg_mask]
        return np.median(pts, axis=0).astype(np.float32), float(np.std(pts[:, 0]))

    low_thr = float(np.percentile(fg_grad, 45))
    flat_mask = fg_mask & (grad <= max(low_thr, 8.0))
    pts = lab[flat_mask]
    if pts.shape[0] < 100:
        pts = lab[fg_mask]

    # Pick the dominant brightness mode using a 16-bin L histogram so light paper beats dark ink.
    hist, edges = np.histogram(pts[:, 0], bins=16, range=(0.0, 256.0))
    mode_bin = int(np.argmax(hist))
    lo, hi = float(edges[mode_bin]), float(edges[mode_bin + 1])
    mode_pts = pts[(pts[:, 0] >= max(0.0, lo - 8.0)) & (pts[:, 0] <= min(255.0, hi + 8.0))]
    if mode_pts.shape[0] < 40:
        l80 = float(np.percentile(pts[:, 0], 80))
        mode_pts = pts[np.abs(pts[:, 0] - l80) <= 14.0]
    if mode_pts.shape[0] < 20:
        mode_pts = pts

    base = np.median(mode_pts, axis=0).astype(np.float32)
    l_std = float(np.std(lab[fg_mask, 0]))
    return base, l_std


def _compute_ink_map(
    im_bgr_256: np.ndarray,
    fg_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute perceptual ink mask (float32 0/1) and delta-E map relative to paper base."""
    blur = cv2.GaussianBlur(im_bgr_256, (3, 3), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    base, _l_std = _estimate_paper_base_lab(lab, fg_mask)
    de = np.sqrt(
        (lab[:, :, 0] - base[0]) ** 2
        + 1.6 * ((lab[:, :, 1] - base[1]) ** 2 + (lab[:, :, 2] - base[2]) ** 2)
    )

    h, w = de.shape
    # Suppress the very thin central cross fold crease so solid napkins don't false-trigger.
    ink = (de > 18.0) & fg_mask
    y0, y1 = int(0.475 * h), int(0.525 * h)
    x0, x1 = int(0.475 * w), int(0.525 * w)
    # Only suppress crease luminance when chroma difference is very small (paper shadow).
    d_ab = np.hypot(lab[:, :, 1] - base[1], lab[:, :, 2] - base[2])
    fold_shadow = np.zeros((h, w), dtype=bool)
    fold_shadow[y0:y1, :] = d_ab[y0:y1, :] < 12.0
    fold_shadow[:, x0:x1] = fold_shadow[:, x0:x1] | (d_ab[:, x0:x1] < 12.0)
    ink = ink & (~(fold_shadow & (de < 34.0)))

    total_ink_ratio = float(np.sum(ink)) / max(float(np.sum(fg_mask)), 1.0)
    return ink.astype(np.float32), de.astype(np.float32), base, total_ink_ratio


def _d4_pair_similarity(qa: np.ndarray, qb: np.ndarray) -> float:
    """Best D4-invariant similarity in [0, 1] between two normalized 48x48 Lab quadrant patches."""
    best = 0.0
    transforms = (
        qb,
        np.rot90(qb, 1),
        np.rot90(qb, 2),
        np.rot90(qb, 3),
        np.fliplr(qb),
        np.flipud(qb),
        qb.transpose(1, 0, 2),
        np.rot90(qb, 2).transpose(1, 0, 2),
    )
    for cand in transforms:
        diff = float(np.mean(np.linalg.norm(qa - cand, axis=2)))
        score = max(0.0, 1.0 - diff / 42.0)
        if score > best:
            best = score
    return best


def _quadrant_seam_continuity(lab: np.ndarray) -> float:
    """Measure how smoothly edges continue across the horizontal/vertical midline (4F)."""
    h, w = lab.shape[:2]
    my, mx = h // 2, w // 2
    # Compare strips just inside and just outside the fold midline (skipping 4 px crease).
    dh = float(np.mean(np.linalg.norm(lab[my - 10 : my - 4, 16 : w - 16] - lab[my + 4 : my + 10, 16 : w - 16], axis=2)))
    dv = float(np.mean(np.linalg.norm(lab[16 : h - 16, mx - 10 : mx - 4] - lab[16 : h - 16, mx + 4 : mx + 10], axis=2)))
    # Ink variance along seam tells us whether there's actually a continuous picture vs blank paper.
    seam_std = float(np.std(lab[my - 12 : my + 12, mx - 12 : mx + 12, :]))
    if seam_std < 8.0:
        return 0.0
    return float(np.clip(1.0 - (0.5 * (dh + dv)) / 36.0, 0.0, 1.0))


def analyze_matrix_and_border(
    im_bgr_256: np.ndarray,
    fg_mask: np.ndarray,
    shape: NapkinShape,
) -> dict[str, Any]:
    """Determine Hungarian symmetry code and V/N + T/Æ border code for non-shaped napkins."""
    if shape == NapkinShape.SHAPED:
        return {
            "symmetry": "",
            "symmetry_confidence": 0.0,
            "has_edge": False,
            "has_corner": False,
            "has_center": False,
            "border_code": "",
            "border_confidence": 0.0,
            "total_ink_ratio": 0.0,
        }

    h, w = im_bgr_256.shape[:2]
    ink, _de, _base, total_ink = _compute_ink_map(im_bgr_256, fg_mask)

    # Quadrant ink coverage (TL=0, TR=1, BR=2, BL=3).
    pad = 8
    my, mx = h // 2, w // 2
    q_inks = [
        float(np.mean(ink[pad : my - 6, pad : mx - 6])),
        float(np.mean(ink[pad : my - 6, mx + 6 : w - pad])),
        float(np.mean(ink[my + 6 : h - pad, mx + 6 : w - pad])),
        float(np.mean(ink[my + 6 : h - pad, pad : mx - 6])),
    ]

    # Spatial zone coverage (matching mother's definitions: szél, sarok, teljes).
    corners = [
        ink[4:56, 4:56],
        ink[4:56, w - 56 : w - 4],
        ink[h - 56 : h - 4, w - 56 : w - 4],
        ink[h - 56 : h - 4, 4:56],
    ]
    edges = [
        ink[4:42, 68:118],
        ink[4:42, w - 118 : w - 68],
        ink[h - 42 : h - 4, 68:118],
        ink[h - 42 : h - 4, w - 118 : w - 68],
        ink[68:118, 4:42],
        ink[h - 118 : h - 68, 4:42],
        ink[68:118, w - 42 : w - 4],
        ink[h - 118 : h - 68, w - 42 : w - 4],
    ]
    centers = [
        ink[60:116, 60:116],
        ink[60:116, w - 116 : w - 60],
        ink[h - 116 : h - 60, 60:116],
        ink[h - 116 : h - 60, w - 116 : w - 60],
    ]
    corner_cov = float(np.max([np.mean(c) for c in corners]))
    edge_cov = float(np.mean([np.mean(e) for e in edges]))
    center_cov = float(np.mean([np.mean(m) for m in centers]))

    # Solid / egyszínű check.
    if total_ink < 0.015 and max(q_inks) < 0.025:
        return {
            "symmetry": SymmetryPattern.SOLID.value,
            "symmetry_confidence": 0.90,
            "has_edge": False,
            "has_corner": False,
            "has_center": False,
            "border_code": BorderCode.NN_EMPTY.value,
            "border_confidence": 0.90,
            "total_ink_ratio": total_ink,
        }

    # Border / corner / center classification.
    has_corner = corner_cov >= 0.08
    has_center = center_cov >= 0.035

    # Distinguish a true framed border (V) from an all-over pattern touching the edges (NNT):
    # a true edge border has high edge density OR elevated edge density relative to center.
    if has_center:
        has_edge = edge_cov >= 0.22 and (
            edge_cov >= center_cov * 1.45 or abs(edge_cov - center_cov) >= 0.14
        )
        # Also detect strong dark/colored uniform border frame along all 4 outer strips.
        outer_strip = float(
            np.mean(
                [
                    np.mean(ink[2:18, 24 : w - 24]),
                    np.mean(ink[h - 18 : h - 2, 24 : w - 24]),
                    np.mean(ink[24 : h - 24, 2:18]),
                    np.mean(ink[24 : h - 24, w - 18 : w - 2]),
                ]
            )
        )
        if outer_strip >= 0.35 and outer_strip > center_cov * 1.35:
            has_edge = True
        # When corners carry concentrated motifs and edges are light (like napkin1.jpg), keep V=False.
        if has_corner and edge_cov < 0.20 and corner_cov > edge_cov * 2.5:
            has_edge = False
    else:
        has_edge = edge_cov >= 0.07

    if not has_edge and not has_corner and not has_center:
        if total_ink >= 0.015:
            has_center = True

    border_code = f"{'V' if has_edge else 'N'}{'V' if has_corner else 'N'}{'T' if has_center else 'Æ'}"
    border_conf = 0.72 if (has_corner or has_edge or has_center) else 0.50

    # Active quadrants for partial-sided patterns.
    active_thr = max(0.025, 0.18 * max(q_inks))
    active = [i for i, cov in enumerate(q_inks) if cov >= active_thr]
    n_active = len(active)

    if n_active == 0:
        return {
            "symmetry": SymmetryPattern.SOLID.value,
            "symmetry_confidence": 0.85,
            "has_edge": False,
            "has_corner": False,
            "has_center": False,
            "border_code": BorderCode.NN_EMPTY.value,
            "border_confidence": 0.85,
            "total_ink_ratio": total_ink,
        }
    if n_active == 1:
        return {
            "symmetry": SymmetryPattern.ONE_SIDED.value,
            "symmetry_confidence": 0.84,
            "has_edge": has_edge,
            "has_corner": has_corner,
            "has_center": has_center,
            "border_code": border_code,
            "border_confidence": border_conf,
            "total_ink_ratio": total_ink,
        }
    if n_active == 2:
        is_diag = (set(active) == {0, 2}) or (set(active) == {1, 3})
        return {
            "symmetry": (
                SymmetryPattern.TWO_SIDED_DIAG.value
                if is_diag
                else SymmetryPattern.TWO_SIDED_ADJ.value
            ),
            "symmetry_confidence": 0.82,
            "has_edge": has_edge,
            "has_corner": has_corner,
            "has_center": has_center,
            "border_code": border_code,
            "border_confidence": border_conf,
            "total_ink_ratio": total_ink,
        }
    if n_active == 3:
        return {
            "symmetry": SymmetryPattern.THREE_SIDED.value,
            "symmetry_confidence": 0.80,
            "has_edge": has_edge,
            "has_corner": has_corner,
            "has_center": has_center,
            "border_code": border_code,
            "border_confidence": border_conf,
            "total_ink_ratio": total_ink,
        }

    # All 4 quadrants active: normalize mild lighting falloff per quadrant before D4 matching.
    blur = cv2.GaussianBlur(im_bgr_256, (5, 5), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    raw_qs = [
        lab[pad : my - 6, pad : mx - 6],
        np.fliplr(lab[pad : my - 6, mx + 6 : w - pad]),
        np.flipud(np.fliplr(lab[my + 6 : h - pad, mx + 6 : w - pad])),
        np.flipud(lab[my + 6 : h - pad, pad : mx - 6]),
    ]
    # Center-align L channel of each quadrant against global median so lamp gradients don't fake 3+1.
    global_l_med = float(np.median(lab[:, :, 0]))
    norm_qs: list[np.ndarray] = []
    for q in raw_qs:
        q_small = cv2.resize(q, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
        q_l_med = float(np.median(q_small[:, :, 0]))
        if abs(q_l_med - global_l_med) < 28.0:
            q_small[:, :, 0] = np.clip(q_small[:, :, 0] + 0.65 * (global_l_med - q_l_med), 0.0, 255.0)
        norm_qs.append(q_small)

    # Also compare ink-pattern binary similarity for robustness against shadows on white napkins.
    ink_qs = [
        cv2.resize(ink[pad : my - 6, pad : mx - 6], (48, 48), interpolation=cv2.INTER_AREA),
        cv2.resize(np.fliplr(ink[pad : my - 6, mx + 6 : w - pad]), (48, 48), interpolation=cv2.INTER_AREA),
        cv2.resize(
            np.flipud(np.fliplr(ink[my + 6 : h - pad, mx + 6 : w - pad])),
            (48, 48),
            interpolation=cv2.INTER_AREA,
        ),
        cv2.resize(np.flipud(ink[my + 6 : h - pad, pad : mx - 6]), (48, 48), interpolation=cv2.INTER_AREA),
    ]

    pair_sim: dict[tuple[int, int], float] = {}
    for i in range(4):
        for j in range(i + 1, 4):
            color_sim = _d4_pair_similarity(norm_qs[i], norm_qs[j])
            # Ink-correlation check in D4
            ink_best = 0.0
            for cand in (
                ink_qs[j],
                np.rot90(ink_qs[j], 1),
                np.rot90(ink_qs[j], 2),
                np.rot90(ink_qs[j], 3),
                np.fliplr(ink_qs[j]),
                np.flipud(ink_qs[j]),
                ink_qs[j].T,
                np.rot90(ink_qs[j], 2).T,
            ):
                ink_diff = float(np.mean(np.abs(ink_qs[i] - cand)))
                sc = max(0.0, 1.0 - ink_diff / 0.45)
                if sc > ink_best:
                    ink_best = sc
            pair_sim[(i, j)] = 0.72 * color_sim + 0.28 * ink_best

    # Dynamic match threshold based on pair similarity distribution.
    match_thr = 0.68
    adj = {i: set() for i in range(4)}
    for (i, j), s in pair_sim.items():
        if s >= match_thr:
            adj[i].add(j)
            adj[j].add(i)

    # Connected components of matching quadrants.
    visited: set[int] = set()
    groups: list[list[int]] = []
    for i in range(4):
        if i in visited:
            continue
        stack = [i]
        comp: list[int] = []
        visited.add(i)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        groups.append(sorted(comp))

    sizes = sorted((len(g) for g in groups), reverse=True)
    min_pair = min(pair_sim.values())
    mean_pair = float(np.mean(list(pair_sim.values())))
    seam_cont = _quadrant_seam_continuity(lab)

    if sizes == [4] or (min_pair >= 0.62 and mean_pair >= 0.72):
        sym = SymmetryPattern.FOUR_SAME.value
        sym_conf = float(np.clip(0.55 + 0.40 * mean_pair, 0.55, 0.96))
    elif sizes == [3, 1]:
        sym = SymmetryPattern.THREE_PLUS_ONE.value
        sym_conf = 0.78
    elif sizes == [2, 2]:
        g0 = set(groups[0])
        is_diag = (g0 == {0, 2}) or (g0 == {1, 3})
        sym = (
            SymmetryPattern.TWO_TWO_DIAG.value
            if is_diag
            else SymmetryPattern.TWO_TWO_ADJ.value
        )
        sym_conf = 0.80
    elif sizes == [2, 1, 1]:
        sym = SymmetryPattern.TWO_ONE_ONE.value
        sym_conf = 0.70
    elif seam_cont >= 0.55:
        sym = SymmetryPattern.FOUR_CONT.value
        sym_conf = float(np.clip(0.55 + 0.35 * seam_cont, 0.55, 0.85))
    else:
        sym = SymmetryPattern.FOUR_DIFF.value
        sym_conf = 0.72

    return {
        "symmetry": sym,
        "symmetry_confidence": sym_conf,
        "has_edge": has_edge,
        "has_corner": has_corner,
        "has_center": has_center,
        "border_code": border_code,
        "border_confidence": border_conf,
        "total_ink_ratio": total_ink,
    }


def _max_axis_autocorr_2d(gray_inner: np.ndarray, axis: int) -> tuple[float, float]:
    """Return (max_pos_corr, min_neg_corr) for shifts along one image axis (0=Y, 1=X)."""
    g = gray_inner.astype(np.float32) - float(np.mean(gray_inner))
    if float(np.sum(g * g)) < 1e-3:
        return 0.0, 0.0
    h, w = g.shape
    hi = min(80, (h if axis == 0 else w) // 2)
    best_pos = 0.0
    best_neg = 0.0
    for lag in range(10, hi, 2):
        if axis == 0:
            a, b = g[lag:, :], g[:-lag, :]
        else:
            a, b = g[:, lag:], g[:, :-lag]
        denom = float(math.sqrt(float(np.sum(a * a)) * float(np.sum(b * b))))
        if denom < 1e-3:
            continue
        val = float(np.sum(a * b)) / denom
        if val > best_pos:
            best_pos = val
        if val < best_neg:
            best_neg = val
    return best_pos, best_neg


def detect_themes_and_patterns(
    im_bgr_256: np.ndarray,
    fg_mask: np.ndarray,
    dominant_colors: list[str],
    color_shares: dict[str, float],
    shape: NapkinShape,
    total_ink_ratio: float,
) -> list[SuggestedTag]:
    """Detect geometric patterns and palette-prior Hungarian theme tags offline."""
    suggestions: dict[str, SuggestedTag] = {}

    def _add(name: str, conf: float, category: str = "theme") -> None:
        clamped = float(np.clip(conf, 0.0, 0.99))
        if clamped < 0.35:
            return
        prev = suggestions.get(name)
        if prev is None or clamped > prev.confidence:
            suggestions[name] = SuggestedTag(name=name, confidence=clamped, category=category)

    # Color tags (top dominant colors always useful for quick search).
    for idx, cname in enumerate(dominant_colors):
        share = color_shares.get(cname, 0.0)
        conf = max(0.55, min(0.92, 0.60 + share * 0.50 - idx * 0.06))
        _add(cname, conf, category="color")

    # Solid napkin check.
    ink, _de, _base, measured_ink = _compute_ink_map(im_bgr_256, fg_mask)
    ink_ratio = total_ink_ratio if shape != NapkinShape.SHAPED and total_ink_ratio > 0 else measured_ink
    if shape != NapkinShape.SHAPED and ink_ratio < 0.015:
        _add("Egyszínű", 0.92, category="pattern")
        return sorted(suggestions.values(), key=lambda t: -t.confidence)

    # 1. Stripes (Csíkos) & Checkered (Kockás) from 2D axis autocorrelation + orthogonal edges.
    if shape != NapkinShape.SHAPED:
        gray = cv2.cvtColor(im_bgr_256, cv2.COLOR_BGR2GRAY).astype(np.float32)
        inner = gray[40:216, 40:216]
        gx = cv2.Sobel(inner, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(inner, cv2.CV_32F, 0, 1, ksize=3)
        agx = np.abs(gx)
        agy = np.abs(gy)
        h_edge = float(np.mean((agy > 25.0) & (agx < 10.0)))
        v_edge = float(np.mean((agx > 25.0) & (agy < 10.0)))

        ac_y_pos, _ac_y_neg = _max_axis_autocorr_2d(inner, axis=0)
        ac_x_pos, _ac_x_neg = _max_axis_autocorr_2d(inner, axis=1)

        if ac_y_pos >= 0.55 and ac_x_pos >= 0.55 and h_edge >= 0.04 and v_edge >= 0.04:
            _add("Kockás", min(0.92, 0.55 + 0.35 * min(ac_y_pos, ac_x_pos)), category="pattern")
        elif (
            (ac_y_pos >= 0.55 and h_edge >= 0.04 and v_edge < 0.02)
            or (ac_x_pos >= 0.55 and v_edge >= 0.04 and h_edge < 0.02)
        ):
            peak = max(ac_y_pos if h_edge > v_edge else 0.0, ac_x_pos if v_edge >= h_edge else 0.0)
            _add("Csíkos", min(0.90, 0.55 + 0.35 * peak), category="pattern")
        else:
            # Check diagonal stripes via Sobel gradient orientation coherence.
            mag = np.hypot(gx, gy)
            strong = mag > 22.0
            if int(np.sum(strong)) > 800:
                ang = np.arctan2(gy[strong], gx[strong])
                coh = float(
                    math.hypot(float(np.mean(np.cos(2.0 * ang))), float(np.mean(np.sin(2.0 * ang))))
                )
                if coh >= 0.72:
                    _add("Csíkos", min(0.84, 0.52 + 0.30 * coh), category="pattern")

    # 2. Connected-component motif analysis for Polka dots (Pöttyös) and Stars (Csillag).
    ink_u8 = (ink * 255.0).astype(np.uint8)
    contours, _ = cv2.findContours(ink_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    dot_count = 0
    star_count = 0
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < 16.0 or area > 1600.0:
            continue
        per = max(float(cv2.arcLength(c, True)), 1.0)
        hull_area = max(float(cv2.contourArea(cv2.convexHull(c))), 1.0)
        solidity = area / hull_area
        circularity = (4.0 * math.pi * area) / (per * per)
        approx = cv2.approxPolyDP(c, 0.03 * per, True)

        if circularity >= 0.72 and solidity >= 0.88:
            dot_count += 1
        elif 0.35 <= solidity <= 0.82 and circularity < 0.65 and len(approx) >= 5:
            star_count += 1

    if star_count >= 5:
        _add("Csillag", min(0.92, 0.60 + min(star_count, 25) * 0.013), category="theme")
    if dot_count >= 8 and star_count < dot_count:
        _add("Pöttyös", min(0.90, 0.58 + min(dot_count, 25) * 0.012), category="pattern")

    # 3. Palette + shape motif priors (tuned conservatively for Hungarian napkin taxonomy).
    yellow_s = color_shares.get("Citrom", 0.0)
    green_s = color_shares.get("Zöld", 0.0)
    red_s = color_shares.get("Piros", 0.0) + color_shares.get("Bordó", 0.0)
    gold_s = color_shares.get("Arany", 0.0)
    orange_s = color_shares.get("Narancs", 0.0)
    black_s = color_shares.get("Fekete", 0.0)
    blue_s = color_shares.get("Kék", 0.0) + color_shares.get("Türkiz", 0.0)
    white_s = color_shares.get("Fehér", 0.0)
    pink_s = color_shares.get("Rózsaszín", 0.0) + color_shares.get("Lila", 0.0)

    if star_count >= 5 and (gold_s >= 0.025 or red_s >= 0.025 or green_s >= 0.025):
        _add("Karácsony", min(0.84, 0.58 + min(star_count, 20) * 0.012), category="theme")
    elif red_s >= 0.06 and green_s >= 0.04 and (gold_s >= 0.02 or white_s >= 0.20):
        _add("Karácsony", 0.58, category="theme")

    if yellow_s >= 0.14 and green_s >= 0.06:
        _add("Gyümölcs", 0.80 if shape == NapkinShape.SHAPED else 0.60, category="theme")
    elif red_s >= 0.08 and green_s >= 0.05 and shape == NapkinShape.SHAPED:
        _add("Gyümölcs", 0.62, category="theme")

    if green_s >= 0.07 and yellow_s < 0.14 and star_count < 5:
        _add("Levél", 0.50 if shape == NapkinShape.SHAPED else 0.44, category="theme")

    if pink_s >= 0.05 and green_s >= 0.04 and star_count < 5:
        _add("Virág", 0.56, category="theme")

    if orange_s >= 0.10 and black_s >= 0.08:
        _add("Halloween", 0.64, category="theme")

    if blue_s >= 0.10 and white_s >= 0.30 and star_count >= 3:
        _add("Hópihe", 0.60, category="theme")
        _add("Tél", 0.56, category="theme")

    ordered = sorted(suggestions.values(), key=lambda t: (-t.confidence, t.name))
    return ordered[:8]


def estimate_material(
    im_bgr_256: np.ndarray,
    fg_mask: np.ndarray,
) -> tuple[str, float]:
    """Conservative offline material heuristic ('R'/'N'/'T'), defaulting to 'T' (Tissou)."""
    lab = cv2.cvtColor(im_bgr_256, cv2.COLOR_BGR2LAB).astype(np.float32)
    pts = lab[fg_mask]
    if pts.shape[0] < 100:
        return "T", 0.45

    base, _l_std = _estimate_paper_base_lab(lab, fg_mask)
    # Aged warm yellowed paper base with low chroma saturation.
    if 160.0 <= base[0] <= 228.0 and (base[2] - 128.0) >= 13.0 and (base[1] - 128.0) <= 6.0:
        if float(np.percentile(pts[:, 0], 95)) - float(np.percentile(pts[:, 0], 5)) < 85.0:
            return "R", 0.52

    # Check high-frequency embossing micro-texture near the outer border frame.
    gray = cv2.cvtColor(im_bgr_256, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    rim = np.zeros_like(fg_mask)
    rim[4:22, :] = True
    rim[-22:-4, :] = True
    rim[:, 4:22] = True
    rim[:, -22:-4] = True
    rim_var = float(np.var(lap[rim & fg_mask])) if np.any(rim & fg_mask) else 0.0
    if rim_var >= 280.0:
        return "T", 0.58

    return "T", 0.48


def compute_visual_embedding(
    im_bgr_256: np.ndarray,
    fg_mask: np.ndarray,
) -> list[float]:
    """Compute a compact 96-dim L2-normalized visual descriptor for online k-NN similarity."""
    lab = cv2.cvtColor(im_bgr_256, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(im_bgr_256, cv2.COLOR_BGR2HSV)
    pts_lab = lab[fg_mask]
    pts_hsv = hsv[fg_mask]

    # 1. Color histograms (48 dims): H (16), S (8), L (8), a (8), b (8)
    h_hist, _ = np.histogram(pts_hsv[:, 0], bins=16, range=(0, 180))
    s_hist, _ = np.histogram(pts_hsv[:, 1], bins=8, range=(0, 256))
    l_hist, _ = np.histogram(pts_lab[:, 0], bins=8, range=(0, 256))
    a_hist, _ = np.histogram(pts_lab[:, 1], bins=8, range=(64, 192))
    b_hist, _ = np.histogram(pts_lab[:, 2], bins=8, range=(64, 192))

    def _norm_hist(hist: np.ndarray) -> np.ndarray:
        arr = hist.astype(np.float32)
        return arr / max(float(np.sum(arr)), 1.0)

    # 2. Rotation-invariant radial luminance & edge profile (24 dims: 12 rings x 2)
    gray = cv2.cvtColor(im_bgr_256, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grad = np.hypot(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3),
    )
    yy, xx = np.mgrid[0:256, 0:256]
    rr = np.hypot((xx - 127.5) / 127.5, (yy - 127.5) / 127.5)
    radial_feats: list[float] = []
    for k in range(12):
        r0, r1 = k / 12.0, (k + 1) / 12.0
        ring_mask = (rr >= r0) & (rr < r1) & fg_mask
        if np.any(ring_mask):
            radial_feats.append(float(np.mean(gray[ring_mask])) / 255.0)
            radial_feats.append(float(np.mean(grad[ring_mask])) / 255.0)
        else:
            radial_feats.extend([0.0, 0.0])

    # 3. Edge orientation & spatial quadrant mean summary (24 dims)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    ang = (np.arctan2(gy, gx) + math.pi) % math.pi  # [0..pi)
    ang_hist, _ = np.histogram(ang[fg_mask], bins=8, range=(0.0, math.pi), weights=grad[fg_mask])
    ang_vec = _norm_hist(ang_hist)

    # Corner/edge/center/mid stats (4 zones x 4 stats = 16 dims)
    zones = [
        lab[4:56, 4:56],
        lab[4:42, 72:184],
        lab[72:184, 72:184],
        lab[48:208, 48:208],
    ]
    zone_feats: list[float] = []
    for z in zones:
        zone_feats.extend(
            [
                float(np.mean(z[:, :, 0])) / 255.0,
                float(np.std(z[:, :, 0])) / 128.0,
                float(np.mean(z[:, :, 1]) - 128.0) / 64.0,
                float(np.mean(z[:, :, 2]) - 128.0) / 64.0,
            ]
        )

    vec = np.concatenate(
        [
            _norm_hist(h_hist) * 1.4,
            _norm_hist(s_hist) * 1.0,
            _norm_hist(l_hist) * 0.9,
            _norm_hist(a_hist) * 1.1,
            _norm_hist(b_hist) * 1.1,
            np.asarray(radial_feats, dtype=np.float32) * 0.65,
            ang_vec * 0.9,
            np.asarray(zone_feats, dtype=np.float32) * 0.55,
        ]
    ).astype(np.float32)
    assert vec.shape == (96,), f"Expected 96-dim embedding, got {vec.shape}"
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec.tolist()


class OnnxZeroShotBackend:
    """Optional zero-shot Hungarian tagger loading local SigLIP/CLIP ONNX weights."""

    def __init__(self, models_dir: str | Path = MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self._loaded = False
        self._available = False
        self._session: Any = None
        self._net: Any = None
        self._labels: list[str] = []
        self._text_embeds: np.ndarray | None = None
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> bool:
        with self._lock:
            if self._loaded:
                return self._available
            self._loaded = True
            model_path = self.models_dir / "siglip_vision.onnx"
            prompts_path = self.models_dir / "siglip_hu_prompts.npz"
            if not model_path.is_file() or not prompts_path.is_file():
                return False
            try:
                data = np.load(str(prompts_path), allow_pickle=False)
                self._labels = [str(x) for x in data["labels"].tolist()]
                self._text_embeds = data["embeddings"].astype(np.float32)
                try:
                    import onnxruntime as ort  # type: ignore[import-not-found]

                    self._session = ort.InferenceSession(
                        str(model_path), providers=["CPUExecutionProvider"]
                    )
                except Exception:
                    self._net = cv2.dnn.readNetFromONNX(str(model_path))
                self._available = True
            except Exception:
                self._available = False
            return self._available

    def predict(self, image_bgr: np.ndarray, top_k: int = 5) -> list[SuggestedTag]:
        if not self._ensure_loaded() or self._text_embeds is None:
            return []
        rgb = cv2.cvtColor(cv2.resize(image_bgr, (224, 224)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        std = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        chw = ((rgb - mean) / std).transpose(2, 0, 1)[None, ...]
        try:
            if self._session is not None:
                input_name = self._session.get_inputs()[0].name
                img_emb = np.asarray(self._session.run(None, {input_name: chw})[0], dtype=np.float32).reshape(-1)
            else:
                self._net.setInput(chw)
                img_emb = np.asarray(self._net.forward(), dtype=np.float32).reshape(-1)
            img_emb /= max(float(np.linalg.norm(img_emb)), 1e-6)
            logits = (self._text_embeds @ img_emb) * 10.0
            probs = 1.0 / (1.0 + np.exp(-logits))
            order = np.argsort(-probs)[:top_k]
            return [
                SuggestedTag(name=self._labels[int(i)], confidence=float(probs[int(i)]), category="zeroshot")
                for i in order
                if float(probs[int(i)]) >= 0.35
            ]
        except Exception:
            return []


class NapkinClassifier:
    """Offline Hungarian napkin classifier combining CV analysis and optional ONNX zero-shot."""

    def __init__(self, models_dir: str | Path = MODELS_DIR) -> None:
        self._onnx = OnnxZeroShotBackend(models_dir=models_dir)

    def classify(
        self,
        image_bgr: np.ndarray,
        shape: NapkinShape | str = NapkinShape.RECTANGULAR,
    ) -> NapkinClassification:
        if image_bgr is None or image_bgr.size == 0:
            return NapkinClassification()

        parsed_shape = _coerce_shape(shape)
        im_256 = cv2.resize(image_bgr, (256, 256), interpolation=cv2.INTER_AREA)
        fg_mask = compute_foreground_mask(im_256, parsed_shape)
        dominant_colors, color_shares = extract_dominant_colors(im_256, fg_mask)
        matrix = analyze_matrix_and_border(im_256, fg_mask, parsed_shape)
        tags = detect_themes_and_patterns(
            im_256,
            fg_mask,
            dominant_colors,
            color_shares,
            parsed_shape,
            total_ink_ratio=float(matrix["total_ink_ratio"]),
        )
        material, mat_conf = estimate_material(im_256, fg_mask)
        embedding = compute_visual_embedding(im_256, fg_mask)

        engine = "cv"
        zs_tags = self._onnx.predict(image_bgr, top_k=5)
        if zs_tags:
            engine = "cv+onnx"
            merged: dict[str, SuggestedTag] = {t.name: t for t in tags}
            for zt in zs_tags:
                existing = merged.get(zt.name)
                if existing is None or zt.confidence > existing.confidence:
                    merged[zt.name] = zt
            tags = sorted(merged.values(), key=lambda t: (-t.confidence, t.name))[:8]

        return NapkinClassification(
            material=material,
            material_confidence=mat_conf,
            symmetry=str(matrix["symmetry"]),
            symmetry_confidence=float(matrix["symmetry_confidence"]),
            has_edge=bool(matrix["has_edge"]),
            has_corner=bool(matrix["has_corner"]),
            has_center=bool(matrix["has_center"]),
            border_code=str(matrix["border_code"]),
            border_confidence=float(matrix["border_confidence"]),
            suggested_tags=tags,
            dominant_colors=dominant_colors,
            embedding=embedding,
            similar_napkin_ids=[],
            engine=engine,
        )
