from __future__ import annotations

from collections import OrderedDict
import threading
from typing import Any

import cv2
import numpy as np

from szalvetatar.storage.media_store import MediaStore
from szalvetatar.storage.repository import CatalogRepository
from szalvetatar.vision.dedup import (
    compute_rotation_hashes,
    min_hamming_distances_u64,
    structural_similarity_4rot,
)

_MAX_THUMB_CACHE = 256


class CatalogDedupIndex:
    """Two-stage rotation-invariant duplicate detector for 10k+ napkins."""

    def __init__(
        self,
        repo: CatalogRepository,
        media: MediaStore,
        max_phash_dist: int = 22,
        max_chash_dist: int = 20,
        top_candidates: int = 12,
        default_threshold: float = 0.82,
    ) -> None:
        self.repo = repo
        self.media = media
        self.max_phash_dist = int(max_phash_dist)
        self.max_chash_dist = int(max_chash_dist)
        self.top_candidates = max(1, int(top_candidates))
        self.default_threshold = float(default_threshold)

        self._lock = threading.Lock()
        self._dirty = True
        self._p_matrix: np.ndarray = np.empty((0, 4), dtype=np.uint64)
        self._c_matrix: np.ndarray = np.empty((0, 4), dtype=np.uint64)
        self._meta: list[dict[str, Any]] = []
        self._thumb_cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def invalidate(self) -> None:
        with self._lock:
            self._dirty = True

    def _ensure_loaded_locked(self) -> None:
        if not self._dirty:
            return
        rows = self.repo.list_hashes_with_metadata()
        if not rows:
            self._p_matrix = np.empty((0, 4), dtype=np.uint64)
            self._c_matrix = np.empty((0, 4), dtype=np.uint64)
            self._meta = []
        else:
            self._p_matrix = np.array([r["p_hashes"] for r in rows], dtype=np.uint64)
            self._c_matrix = np.array([r["c_hashes"] for r in rows], dtype=np.uint64)
            self._meta = rows
        self._dirty = False

    def _get_candidate_image(self, meta: dict[str, Any]) -> np.ndarray | None:
        nid = int(meta["napkin_id"])
        with self._lock:
            cached = self._thumb_cache.get(nid)
            if cached is not None:
                self._thumb_cache.move_to_end(nid)
                return cached

        for key in ("thumbnail_path", "cropped_path"):
            rel = str(meta.get(key) or "")
            if not rel:
                continue
            try:
                path = self.media.resolve_path(rel)
            except ValueError:
                continue
            if not path.is_file():
                continue
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is not None:
                small = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
                with self._lock:
                    self._thumb_cache[nid] = small
                    self._thumb_cache.move_to_end(nid)
                    while len(self._thumb_cache) > _MAX_THUMB_CACHE:
                        self._thumb_cache.popitem(last=False)
                return small
        return None

    def index_napkin_image(
        self,
        napkin_id: int,
        image_bgr: np.ndarray,
        shape: str = "szögletes",
    ) -> tuple[list[int], list[int]]:
        p_hashes, c_hashes = compute_rotation_hashes(image_bgr, shape=shape)
        self.repo.upsert_hashes(napkin_id, p_hashes, c_hashes)
        small = cv2.resize(image_bgr, (128, 128), interpolation=cv2.INTER_AREA)
        with self._lock:
            self._thumb_cache[int(napkin_id)] = small
            self._thumb_cache.move_to_end(int(napkin_id))
            while len(self._thumb_cache) > _MAX_THUMB_CACHE:
                self._thumb_cache.popitem(last=False)
            self._dirty = True
        return p_hashes, c_hashes

    def backfill_missing(self, limit: int = 200) -> int:
        missing = self.repo.list_napkin_ids_missing_hashes(limit=limit)
        indexed = 0
        for row in missing:
            try:
                path = self.media.resolve_path(row["cropped_path"])
                if not path.is_file():
                    continue
                img = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                self.index_napkin_image(
                    int(row["id"]), img, shape=str(row.get("shape", "szögletes"))
                )
                indexed += 1
            except Exception:
                continue
        return indexed

    def find_duplicates(
        self,
        image_bgr: np.ndarray,
        shape: str = "szögletes",
        folded_width_cm: float | None = None,
        folded_height_cm: float | None = None,
        exclude_napkin_id: int | None = None,
        threshold: float | None = None,
        max_results: int = 8,
    ) -> list[dict[str, Any]]:
        min_sim = self.default_threshold if threshold is None else float(threshold)
        p_hashes, c_hashes = compute_rotation_hashes(image_bgr, shape=shape)

        with self._lock:
            self._ensure_loaded_locked()
            p_mat = self._p_matrix
            c_mat = self._c_matrix
            meta_list = list(self._meta)

        if p_mat.shape[0] == 0:
            return []

        p_dists = min_hamming_distances_u64(p_mat, p_hashes[0])
        c_dists = min_hamming_distances_u64(c_mat, c_hashes[0])

        q_max_mm: float | None = None
        if folded_width_cm is not None and folded_height_cm is not None:
            q_max_mm = max(float(folded_width_cm), float(folded_height_cm)) * 10.0

        # Stage 1: fast bitwise Hamming pre-filter across all 4 rotations
        mask = (p_dists <= self.max_phash_dist) & (c_dists <= self.max_chash_dist)
        cand_indices = np.nonzero(mask)[0]
        if cand_indices.size == 0:
            return []

        ranked: list[tuple[float, int, int, int]] = []
        for idx in cand_indices.tolist():
            m = meta_list[idx]
            nid = int(m["napkin_id"])
            if exclude_napkin_id is not None and nid == exclude_napkin_id:
                continue
            if q_max_mm is not None:
                c_max_mm = max(float(m["width_mm"]), float(m["height_mm"]))
                if abs(c_max_mm - q_max_mm) > 35.0:
                    continue
            score = float(p_dists[idx]) + 0.8 * float(c_dists[idx])
            ranked.append((score, idx, int(p_dists[idx]), int(c_dists[idx])))

        if not ranked:
            return []
        ranked.sort(key=lambda item: item[0])
        top = ranked[: self.top_candidates]

        # Stage 2: 4-rotation 48x48 CIE Lab structural + color verification
        matches: list[dict[str, Any]] = []
        for _score, idx, pd, cd in top:
            m = meta_list[idx]
            cand_img = self._get_candidate_image(m)
            if cand_img is None:
                continue
            sim = structural_similarity_4rot(
                image_bgr,
                cand_img,
                shape=shape,
                size=48,
            )
            if sim >= min_sim:
                matches.append(
                    {
                        "napkin_id": int(m["napkin_id"]),
                        "name": str(m.get("name") or ""),
                        "box_code": m.get("box_code"),
                        "size_category": str(m.get("size_category") or ""),
                        "width_mm": round(float(m.get("width_mm", 0.0)), 1),
                        "height_mm": round(float(m.get("height_mm", 0.0)), 1),
                        "material": str(m.get("material") or ""),
                        "quantity": int(m.get("quantity") or 1),
                        "thumbnail_path": str(m.get("thumbnail_path") or ""),
                        "cropped_path": str(m.get("cropped_path") or ""),
                        "similarity": round(float(sim), 3),
                        "phash_distance": pd,
                        "chash_distance": cd,
                    }
                )

        matches.sort(key=lambda item: (-item["similarity"], item["phash_distance"]))
        return matches[: max(1, max_results)]
