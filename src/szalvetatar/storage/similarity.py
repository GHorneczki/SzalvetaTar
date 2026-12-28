from __future__ import annotations

from collections import defaultdict
import threading
from typing import Any

import cv2
import numpy as np

from szalvetatar.config import CLASSIFY_KNN_MIN_SIM, CLASSIFY_KNN_TOP_K
from szalvetatar.models.taxonomy import normalize_border_code
from szalvetatar.storage.media_store import MediaStore
from szalvetatar.storage.repository import CatalogRepository
from szalvetatar.vision.classifier import NapkinClassifier, compute_foreground_mask, compute_visual_embedding


class CatalogSimilarityIndex:
    """Thread-safe in-memory cosine similarity index backed by SQLite napkin_embeddings."""

    def __init__(
        self,
        repo: CatalogRepository,
        media: MediaStore,
        classifier: NapkinClassifier | None = None,
        top_k: int = CLASSIFY_KNN_TOP_K,
        min_sim: float = CLASSIFY_KNN_MIN_SIM,
    ) -> None:
        self.repo = repo
        self.media = media
        self.classifier = classifier or NapkinClassifier()
        self.top_k = max(1, int(top_k))
        self.min_sim = float(min_sim)

        self._lock = threading.Lock()
        self._dirty = True
        self._ids: list[int] = []
        self._matrix: np.ndarray | None = None
        self._meta: list[dict[str, Any]] = []

    def invalidate(self) -> None:
        with self._lock:
            self._dirty = True

    def _ensure_loaded_locked(self) -> None:
        if not self._dirty:
            return
        rows = self.repo.list_embeddings_with_metadata()
        self._ids = []
        self._meta = []
        vecs: list[np.ndarray] = []
        expected_dim: int | None = None
        for r in rows:
            arr = np.asarray(r["embedding"], dtype=np.float32).reshape(-1)
            if arr.size == 0:
                continue
            if expected_dim is None:
                expected_dim = int(arr.size)
            elif arr.size != expected_dim:
                continue
            norm = float(np.linalg.norm(arr))
            if norm <= 1e-6:
                continue
            arr = arr / norm
            self._ids.append(int(r["napkin_id"]))
            self._meta.append(r)
            vecs.append(arr)
        self._matrix = np.vstack(vecs) if vecs else None
        self._dirty = False

    def index_napkin_image(
        self,
        napkin_id: int,
        image_bgr: np.ndarray,
        shape: str = "szögletes",
    ) -> list[float]:
        im_256 = cv2.resize(image_bgr, (256, 256), interpolation=cv2.INTER_AREA)
        fg_mask = compute_foreground_mask(im_256, shape)
        emb = compute_visual_embedding(im_256, fg_mask)
        self.repo.upsert_embedding(napkin_id, emb)
        self.invalidate()
        return emb

    def backfill_missing(self, limit: int = 100) -> int:
        missing = self.repo.list_napkin_ids_missing_embeddings(limit=limit)
        indexed = 0
        for row in missing:
            try:
                path = self.media.resolve_path(row["cropped_path"])
                if not path.is_file():
                    continue
                img = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                self.index_napkin_image(int(row["id"]), img, shape=str(row.get("shape", "szögletes")))
                indexed += 1
            except Exception:
                continue
        return indexed

    def enrich_classification(
        self,
        classification_dict: dict[str, Any],
        shape: str = "szögletes",
        exclude_napkin_id: int | None = None,
        strip_embedding: bool = True,
    ) -> dict[str, Any]:
        out = dict(classification_dict)
        raw_emb = out.get("embedding")
        if strip_embedding:
            out.pop("embedding", None)

        if not raw_emb or not isinstance(raw_emb, list):
            return out

        query = np.asarray(raw_emb, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(query))
        if q_norm <= 1e-6:
            return out
        query = query / q_norm

        with self._lock:
            self._ensure_loaded_locked()
            matrix = self._matrix
            ids = list(self._ids)
            meta = list(self._meta)

        if matrix is None or matrix.shape[1] != query.size:
            return out

        sims = matrix @ query
        candidates: list[tuple[float, int, dict[str, Any]]] = []
        for idx, sim in enumerate(sims.tolist()):
            nid = ids[idx]
            if exclude_napkin_id is not None and nid == exclude_napkin_id:
                continue
            if sim >= self.min_sim:
                candidates.append((float(sim), nid, meta[idx]))

        if not candidates:
            return out

        candidates.sort(key=lambda item: -item[0])
        top = candidates[: self.top_k]
        out["similar_napkin_ids"] = [nid for _sim, nid, _m in top]

        # Similarity-weighted tag, material, symmetry, and border votes.
        tag_weights: dict[str, float] = defaultdict(float)
        mat_weights: dict[str, float] = defaultdict(float)
        sym_weights: dict[str, float] = defaultdict(float)
        border_weights: dict[str, float] = defaultdict(float)
        total_w = 0.0

        for sim, _nid, m in top:
            w = max(0.0, sim) ** 2
            total_w += w
            for tag_name in m.get("tag_names", []):
                if tag_name:
                    tag_weights[tag_name] += w
            if m.get("material"):
                mat_weights[str(m["material"]).upper()] += w
            if shape != "figurás" and m.get("symmetry"):
                sym_weights[str(m["symmetry"])] += w
            if shape != "figurás" and m.get("border_code"):
                border_weights[str(m["border_code"])] += w

        if total_w <= 1e-6:
            return out

        # Merge / boost suggested tags.
        existing_tags: dict[str, dict[str, Any]] = {}
        for t in out.get("suggested_tags", []):
            existing_tags[str(t["name"])] = dict(t)

        for tag_name, w in sorted(tag_weights.items(), key=lambda kv: -kv[1])[:6]:
            ratio = w / total_w
            if ratio < 0.35:
                continue
            knn_conf = min(0.95, 0.50 + 0.45 * ratio)
            if tag_name in existing_tags:
                existing_tags[tag_name]["confidence"] = round(
                    min(0.98, max(float(existing_tags[tag_name]["confidence"]), knn_conf) + 0.06),
                    3,
                )
            else:
                existing_tags[tag_name] = {
                    "name": tag_name,
                    "confidence": round(knn_conf, 3),
                    "category": "similar",
                }

        out["suggested_tags"] = sorted(
            existing_tags.values(), key=lambda t: (-float(t["confidence"]), str(t["name"]))
        )[:8]

        # Progressive material learning when neighbors strongly agree.
        if mat_weights and total_w >= 1.4:
            best_mat, best_mw = max(mat_weights.items(), key=lambda kv: kv[1])
            mat_ratio = best_mw / total_w
            if mat_ratio >= 0.65:
                out["material"] = best_mat
                out["material_confidence"] = round(min(0.94, 0.52 + 0.40 * mat_ratio), 3)

        # Fill/boost symmetry and border codes when CV confidence was low.
        if shape != "figurás":
            if sym_weights and float(out.get("symmetry_confidence", 0.0)) < 0.65:
                best_sym, best_sw = max(sym_weights.items(), key=lambda kv: kv[1])
                if best_sw / total_w >= 0.65:
                    out["symmetry"] = best_sym
                    out["symmetry_confidence"] = round(
                        min(0.90, 0.55 + 0.30 * (best_sw / total_w)), 3
                    )
            if border_weights and float(out.get("border_confidence", 0.0)) < 0.65:
                best_b, best_bw = max(border_weights.items(), key=lambda kv: kv[1])
                if best_bw / total_w >= 0.65:
                    try:
                        norm_b = normalize_border_code(best_b).value
                    except ValueError:
                        norm_b = best_b
                    out["border_code"] = norm_b
                    out["has_edge"] = norm_b.startswith("V")
                    out["has_corner"] = len(norm_b) >= 2 and norm_b[1] == "V"
                    out["has_center"] = norm_b.endswith("T")
                    out["border_confidence"] = round(
                        min(0.88, 0.55 + 0.28 * (best_bw / total_w)), 3
                    )

        engine = str(out.get("engine", "cv"))
        if "+knn" not in engine:
            out["engine"] = f"{engine}+knn"
        return out
