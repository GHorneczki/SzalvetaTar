from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
import uuid

import cv2
import numpy as np

from szalvetatar.config import PHOTO_JPEG_QUALITY, THUMBNAIL_MAX_PX


class MediaStore:
    """Relative-path image store for cropped scans, thumbnails, mat images, and raw frames."""

    def __init__(self, data_dir: str | Path, thumbnail_max_px: int = THUMBNAIL_MAX_PX) -> None:
        self.data_dir = Path(data_dir).resolve()
        self.images_dir = self.data_dir / "images"
        self.cropped_dir = self.images_dir / "cropped"
        self.thumbnails_dir = self.images_dir / "thumbnails"
        self.mat_dir = self.images_dir / "mat"
        self.raw_dir = self.images_dir / "raw"
        self.thumbnail_max_px = int(thumbnail_max_px)

        for folder in (self.cropped_dir, self.thumbnails_dir, self.mat_dir, self.raw_dir):
            folder.mkdir(parents=True, exist_ok=True)

    def _build_thumbnail_bytes(self, image_bgr: np.ndarray) -> bytes:
        h, w = image_bgr.shape[:2]
        longest = max(h, w)
        thumb = image_bgr
        if longest > self.thumbnail_max_px:
            scale = self.thumbnail_max_px / float(longest)
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            thumb = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise ValueError("Nem sikerült bélyegképet generálni.")
        return encoded.tobytes()

    def save_napkin_media(
        self,
        cropped_bytes: bytes,
        mat_bytes: bytes | None = None,
        raw_bytes: bytes | None = None,
    ) -> dict[str, str | None]:
        decoded = cv2.imdecode(np.frombuffer(cropped_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError("Érvénytelen kivágott képadat.")

        stem = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"

        cropped_rel = f"cropped/{stem}.jpg"
        thumb_rel = f"thumbnails/{stem}.jpg"
        (self.images_dir / cropped_rel).write_bytes(cropped_bytes)
        (self.images_dir / thumb_rel).write_bytes(self._build_thumbnail_bytes(decoded))

        mat_rel: str | None = None
        if mat_bytes:
            mat_rel = f"mat/{stem}.jpg"
            (self.images_dir / mat_rel).write_bytes(mat_bytes)

        raw_rel: str | None = None
        if raw_bytes:
            raw_rel = f"raw/{stem}.jpg"
            (self.images_dir / raw_rel).write_bytes(raw_bytes)

        return {
            "cropped_path": cropped_rel,
            "thumbnail_path": thumb_rel,
            "mat_path": mat_rel,
            "raw_path": raw_rel,
        }

    def overwrite_cropped_and_thumbnail(
        self,
        cropped_rel: str,
        thumb_rel: str,
        image_bgr: np.ndarray,
    ) -> None:
        cropped_path = self.resolve_path(cropped_rel)
        thumb_path = self.resolve_path(thumb_rel)
        ok, encoded = cv2.imencode(
            ".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, PHOTO_JPEG_QUALITY]
        )
        if not ok:
            raise ValueError("Nem sikerült kódolni a kivágott képet.")
        cropped_path.write_bytes(encoded.tobytes())
        thumb_path.write_bytes(self._build_thumbnail_bytes(image_bgr))

    def resolve_path(self, rel_path: str) -> Path:
        cleaned = rel_path.replace("\\", "/").lstrip("/")
        candidate = (self.images_dir / cleaned).resolve()
        if not candidate.is_relative_to(self.images_dir.resolve()):
            raise ValueError(f"Érvénytelen média útvonal: {rel_path!r}")
        return candidate

    def delete_paths(self, rel_paths: Iterable[str | None]) -> None:
        for rel in rel_paths:
            if not rel:
                continue
            try:
                path = self.resolve_path(rel)
            except ValueError:
                continue
            if path.is_file():
                path.unlink()
