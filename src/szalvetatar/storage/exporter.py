from __future__ import annotations

import csv
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
import sqlite3
import tempfile
from typing import Any
import zipfile

from szalvetatar.storage.database import Database
from szalvetatar.storage.media_store import MediaStore

_SLUG_RE = re.compile(r"[^\w\-]+", re.UNICODE)


def _slugify(value: str) -> str:
    cleaned = _SLUG_RE.sub("_", value.strip()).strip("_")
    return cleaned[:48] or "szalveta"


def export_napkins_zip(napkins: list[dict[str, Any]], media_store: MediaStore) -> bytes:
    """Create an in-memory ZIP containing cropped images, katalogus.csv (UTF-8 BOM), and JSON."""
    buf = BytesIO()
    csv_buf = StringIO()
    writer = csv.writer(csv_buf, delimiter=";")
    writer.writerow(
        [
            "ID",
            "Név",
            "Méret kategória",
            "Szélesség (cm)",
            "Magasság (cm)",
            "Forma",
            "Alapanyag",
            "Mátrix",
            "Szél/Sarok",
            "Doboz",
            "Darabszám",
            "Állapot",
            "Címkék",
            "Megjegyzés",
            "Fájlnév",
            "Létrehozva",
        ]
    )

    json_items: list[dict[str, Any]] = []
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in napkins:
            nid = item["id"]
            box = item.get("box_code") or "kiveve"
            label = item.get("name") or item.get("size_category") or "szalveta"
            filename = f"{nid:04d}_{box}_{_slugify(label)}.jpg"
            arcname = f"images/{filename}"

            try:
                img_path = media_store.resolve_path(item["cropped_path"])
                if img_path.is_file():
                    zf.write(img_path, arcname=arcname)
            except (KeyError, ValueError):
                pass

            tags_joined = ", ".join(item.get("tag_names", []))
            w_cm = round(float(item.get("width_mm", 0.0)) / 10.0, 2)
            h_cm = round(float(item.get("height_mm", 0.0)) / 10.0, 2)
            writer.writerow(
                [
                    nid,
                    item.get("name", ""),
                    item.get("size_category", ""),
                    w_cm,
                    h_cm,
                    item.get("shape", ""),
                    item.get("material", ""),
                    item.get("symmetry", ""),
                    item.get("border_code", ""),
                    item.get("box_code") or "",
                    int(item.get("quantity", 1)),
                    item.get("status", ""),
                    tags_joined,
                    item.get("notes", ""),
                    arcname,
                    item.get("created_at", ""),
                ]
            )
            json_items.append(
                {
                    "id": nid,
                    "name": item.get("name", ""),
                    "size_category": item.get("size_category", ""),
                    "width_cm": w_cm,
                    "height_cm": h_cm,
                    "shape": item.get("shape", ""),
                    "material": item.get("material", ""),
                    "symmetry": item.get("symmetry", ""),
                    "border_code": item.get("border_code", ""),
                    "box_code": item.get("box_code"),
                    "quantity": int(item.get("quantity", 1)),
                    "status": item.get("status", ""),
                    "tags": item.get("tag_names", []),
                    "notes": item.get("notes", ""),
                    "file": arcname,
                    "created_at": item.get("created_at", ""),
                }
            )

        zf.writestr("katalogus.csv", csv_buf.getvalue().encode("utf-8-sig"))
        zf.writestr(
            "katalogus.json",
            json.dumps(json_items, indent=2, ensure_ascii=False).encode("utf-8"),
        )

    return buf.getvalue()


def create_full_backup_zip(
    db: Database,
    media_store: MediaStore,
    target_zip: str | Path,
) -> Path:
    """Snapshot SQLite DB cleanly via backup() API and zip it together with all stored images."""
    out_path = Path(target_zip)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp_db:
        tmp_db_path = Path(tmp_db.name)

    try:
        src_conn = sqlite3.connect(str(db.db_path), timeout=30.0)
        dst_conn = sqlite3.connect(str(tmp_db_path))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
            src_conn.close()

        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(tmp_db_path, arcname="szalvetatar.db")
            if media_store.images_dir.is_dir():
                for file_path in media_store.images_dir.rglob("*"):
                    if file_path.is_file():
                        rel = file_path.relative_to(media_store.images_dir).as_posix()
                        zf.write(file_path, arcname=f"images/{rel}")
    finally:
        if tmp_db_path.is_file():
            tmp_db_path.unlink()

    return out_path
