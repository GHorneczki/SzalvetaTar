from __future__ import annotations

import json
import re
import sqlite3
from typing import Any

from szalvetatar.models.taxonomy import normalize_border_code
from szalvetatar.storage.database import Database, normalize_tag_key

_FTS_TOKEN_RE = re.compile(r"[^\w]+", re.UNICODE)


def _split_tokens(raw: str | None) -> set[str]:
    if not raw:
        return set()
    parts = re.split(r"[,;/|\s]+", raw.strip())
    return {normalize_tag_key(p) for p in parts if p.strip()}


def _split_display_tokens(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [p.strip() for p in re.split(r"[,;|]+", raw) if p.strip()]


def _safe_fts_query(q: str) -> str:
    tokens = [t for t in _FTS_TOKEN_RE.split(q.strip()) if t]
    if not tokens:
        return ""
    return " ".join(f'"{t}"*' for t in tokens)


def _row_to_box(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["is_empty"] = bool(data.get("is_empty"))
    data["lock_symmetry"] = bool(data.get("lock_symmetry"))
    data["lock_border"] = bool(data.get("lock_border"))
    data["lock_themes"] = bool(data.get("lock_themes"))
    if isinstance(data.get("border_codes"), str) and "Æ" in data["border_codes"]:
        data["border_codes"] = data["border_codes"].replace("Æ", "∅")
    if "scanned_count" not in data:
        data["scanned_count"] = 0
    return data


def _try_normalize_border(raw: str) -> str:
    cleaned = raw.strip()
    if not cleaned:
        return ""
    try:
        return normalize_border_code(cleaned).value
    except ValueError:
        return cleaned.upper()


class CatalogRepository:
    """Repository handling napkins, Hungarian tags, FTS5 search, boxes, and audit events."""

    def __init__(self, db: Database) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Tags
    # ------------------------------------------------------------------

    def list_tags(self, q: str | None = None, quick_limit: int = 6) -> dict[str, Any]:
        with self.db.connect() as conn:
            if q and q.strip():
                key = normalize_tag_key(q)
                like_disp = f"%{q.strip()}%"
                like_key = f"%{key}%"
                rows = conn.execute(
                    """
                    SELECT id, name, display_name, usage_count, last_used_at
                    FROM tags
                    WHERE name LIKE ? OR display_name LIKE ?
                    ORDER BY usage_count DESC, display_name COLLATE NOCASE ASC
                    """,
                    (like_key, like_disp),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, name, display_name, usage_count, last_used_at
                    FROM tags
                    ORDER BY usage_count DESC, display_name COLLATE NOCASE ASC
                    """
                ).fetchall()

            recent_rows = conn.execute(
                """
                SELECT id, name, display_name, usage_count, last_used_at
                FROM tags
                WHERE last_used_at IS NOT NULL
                ORDER BY last_used_at DESC
                LIMIT ?
                """,
                (max(1, quick_limit // 2 + 1),),
            ).fetchall()
            top_rows = conn.execute(
                """
                SELECT id, name, display_name, usage_count, last_used_at
                FROM tags
                ORDER BY usage_count DESC, display_name COLLATE NOCASE ASC
                LIMIT ?
                """,
                (quick_limit * 2,),
            ).fetchall()

        quick: list[dict[str, Any]] = []
        seen: set[int] = set()
        for row in list(recent_rows) + list(top_rows):
            tid = int(row["id"])
            if tid in seen:
                continue
            seen.add(tid)
            quick.append(dict(row))
            if len(quick) >= quick_limit:
                break

        return {
            "items": [dict(r) for r in rows],
            "quick_tags": quick,
        }

    def ensure_tag(self, display_name: str, conn: sqlite3.Connection | None = None) -> dict[str, Any]:
        cleaned = " ".join(display_name.strip().split())
        if not cleaned:
            raise ValueError("A címke neve nem lehet üres.")
        key = normalize_tag_key(cleaned)

        def _do(c: sqlite3.Connection) -> dict[str, Any]:
            c.execute(
                "INSERT OR IGNORE INTO tags (name, display_name) VALUES (?, ?)",
                (key, cleaned),
            )
            row = c.execute(
                "SELECT id, name, display_name, usage_count, last_used_at FROM tags WHERE name = ?",
                (key,),
            ).fetchone()
            assert row is not None
            return dict(row)

        if conn is not None:
            return _do(conn)
        with self.db.connect() as c:
            return _do(c)

    def rename_tag(self, tag_id: int, display_name: str) -> dict[str, Any] | None:
        cleaned = " ".join(display_name.strip().split())
        if not cleaned:
            raise ValueError("A címke neve nem lehet üres.")
        new_key = normalize_tag_key(cleaned)
        with self.db.connect() as conn:
            cur = conn.execute(
                "UPDATE tags SET name = ?, display_name = ? WHERE id = ?",
                (new_key, cleaned, tag_id),
            )
            if cur.rowcount == 0:
                return None
            # Sync FTS for napkins carrying this tag
            napkin_ids = [
                int(r["napkin_id"])
                for r in conn.execute(
                    "SELECT napkin_id FROM napkin_tags WHERE tag_id = ?", (tag_id,)
                ).fetchall()
            ]
            for nid in napkin_ids:
                self._sync_fts(conn, nid)
            row = conn.execute(
                "SELECT id, name, display_name, usage_count, last_used_at FROM tags WHERE id = ?",
                (tag_id,),
            ).fetchone()
            return dict(row) if row else None

    def delete_tag(self, tag_id: int) -> bool:
        with self.db.connect() as conn:
            napkin_ids = [
                int(r["napkin_id"])
                for r in conn.execute(
                    "SELECT napkin_id FROM napkin_tags WHERE tag_id = ?", (tag_id,)
                ).fetchall()
            ]
            cur = conn.execute("DELETE FROM tags WHERE id = ?", (tag_id,))
            for nid in napkin_ids:
                self._sync_fts(conn, nid)
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Boxes
    # ------------------------------------------------------------------

    def upsert_box(
        self,
        code: str,
        shelf_side: str | None = None,
        shelf_row: int | None = None,
        shelf_depth: str | None = None,
        size_category: str | None = None,
        material: str | None = None,
        symmetry: str | None = None,
        border_codes: str | None = None,
        themes: str | None = None,
        lock_symmetry: bool | None = None,
        lock_border: bool | None = None,
        lock_themes: bool | None = None,
        legacy_count: int | None = None,
        is_empty: bool | None = None,
        notes: str | None = None,
        create_only: bool = False,
    ) -> dict[str, Any]:
        cleaned_code = code.strip()
        if not cleaned_code:
            raise ValueError("A dobozkód nem lehet üres.")
        if cleaned_code.isdigit() and len(cleaned_code) < 3:
            cleaned_code = cleaned_code.zfill(3)
        norm_borders_input = (
            border_codes.replace("Æ", "∅").replace("æ", "∅").strip()
            if border_codes is not None
            else None
        )

        with self.db.connect() as conn:
            existing = conn.execute(
                "SELECT * FROM boxes WHERE code = ?", (cleaned_code,)
            ).fetchone()
            if existing is not None and create_only:
                raise FileExistsError(f"A(z) {cleaned_code}. doboz már létezik.")
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO boxes (
                        code, shelf_side, shelf_row, shelf_depth,
                        size_category, material, symmetry, border_codes,
                        themes, lock_symmetry, lock_border, lock_themes,
                        legacy_count, is_empty, notes, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
                    """,
                    (
                        cleaned_code,
                        (shelf_side or "").strip(),
                        shelf_row,
                        (shelf_depth or "").strip(),
                        (size_category or "").strip(),
                        (material or "").strip().upper(),
                        (symmetry or "").strip(),
                        norm_borders_input or "",
                        (themes or "").strip(),
                        int(bool(lock_symmetry)),
                        int(bool(lock_border)),
                        int(bool(lock_themes)),
                        int(legacy_count or 0),
                        int(bool(is_empty)),
                        (notes or "").strip(),
                    ),
                )
            else:
                merged = {
                    "shelf_side": existing["shelf_side"] if shelf_side is None else shelf_side.strip(),
                    "shelf_row": existing["shelf_row"] if shelf_row is None else shelf_row,
                    "shelf_depth": existing["shelf_depth"] if shelf_depth is None else shelf_depth.strip(),
                    "size_category": existing["size_category"] if size_category is None else size_category.strip(),
                    "material": existing["material"] if material is None else material.strip().upper(),
                    "symmetry": existing["symmetry"] if symmetry is None else symmetry.strip(),
                    "border_codes": existing["border_codes"] if norm_borders_input is None else norm_borders_input,
                    "themes": existing["themes"] if themes is None else themes.strip(),
                    "lock_symmetry": existing["lock_symmetry"] if lock_symmetry is None else int(bool(lock_symmetry)),
                    "lock_border": existing["lock_border"] if lock_border is None else int(bool(lock_border)),
                    "lock_themes": existing["lock_themes"] if lock_themes is None else int(bool(lock_themes)),
                    "legacy_count": existing["legacy_count"] if legacy_count is None else int(legacy_count),
                    "is_empty": existing["is_empty"] if is_empty is None else int(bool(is_empty)),
                    "notes": existing["notes"] if notes is None else notes.strip(),
                }
                conn.execute(
                    """
                    UPDATE boxes SET
                        shelf_side = ?, shelf_row = ?, shelf_depth = ?,
                        size_category = ?, material = ?, symmetry = ?,
                        border_codes = ?, themes = ?,
                        lock_symmetry = ?, lock_border = ?, lock_themes = ?,
                        legacy_count = ?, is_empty = ?, notes = ?, updated_at = datetime('now')
                    WHERE code = ?
                    """,
                    (
                        merged["shelf_side"],
                        merged["shelf_row"],
                        merged["shelf_depth"],
                        merged["size_category"],
                        merged["material"],
                        merged["symmetry"],
                        merged["border_codes"],
                        merged["themes"],
                        merged["lock_symmetry"],
                        merged["lock_border"],
                        merged["lock_themes"],
                        merged["legacy_count"],
                        merged["is_empty"],
                        merged["notes"],
                        cleaned_code,
                    ),
                )
            row = conn.execute(
                """
                SELECT b.*, COUNT(n.id) AS scanned_count
                FROM boxes b
                LEFT JOIN napkins n ON n.box_code = b.code AND n.status = 'in_box'
                WHERE b.code = ?
                GROUP BY b.code
                """,
                (cleaned_code,),
            ).fetchone()
            assert row is not None
            return _row_to_box(row)

    def get_box(self, code: str) -> dict[str, Any] | None:
        cleaned = code.strip()
        if cleaned.isdigit() and len(cleaned) < 3:
            cleaned = cleaned.zfill(3)
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT b.*, COUNT(n.id) AS scanned_count
                FROM boxes b
                LEFT JOIN napkins n ON n.box_code = b.code AND n.status = 'in_box'
                WHERE b.code = ?
                GROUP BY b.code
                """,
                (cleaned,),
            ).fetchone()
            return _row_to_box(row) if row else None

    def get_box_summary(self, code: str) -> dict[str, Any] | None:
        cleaned = code.strip()
        if cleaned.isdigit() and len(cleaned) < 3:
            cleaned = cleaned.zfill(3)
        box = self.get_box(cleaned)
        if box is None:
            return None

        with self.db.connect() as conn:
            tag_rows = conn.execute(
                """
                SELECT t.display_name AS name, COUNT(DISTINCT nt.napkin_id) AS count
                FROM napkins n
                JOIN napkin_tags nt ON nt.napkin_id = n.id
                JOIN tags t ON t.id = nt.tag_id
                WHERE n.box_code = ? AND n.status = 'in_box'
                GROUP BY t.id
                ORDER BY count DESC, t.display_name COLLATE NOCASE ASC
                """,
                (cleaned,),
            ).fetchall()
            untagged_row = conn.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM napkins n
                WHERE n.box_code = ? AND n.status = 'in_box'
                  AND NOT EXISTS (
                      SELECT 1 FROM napkin_tags nt WHERE nt.napkin_id = n.id
                  )
                """,
                (cleaned,),
            ).fetchone()
            size_rows = conn.execute(
                """
                SELECT size_category AS val, COUNT(*) AS cnt
                FROM napkins
                WHERE box_code = ? AND status = 'in_box' AND size_category != ''
                GROUP BY size_category
                ORDER BY cnt DESC, size_category ASC
                """,
                (cleaned,),
            ).fetchall()
            mat_rows = conn.execute(
                """
                SELECT UPPER(material) AS val, COUNT(*) AS cnt
                FROM napkins
                WHERE box_code = ? AND status = 'in_box' AND material != ''
                GROUP BY UPPER(material)
                ORDER BY cnt DESC, val ASC
                """,
                (cleaned,),
            ).fetchall()
            sym_rows = conn.execute(
                """
                SELECT symmetry AS val, COUNT(*) AS cnt
                FROM napkins
                WHERE box_code = ? AND status = 'in_box' AND symmetry != ''
                GROUP BY symmetry
                ORDER BY cnt DESC, symmetry ASC
                """,
                (cleaned,),
            ).fetchall()
            border_rows = conn.execute(
                """
                SELECT border_code AS val, COUNT(*) AS cnt
                FROM napkins
                WHERE box_code = ? AND status = 'in_box' AND border_code != ''
                GROUP BY border_code
                ORDER BY cnt DESC, border_code ASC
                """,
                (cleaned,),
            ).fetchall()

        detected_borders: list[str] = []
        for r in border_rows:
            norm_b = _try_normalize_border(str(r["val"]))
            if norm_b and norm_b not in detected_borders:
                detected_borders.append(norm_b)

        theme_counts: list[dict[str, Any]] = [
            {"name": str(r["name"]), "count": int(r["count"])} for r in tag_rows
        ]
        seen_keys = {normalize_tag_key(item["name"]) for item in theme_counts}
        for tok in _split_display_tokens(box.get("themes")):
            k = normalize_tag_key(tok)
            if k and k not in seen_keys:
                seen_keys.add(k)
                theme_counts.append({"name": tok, "count": 0})

        return {
            "box": box,
            "napkin_count": int(box.get("scanned_count", 0)),
            "theme_counts": theme_counts,
            "untagged_count": int(untagged_row["cnt"]) if untagged_row else 0,
            "detected_contents": {
                "size_categories": [str(r["val"]) for r in size_rows],
                "materials": [str(r["val"]) for r in mat_rows],
                "symmetries": [str(r["val"]) for r in sym_rows],
                "border_codes": detected_borders,
                "tags": [str(r["name"]) for r in tag_rows],
            },
        }

    def list_boxes(
        self,
        q: str | None = None,
        shelf_side: str | None = None,
        size_category: str | None = None,
        material: str | None = None,
        symmetry: str | None = None,
        border_code: str | None = None,
        themes: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if q and q.strip():
            like = f"%{q.strip()}%"
            clauses.append(
                "(b.code LIKE ? OR b.size_category LIKE ? OR b.symmetry LIKE ? "
                "OR b.border_codes LIKE ? OR b.themes LIKE ? OR b.notes LIKE ?)"
            )
            params.extend([like] * 6)
        if shelf_side and shelf_side.strip():
            clauses.append("b.shelf_side = ?")
            params.append(shelf_side.strip())
        if size_category and size_category.strip():
            clauses.append("b.size_category = ?")
            params.append(size_category.strip())
        if material and material.strip():
            clauses.append("UPPER(b.material) = ?")
            params.append(material.strip().upper())

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT b.*, COUNT(n.id) AS scanned_count
            FROM boxes b
            LEFT JOIN napkins n ON n.box_code = b.code AND n.status = 'in_box'
            {where}
            GROUP BY b.code
            ORDER BY b.code ASC
        """
        with self.db.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        items = [_row_to_box(r) for r in rows]

        req_syms = _split_tokens(symmetry)
        req_borders = {
            normalize_tag_key(_try_normalize_border(tok))
            for tok in _split_display_tokens(border_code)
            if tok.strip()
        }
        req_themes = _split_tokens(themes)

        if req_syms or req_borders or req_themes:
            filtered: list[dict[str, Any]] = []
            for box in items:
                if req_syms and not (req_syms & _split_tokens(box.get("symmetry"))):
                    continue
                if req_borders:
                    box_borders = {
                        normalize_tag_key(_try_normalize_border(tok))
                        for tok in _split_display_tokens(box.get("border_codes"))
                        if tok.strip()
                    }
                    if not (req_borders & box_borders):
                        continue
                if req_themes and not req_themes.issubset(_split_tokens(box.get("themes"))):
                    continue
                filtered.append(box)
            items = filtered

        return items

    def get_last_used_box_code(self) -> str | None:
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT box_code FROM napkins
                WHERE box_code IS NOT NULL AND box_code != ''
                ORDER BY id DESC
                LIMIT 1
                """
            ).fetchone()
            return str(row["box_code"]) if row and row["box_code"] else None

    def suggest_boxes(
        self,
        size_category: str = "",
        material: str = "",
        symmetry: str = "",
        border_code: str = "",
        tags: list[str] | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        req_size = size_category.strip().casefold()
        req_mat = material.strip().upper()
        req_sym = normalize_tag_key(symmetry) if symmetry.strip() else ""
        req_border = _try_normalize_border(border_code)
        req_border_key = normalize_tag_key(req_border) if req_border else ""
        req_tags = {normalize_tag_key(t): t for t in (tags or []) if t.strip()}

        boxes = self.list_boxes()
        scored: list[dict[str, Any]] = []
        for box in boxes:
            score = 0
            reasons: list[str] = []

            box_size = str(box.get("size_category", "")).strip().casefold()
            if req_size and box_size:
                if box_size == req_size:
                    score += 60
                    reasons.append(f"Méret: {box['size_category']}")
                else:
                    score -= 100

            box_mat = str(box.get("material", "")).strip().upper()
            if req_mat and box_mat:
                if box_mat == req_mat:
                    score += 35
                    reasons.append(f"Anyag: {box_mat}")
                else:
                    score -= 40

            box_syms = _split_tokens(box.get("symmetry"))
            if req_sym and box_syms:
                if req_sym in box_syms:
                    score += 25
                    reasons.append(f"Mátrix: {symmetry.strip()}")
                else:
                    score -= 10

            box_borders = {
                normalize_tag_key(_try_normalize_border(tok))
                for tok in _split_display_tokens(box.get("border_codes"))
                if tok.strip()
            }
            if req_border_key and box_borders:
                if req_border_key in box_borders:
                    score += 20
                    reasons.append(f"Szél/sarok: {req_border}")
                else:
                    score -= 5

            box_themes = _split_tokens(box.get("themes"))
            if req_tags and box_themes:
                matched_tags = [
                    orig for norm, orig in req_tags.items() if norm in box_themes
                ]
                if matched_tags:
                    score += 40 * len(matched_tags)
                    reasons.append(f"Téma: {', '.join(matched_tags)}")
            elif not box_themes and box_size == req_size and req_size:
                score += 8

            if box.get("is_empty") and box_size == req_size and req_size:
                score += 5
                reasons.append("Üres doboz")

            if score > 0:
                entry = dict(box)
                entry["score"] = score
                entry["match_reasons"] = reasons
                scored.append(entry)

        scored.sort(key=lambda item: (-item["score"], item["code"]))
        return scored[: max(1, limit)]

    # ------------------------------------------------------------------
    # Napkins
    # ------------------------------------------------------------------

    def _sync_fts(self, conn: sqlite3.Connection, napkin_id: int) -> None:
        conn.execute("DELETE FROM napkins_fts WHERE rowid = ?", (napkin_id,))
        row = conn.execute(
            """
            SELECT id, name, notes, box_code, size_category, symmetry, border_code
            FROM napkins WHERE id = ?
            """,
            (napkin_id,),
        ).fetchone()
        if row is None:
            return
        tag_rows = conn.execute(
            """
            SELECT t.display_name
            FROM tags t
            JOIN napkin_tags nt ON nt.tag_id = t.id
            WHERE nt.napkin_id = ?
            ORDER BY t.display_name
            """,
            (napkin_id,),
        ).fetchall()
        tags_text = " ".join(r["display_name"] for r in tag_rows)
        bc_raw = row["border_code"] or ""
        bc_fts = f"{bc_raw} {bc_raw[:-1]}S" if bc_raw.endswith("∅") else bc_raw
        conn.execute(
            """
            INSERT INTO napkins_fts (
                rowid, name, notes, tags_text, box_code, size_category, symmetry, border_code
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                napkin_id,
                row["name"] or "",
                row["notes"] or "",
                tags_text,
                row["box_code"] or "",
                row["size_category"] or "",
                row["symmetry"] or "",
                bc_fts,
            ),
        )

    def _hydrate_napkin(
        self,
        conn: sqlite3.Connection,
        row: sqlite3.Row,
        include_events: bool = False,
    ) -> dict[str, Any]:
        data = dict(row)
        nid = int(data["id"])
        tag_rows = conn.execute(
            """
            SELECT t.id, t.name, t.display_name, nt.source
            FROM tags t
            JOIN napkin_tags nt ON nt.tag_id = t.id
            WHERE nt.napkin_id = ?
            ORDER BY t.display_name COLLATE NOCASE ASC
            """,
            (nid,),
        ).fetchall()
        data["tags"] = [dict(t) for t in tag_rows]
        data["tag_names"] = [t["display_name"] for t in tag_rows]

        quad_raw = data.pop("quad_norm_json", None)
        data["quad_norm"] = json.loads(quad_raw) if quad_raw else None

        box_code = data.get("box_code")
        if box_code:
            box_row = conn.execute(
                "SELECT * FROM boxes WHERE code = ?", (box_code,)
            ).fetchone()
            data["box"] = _row_to_box(box_row) if box_row else None
        else:
            data["box"] = None

        if include_events:
            ev_rows = conn.execute(
                """
                SELECT id, napkin_id, from_box, to_box, event_type, note, created_at
                FROM box_events
                WHERE napkin_id = ?
                ORDER BY id DESC
                """,
                (nid,),
            ).fetchall()
            data["box_events"] = [dict(e) for e in ev_rows]

        return data

    def _hydrate_napkins_batch(
        self,
        conn: sqlite3.Connection,
        rows: list[sqlite3.Row],
    ) -> list[dict[str, Any]]:
        if not rows:
            return []
        napkin_ids = [int(r["id"]) for r in rows]
        id_placeholders = ",".join("?" for _ in napkin_ids)
        tag_rows = conn.execute(
            f"""
            SELECT nt.napkin_id, t.id, t.name, t.display_name, nt.source
            FROM tags t
            JOIN napkin_tags nt ON nt.tag_id = t.id
            WHERE nt.napkin_id IN ({id_placeholders})
            ORDER BY t.display_name COLLATE NOCASE ASC
            """,
            napkin_ids,
        ).fetchall()
        tags_by_nid: dict[int, list[dict[str, Any]]] = {nid: [] for nid in napkin_ids}
        for tr in tag_rows:
            nid = int(tr["napkin_id"])
            tags_by_nid.setdefault(nid, []).append(
                {
                    "id": int(tr["id"]),
                    "name": tr["name"],
                    "display_name": tr["display_name"],
                    "source": tr["source"],
                }
            )

        box_codes = sorted({str(r["box_code"]) for r in rows if r["box_code"]})
        boxes_by_code: dict[str, dict[str, Any]] = {}
        if box_codes:
            box_placeholders = ",".join("?" for _ in box_codes)
            box_rows = conn.execute(
                f"SELECT * FROM boxes WHERE code IN ({box_placeholders})",
                box_codes,
            ).fetchall()
            boxes_by_code = {str(br["code"]): _row_to_box(br) for br in box_rows}

        items: list[dict[str, Any]] = []
        for row in rows:
            data = dict(row)
            nid = int(data["id"])
            napkin_tags = tags_by_nid.get(nid, [])
            data["tags"] = napkin_tags
            data["tag_names"] = [t["display_name"] for t in napkin_tags]
            quad_raw = data.pop("quad_norm_json", None)
            data["quad_norm"] = json.loads(quad_raw) if quad_raw else None
            box_code = data.get("box_code")
            data["box"] = boxes_by_code.get(str(box_code)) if box_code else None
            items.append(data)
        return items

    def _attach_tags(
        self,
        conn: sqlite3.Connection,
        napkin_id: int,
        tags: list[str],
        source: str = "manual",
        auto_tags: set[str] | None = None,
    ) -> None:
        conn.execute("DELETE FROM napkin_tags WHERE napkin_id = ?", (napkin_id,))
        seen_ids: set[int] = set()
        for raw_tag in tags:
            cleaned = raw_tag.strip()
            if not cleaned:
                continue
            tag = self.ensure_tag(cleaned, conn=conn)
            tid = int(tag["id"])
            if tid in seen_ids:
                continue
            seen_ids.add(tid)
            tag_source = (
                "auto"
                if auto_tags is not None and tag["name"] in auto_tags
                else source
            )
            conn.execute(
                "INSERT INTO napkin_tags (napkin_id, tag_id, source) VALUES (?, ?, ?)",
                (napkin_id, tid, tag_source),
            )
            conn.execute(
                "UPDATE tags SET usage_count = usage_count + 1, last_used_at = datetime('now') WHERE id = ?",
                (tid,),
            )

    def _validate_box_compatibility(
        self,
        conn: sqlite3.Connection,
        box_code: str,
        *,
        size_category: str,
        material: str,
        symmetry: str,
        border_code: str,
        tags: list[str],
    ) -> None:
        box_row = conn.execute(
            "SELECT * FROM boxes WHERE code = ?", (box_code,)
        ).fetchone()
        if box_row is None:
            return

        box_size = str(box_row["size_category"] or "").strip()
        if box_size and size_category.strip().casefold() != box_size.casefold():
            raise ValueError(
                f"A szalvéta mérete ({size_category}) nem egyezik a(z) #{box_code} doboz méretével ({box_size})."
            )

        box_mat = str(box_row["material"] or "").strip().upper()
        nap_mat = material.strip().upper()
        if box_mat and nap_mat != box_mat:
            raise ValueError(
                f"A szalvéta alapanyaga ({nap_mat}) nem egyezik a(z) #{box_code} doboz alapanyagával ({box_mat})."
            )

        if bool(box_row["lock_symmetry"]):
            allowed_syms = _split_tokens(box_row["symmetry"])
            nap_sym = normalize_tag_key(symmetry) if symmetry.strip() else ""
            if allowed_syms and nap_sym not in allowed_syms:
                raise ValueError(
                    f"A(z) #{box_code} doboz mátrixa zárolva van ({box_row['symmetry']})."
                )

        if bool(box_row["lock_border"]):
            allowed_borders = {
                normalize_tag_key(_try_normalize_border(tok))
                for tok in _split_display_tokens(box_row["border_codes"])
                if tok.strip()
            }
            nap_border = (
                normalize_tag_key(_try_normalize_border(border_code))
                if border_code.strip()
                else ""
            )
            if allowed_borders and nap_border not in allowed_borders:
                raise ValueError(
                    f"A(z) #{box_code} doboz szél/sarok kódja zárolva van ({box_row['border_codes']})."
                )

        if bool(box_row["lock_themes"]):
            allowed_themes = _split_tokens(box_row["themes"])
            nap_tags = {normalize_tag_key(t) for t in tags if t.strip()}
            if allowed_themes and not (nap_tags & allowed_themes):
                raise ValueError(
                    f"A(z) #{box_code} doboz témája zárolva van ({box_row['themes']})."
                )

    def create_napkin(
        self,
        *,
        name: str = "",
        notes: str = "",
        width_mm: float,
        height_mm: float,
        size_category: str,
        shape: str = "szögletes",
        material: str = "T",
        symmetry: str = "",
        border_code: str = "",
        rotation_deg: int = 0,
        quantity: int = 1,
        box_code: str | None = None,
        tags: list[str] | None = None,
        auto_tags: set[str] | None = None,
        cropped_path: str,
        thumbnail_path: str,
        mat_path: str | None = None,
        raw_path: str | None = None,
        quad_norm: list[list[float]] | None = None,
        px_per_mm: float | None = None,
    ) -> dict[str, Any]:
        cleaned_box = box_code.strip() if box_code else None
        if cleaned_box == "":
            cleaned_box = None
        if cleaned_box and cleaned_box.isdigit() and len(cleaned_box) < 3:
            cleaned_box = cleaned_box.zfill(3)

        norm_border = _try_normalize_border(border_code) if shape != "figurás" else ""
        norm_symmetry = symmetry.strip() if shape != "figurás" else ""
        status = "in_box" if cleaned_box else "removed"
        quad_json = json.dumps(quad_norm) if quad_norm is not None else None

        with self.db.connect() as conn:
            if cleaned_box:
                self._validate_box_compatibility(
                    conn,
                    cleaned_box,
                    size_category=size_category,
                    material=material,
                    symmetry=norm_symmetry,
                    border_code=norm_border,
                    tags=tags or [],
                )
                # Ensure FK target exists if user typed a brand-new box code during scanning.
                conn.execute(
                    "INSERT OR IGNORE INTO boxes (code, size_category, material) VALUES (?, ?, ?)",
                    (cleaned_box, size_category, material.strip().upper()),
                )

            cur = conn.execute(
                """
                INSERT INTO napkins (
                    name, notes, width_mm, height_mm, size_category, shape,
                    material, symmetry, border_code, rotation_deg, quantity, box_code,
                    status, cropped_path, thumbnail_path, mat_path, raw_path,
                    quad_norm_json, px_per_mm
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    name.strip(),
                    notes.strip(),
                    float(width_mm),
                    float(height_mm),
                    size_category.strip(),
                    shape.strip(),
                    material.strip().upper(),
                    norm_symmetry,
                    norm_border,
                    int(rotation_deg) % 360,
                    max(1, int(quantity)),
                    cleaned_box,
                    status,
                    cropped_path,
                    thumbnail_path,
                    mat_path,
                    raw_path,
                    quad_json,
                    float(px_per_mm) if px_per_mm is not None else None,
                ),
            )
            napkin_id = int(cur.lastrowid)

            if tags:
                self._attach_tags(conn, napkin_id, tags, auto_tags=auto_tags)

            if cleaned_box:
                conn.execute(
                    """
                    INSERT INTO box_events (napkin_id, from_box, to_box, event_type, note)
                    VALUES (?, NULL, ?, 'placed', ?)
                    """,
                    (napkin_id, cleaned_box, "Kezdeti besorolás"),
                )

            self._sync_fts(conn, napkin_id)
            row = conn.execute("SELECT * FROM napkins WHERE id = ?", (napkin_id,)).fetchone()
            assert row is not None
            return self._hydrate_napkin(conn, row, include_events=True)

    def get_napkin(self, napkin_id: int) -> dict[str, Any] | None:
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM napkins WHERE id = ?", (napkin_id,)).fetchone()
            if row is None:
                return None
            return self._hydrate_napkin(conn, row, include_events=True)

    def update_napkin(
        self,
        napkin_id: int,
        *,
        box_event_note: str = "",
        tags: list[str] | None = None,
        auto_tags: set[str] | None = None,
        **fields: Any,
    ) -> dict[str, Any] | None:
        with self.db.connect() as conn:
            existing = conn.execute(
                "SELECT * FROM napkins WHERE id = ?", (napkin_id,)
            ).fetchone()
            if existing is None:
                return None

            allowed = {
                "name",
                "notes",
                "width_mm",
                "height_mm",
                "size_category",
                "shape",
                "material",
                "symmetry",
                "border_code",
                "rotation_deg",
                "quantity",
                "box_code",
                "quad_norm_json",
                "px_per_mm",
            }
            updates: dict[str, Any] = {}
            for key, value in fields.items():
                if key not in allowed or value is None:
                    if key == "box_code" and value is None and key in fields:
                        updates["box_code"] = None
                    continue
                updates[key] = value

            if "material" in updates:
                updates["material"] = str(updates["material"]).strip().upper()
            if "border_code" in updates:
                updates["border_code"] = _try_normalize_border(str(updates["border_code"]))
            if "rotation_deg" in updates:
                updates["rotation_deg"] = int(updates["rotation_deg"]) % 360
            if "quantity" in updates:
                updates["quantity"] = max(1, int(updates["quantity"]))

            old_box = existing["box_code"]
            final_box = old_box
            if "box_code" in updates:
                new_box = updates["box_code"]
                if isinstance(new_box, str):
                    new_box = new_box.strip() or None
                    if new_box and new_box.isdigit() and len(new_box) < 3:
                        new_box = new_box.zfill(3)
                updates["box_code"] = new_box
                updates["status"] = "in_box" if new_box else "removed"
                final_box = new_box

            if final_box:
                final_size = str(updates.get("size_category", existing["size_category"]))
                final_mat = str(updates.get("material", existing["material"]))
                final_sym = str(updates.get("symmetry", existing["symmetry"]))
                final_border = str(updates.get("border_code", existing["border_code"]))
                if tags is not None:
                    final_tags = tags
                else:
                    tag_rows = conn.execute(
                        """
                        SELECT t.display_name
                        FROM tags t
                        JOIN napkin_tags nt ON nt.tag_id = t.id
                        WHERE nt.napkin_id = ?
                        """,
                        (napkin_id,),
                    ).fetchall()
                    final_tags = [str(r["display_name"]) for r in tag_rows]
                self._validate_box_compatibility(
                    conn,
                    final_box,
                    size_category=final_size,
                    material=final_mat,
                    symmetry=final_sym,
                    border_code=final_border,
                    tags=final_tags,
                )

            if "box_code" in updates:
                new_box = updates["box_code"]
                if new_box:
                    conn.execute(
                        "INSERT OR IGNORE INTO boxes (code, size_category, material) VALUES (?, ?, ?)",
                        (
                            new_box,
                            updates.get("size_category", existing["size_category"]),
                            updates.get("material", existing["material"]),
                        ),
                    )
                if new_box != old_box:
                    if old_box is None and new_box is not None:
                        ev_type = "placed"
                    elif old_box is not None and new_box is None:
                        ev_type = "removed"
                    else:
                        ev_type = "moved"
                    conn.execute(
                        """
                        INSERT INTO box_events (napkin_id, from_box, to_box, event_type, note)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (napkin_id, old_box, new_box, ev_type, box_event_note.strip()),
                    )

            if updates:
                set_clause = ", ".join(f"{k} = ?" for k in updates)
                params = list(updates.values()) + [napkin_id]
                conn.execute(
                    f"UPDATE napkins SET {set_clause}, updated_at = datetime('now') WHERE id = ?",
                    params,
                )

            if tags is not None:
                self._attach_tags(conn, napkin_id, tags, auto_tags=auto_tags)

            self._sync_fts(conn, napkin_id)
            row = conn.execute("SELECT * FROM napkins WHERE id = ?", (napkin_id,)).fetchone()
            assert row is not None
            return self._hydrate_napkin(conn, row, include_events=True)

    def delete_napkin(self, napkin_id: int) -> list[str | None] | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT cropped_path, thumbnail_path, mat_path, raw_path FROM napkins WHERE id = ?",
                (napkin_id,),
            ).fetchone()
            if row is None:
                return None
            paths = [
                row["cropped_path"],
                row["thumbnail_path"],
                row["mat_path"],
                row["raw_path"],
            ]
            conn.execute("DELETE FROM napkins_fts WHERE rowid = ?", (napkin_id,))
            conn.execute("DELETE FROM napkins WHERE id = ?", (napkin_id,))
            return paths

    def search_napkins(
        self,
        *,
        q: str | None = None,
        tags: list[str] | None = None,
        tag_mode: str = "and",
        size_category: str | None = None,
        material: str | None = None,
        symmetry: str | None = None,
        border_code: str | None = None,
        box_code: str | None = None,
        status: str | None = None,
        min_size_cm: float | None = None,
        max_size_cm: float | None = None,
        min_quantity: int | None = None,
        max_quantity: int | None = None,
        sort: str = "newest",
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        clauses: list[str] = []
        params: list[Any] = []
        joins: list[str] = []

        if q and q.strip():
            fts_q = _safe_fts_query(q)
            if fts_q:
                joins.append("JOIN napkins_fts fts ON fts.rowid = n.id")
                clauses.append("napkins_fts MATCH ?")
                params.append(fts_q)

        cleaned_tags = [normalize_tag_key(t) for t in (tags or []) if t.strip()]
        if cleaned_tags:
            placeholders = ",".join("?" for _ in cleaned_tags)
            if tag_mode.lower() == "or":
                clauses.append(
                    f"""
                    EXISTS (
                        SELECT 1 FROM napkin_tags nt
                        JOIN tags t ON t.id = nt.tag_id
                        WHERE nt.napkin_id = n.id AND t.name IN ({placeholders})
                    )
                    """
                )
                params.extend(cleaned_tags)
            else:
                clauses.append(
                    f"""
                    (
                        SELECT COUNT(DISTINCT t.name)
                        FROM napkin_tags nt
                        JOIN tags t ON t.id = nt.tag_id
                        WHERE nt.napkin_id = n.id AND t.name IN ({placeholders})
                    ) = ?
                    """
                )
                params.extend(cleaned_tags)
                params.append(len(set(cleaned_tags)))

        if size_category and size_category.strip():
            clauses.append("n.size_category = ?")
            params.append(size_category.strip())
        if material and material.strip():
            clauses.append("n.material = ?")
            params.append(material.strip().upper())
        if symmetry and symmetry.strip():
            clauses.append("n.symmetry = ?")
            params.append(symmetry.strip())
        if border_code and border_code.strip():
            clauses.append("n.border_code = ?")
            params.append(_try_normalize_border(border_code))
        if box_code and box_code.strip():
            bc = box_code.strip()
            if bc.isdigit() and len(bc) < 3:
                bc = bc.zfill(3)
            clauses.append("n.box_code = ?")
            params.append(bc)
        if status and status.strip() in {"in_box", "removed"}:
            clauses.append("n.status = ?")
            params.append(status.strip())
        if min_size_cm is not None:
            clauses.append("MAX(n.width_mm, n.height_mm) >= ?")
            params.append(float(min_size_cm) * 10.0)
        if max_size_cm is not None:
            clauses.append("MAX(n.width_mm, n.height_mm) <= ?")
            params.append(float(max_size_cm) * 10.0)
        if min_quantity is not None:
            clauses.append("n.quantity >= ?")
            params.append(int(min_quantity))
        if max_quantity is not None:
            clauses.append("n.quantity <= ?")
            params.append(int(max_quantity))

        join_sql = " ".join(joins)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        order_map = {
            "newest": "n.created_at DESC, n.id DESC",
            "oldest": "n.created_at ASC, n.id ASC",
            "name": "n.name COLLATE NOCASE ASC, n.id DESC",
            "size_asc": "MAX(n.width_mm, n.height_mm) ASC, n.id DESC",
            "size_desc": "MAX(n.width_mm, n.height_mm) DESC, n.id DESC",
            "quantity_desc": "n.quantity DESC, n.id DESC",
        }
        order_sql = order_map.get(sort, order_map["newest"])

        with self.db.connect() as conn:
            total = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM napkins n {join_sql} {where_sql}",
                    params,
                ).fetchone()[0]
            )
            rows = conn.execute(
                f"""
                SELECT n.*
                FROM napkins n
                {join_sql}
                {where_sql}
                ORDER BY {order_sql}
                LIMIT ? OFFSET ?
                """,
                params + [max(1, min(limit, 500)), max(0, offset)],
            ).fetchall()
            items = self._hydrate_napkins_batch(conn, rows)

        return {"items": items, "total": total}

    # ------------------------------------------------------------------
    # Visual embeddings (Phase 7 online similarity learning)
    # ------------------------------------------------------------------

    def upsert_embedding(self, napkin_id: int, embedding: list[float]) -> None:
        if not embedding:
            return
        payload = json.dumps([round(float(v), 5) for v in embedding])
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO napkin_embeddings (napkin_id, embedding_json, updated_at)
                VALUES (?, ?, datetime('now'))
                ON CONFLICT(napkin_id) DO UPDATE SET
                    embedding_json = excluded.embedding_json,
                    updated_at = datetime('now')
                """,
                (napkin_id, payload),
            )

    def list_embeddings_with_metadata(self) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    e.napkin_id,
                    e.embedding_json,
                    n.material,
                    n.symmetry,
                    n.border_code,
                    n.shape,
                    GROUP_CONCAT(t.display_name, '|') AS tags_joined
                FROM napkin_embeddings e
                JOIN napkins n ON n.id = e.napkin_id
                LEFT JOIN napkin_tags nt ON nt.napkin_id = n.id
                LEFT JOIN tags t ON t.id = nt.tag_id
                GROUP BY e.napkin_id
                """
            ).fetchall()

        results: list[dict[str, Any]] = []
        for r in rows:
            try:
                emb = json.loads(r["embedding_json"])
            except Exception:
                continue
            if not isinstance(emb, list) or not emb:
                continue
            tags_raw = r["tags_joined"] or ""
            tag_names = [t for t in tags_raw.split("|") if t]
            results.append(
                {
                    "napkin_id": int(r["napkin_id"]),
                    "embedding": emb,
                    "material": str(r["material"] or ""),
                    "symmetry": str(r["symmetry"] or ""),
                    "border_code": str(r["border_code"] or ""),
                    "shape": str(r["shape"] or "szögletes"),
                    "tag_names": tag_names,
                }
            )
        return results

    def list_napkin_ids_missing_embeddings(self, limit: int = 200) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT n.id, n.cropped_path, n.shape
                FROM napkins n
                LEFT JOIN napkin_embeddings e ON e.napkin_id = n.id
                WHERE e.napkin_id IS NULL
                ORDER BY n.id DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Perceptual duplicate detection hashes (10k+ fast scan)
    # ------------------------------------------------------------------

    def upsert_hashes(
        self,
        napkin_id: int,
        p_hashes: list[int],
        c_hashes: list[int],
    ) -> None:
        if len(p_hashes) != 4 or len(c_hashes) != 4:
            raise ValueError("Pontos 4 forgatott pHash és cHash érték szükséges.")
        p_payload = json.dumps([str(int(v) & 0xFFFFFFFFFFFFFFFF) for v in p_hashes])
        c_payload = json.dumps([str(int(v) & 0xFFFFFFFFFFFFFFFF) for v in c_hashes])
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO napkin_hashes (napkin_id, p_hashes_json, c_hashes_json, updated_at)
                VALUES (?, ?, ?, datetime('now'))
                ON CONFLICT(napkin_id) DO UPDATE SET
                    p_hashes_json = excluded.p_hashes_json,
                    c_hashes_json = excluded.c_hashes_json,
                    updated_at = datetime('now')
                """,
                (napkin_id, p_payload, c_payload),
            )

    def list_hashes_with_metadata(self) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    h.napkin_id,
                    h.p_hashes_json,
                    h.c_hashes_json,
                    n.name,
                    n.box_code,
                    n.size_category,
                    n.width_mm,
                    n.height_mm,
                    n.shape,
                    n.material,
                    n.quantity,
                    n.thumbnail_path,
                    n.cropped_path
                FROM napkin_hashes h
                JOIN napkins n ON n.id = h.napkin_id
                """
            ).fetchall()

        results: list[dict[str, Any]] = []
        for r in rows:
            try:
                p_list = [int(v) & 0xFFFFFFFFFFFFFFFF for v in json.loads(r["p_hashes_json"])]
                c_list = [int(v) & 0xFFFFFFFFFFFFFFFF for v in json.loads(r["c_hashes_json"])]
            except Exception:
                continue
            if len(p_list) != 4 or len(c_list) != 4:
                continue
            results.append(
                {
                    "napkin_id": int(r["napkin_id"]),
                    "p_hashes": p_list,
                    "c_hashes": c_list,
                    "name": str(r["name"] or ""),
                    "box_code": r["box_code"],
                    "size_category": str(r["size_category"] or ""),
                    "width_mm": float(r["width_mm"]),
                    "height_mm": float(r["height_mm"]),
                    "shape": str(r["shape"] or "szögletes"),
                    "material": str(r["material"] or ""),
                    "quantity": int(r["quantity"] or 1),
                    "thumbnail_path": str(r["thumbnail_path"] or ""),
                    "cropped_path": str(r["cropped_path"] or ""),
                }
            )
        return results

    def list_napkin_ids_missing_hashes(self, limit: int = 200) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT n.id, n.cropped_path, n.shape
                FROM napkins n
                LEFT JOIN napkin_hashes h ON h.napkin_id = n.id
                WHERE h.napkin_id IS NULL
                ORDER BY n.id DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
        return [dict(r) for r in rows]
