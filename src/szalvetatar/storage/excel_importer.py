from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re
from typing import Any

from openpyxl import load_workbook
from openpyxl.worksheet.worksheet import Worksheet

from szalvetatar.storage.repository import CatalogRepository

_BOX_CODE_RE = re.compile(r"^(\d{1,3})\*?$")
_SIZE_MAT_RE = re.compile(r"^(\d{2}|KH|H|K)([RNT])$", re.IGNORECASE)
_BORDER_TOKEN_RE = re.compile(r"^(VV|VN|NV|NN)[T∅ÆS]$", re.IGNORECASE)


def _cell_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _build_resolved_grid(ws: Worksheet) -> list[list[Any]]:
    """Expand merged cells into a 2D list (0-indexed) holding top-left values."""
    max_r = ws.max_row or 0
    max_c = ws.max_column or 0
    grid: list[list[Any]] = [
        [ws.cell(r, c).value for c in range(1, max_c + 1)]
        for r in range(1, max_r + 1)
    ]
    for m_range in ws.merged_cells.ranges:
        val = grid[m_range.min_row - 1][m_range.min_col - 1]
        for r in range(m_range.min_row - 1, m_range.max_row):
            for c in range(m_range.min_col - 1, m_range.max_col):
                grid[r][c] = val
    return grid


def _parse_size_material(raw: str) -> tuple[str, str]:
    cleaned = " ".join(raw.strip().split())
    if not cleaned:
        return "", ""
    low = cleaned.casefold()
    if low == "sf" or "spec" in low:
        return "figurás", ""
    if low == "fagyis":
        return "fagyis", ""
    if low == "mini":
        return "mini", ""
    if "kis hosszú" in low or "kis hosszu" in low:
        return "kis hosszú", ""
    if "nagy hosszú" in low or "nagy hosszu" in low:
        return "nagy hosszú", ""
    if "extra nagy" in low:
        return "extra nagy", ""
    if low == "kerek":
        return "kerek", ""
    if low in {"kv"}:
        return "kerek", ""
    if low == "kh":
        return "kis hosszú", ""

    match = _SIZE_MAT_RE.match(cleaned.replace(" ", ""))
    if match:
        prefix, mat = match.group(1).upper(), match.group(2).upper()
        if prefix == "KH":
            return "kis hosszú", mat
        if prefix == "H":
            return "nagy hosszú", mat
        if prefix == "K":
            return "kerek", mat
        return prefix, mat

    if cleaned.isdigit():
        return cleaned, ""
    return cleaned, ""


def _parse_box_code(raw: Any) -> str | None:
    text = _cell_str(raw)
    match = _BOX_CODE_RE.match(text)
    if not match:
        return None
    num = int(match.group(1))
    if 1 <= num <= 999:
        return str(num).zfill(3)
    return None


def _parse_shelf_sheet(ws: Worksheet, repo: CatalogRepository) -> int:
    grid = _build_resolved_grid(ws)
    count = 0
    for r_idx, row in enumerate(grid):
        for c_idx, cell_val in enumerate(row):
            code = _parse_box_code(cell_val)
            if code is None:
                continue
            # Left shelf: D..H (0-indexed 3..7), Right shelf: M..R (0-indexed 12..17)
            if 3 <= c_idx <= 7:
                shelf_side = "Bal oldali polc"
                shelf_row_raw = _cell_str(row[0]) if len(row) > 0 else ""
                shelf_depth = _cell_str(row[1]) if len(row) > 1 else ""
            elif 12 <= c_idx <= 17:
                shelf_side = "Jobb oldali polc"
                shelf_row_raw = _cell_str(row[10]) if len(row) > 10 else ""
                shelf_depth = ""
            else:
                continue

            row_digits = re.match(r"(\d+)", shelf_row_raw)
            shelf_row = int(row_digits.group(1)) if row_digits else None

            below = _cell_str(grid[r_idx + 1][c_idx]) if r_idx + 1 < len(grid) else ""
            is_empty = below.casefold() == "üres"

            repo.upsert_box(
                code=code,
                shelf_side=shelf_side,
                shelf_row=shelf_row,
                shelf_depth=shelf_depth,
                is_empty=is_empty,
            )
            count += 1
    return count


def _clean_theme_token(raw: str) -> str:
    text = raw.strip().rstrip(":.").strip('"').strip()
    if not text or text.startswith("("):
        return ""
    if text.isdigit():
        return ""
    # Skip multi-word parenthetical descriptions or obvious typo markers
    if len(text) > 35:
        return ""
    return text


def _parse_contents_sheet(ws: Worksheet, repo: CatalogRepository) -> tuple[int, int]:
    grid = _build_resolved_grid(ws)
    if not grid:
        return 0, 0

    # Three side-by-side blocks: (code_col, size_col, sym_col, border_col, theme_start, theme_end, total_col)
    blocks = [
        (0, 1, 2, 3, 4, 23, 24),    # A..Y
        (25, 26, 27, 28, 29, 50, 51),  # Z..AZ
        (52, 53, 54, 55, 56, 73, 74),  # BA..BW
    ]

    box_acc: dict[str, dict[str, Any]] = {}
    discovered_tags: set[str] = set()

    for r_idx in range(1, len(grid)):
        row = grid[r_idx]
        for code_c, size_c, sym_c, border_c, t_start, t_end, total_c in blocks:
            if code_c >= len(row):
                continue
            code = _parse_box_code(row[code_c])
            if code is None:
                continue

            entry = box_acc.setdefault(
                code,
                {
                    "sizes": [],
                    "materials": [],
                    "syms": [],
                    "borders": [],
                    "themes": [],
                    "legacy_count": 0,
                },
            )

            size_raw = _cell_str(row[size_c]) if size_c < len(row) else ""
            sz, mat = _parse_size_material(size_raw)
            if sz and sz not in entry["sizes"]:
                entry["sizes"].append(sz)
            if mat and mat not in entry["materials"]:
                entry["materials"].append(mat)

            sym_raw = _cell_str(row[sym_c]) if sym_c < len(row) else ""
            if sym_raw and sym_raw not in entry["syms"]:
                entry["syms"].append(sym_raw)

            border_raw = _cell_str(row[border_c]).replace("Æ", "∅").replace("æ", "∅") if border_c < len(row) else ""
            if border_raw and border_raw != sym_raw:
                if border_raw not in entry["borders"]:
                    entry["borders"].append(border_raw)

            # Parse alternating (theme, count) columns inside the block
            c = t_start
            row_count_sum = 0
            while c <= min(t_end, len(row) - 1):
                name_raw = _cell_str(row[c])
                val_next = row[c + 1] if (c + 1) <= min(t_end, len(row) - 1) else None
                if isinstance(val_next, (int, float)):
                    row_count_sum += int(val_next)
                    theme = _clean_theme_token(name_raw)
                    # Avoid storing bare border tokens as themes
                    if theme and not _BORDER_TOKEN_RE.match(theme):
                        display = theme[0].upper() + theme[1:]
                        if display not in entry["themes"]:
                            entry["themes"].append(display)
                        discovered_tags.add(display)
                    c += 2
                else:
                    if isinstance(row[c], (int, float)):
                        row_count_sum += int(row[c])
                    c += 1

            if row_count_sum > 0:
                entry["legacy_count"] += row_count_sum
            elif total_c < len(row) and isinstance(row[total_c], (int, float)):
                # Fallback if row had only a total cell
                entry["legacy_count"] = max(entry["legacy_count"], int(row[total_c]))

    for code, data in box_acc.items():
        repo.upsert_box(
            code=code,
            size_category=data["sizes"][0] if data["sizes"] else None,
            material=data["materials"][0] if data["materials"] else None,
            symmetry=", ".join(data["syms"]) if data["syms"] else None,
            border_codes=", ".join(data["borders"]) if data["borders"] else None,
            themes=", ".join(data["themes"][:25]) if data["themes"] else None,
            legacy_count=data["legacy_count"],
        )

    tags_added = 0
    for tag_name in sorted(discovered_tags):
        # Skip overly noisy single-word notes that contain digits or weird punctuation
        if any(ch in tag_name for ch in ("(", ")", "*", "=", "?")):
            continue
        repo.ensure_tag(tag_name)
        tags_added += 1

    return len(box_acc), tags_added


def _parse_flat_sheet(ws: Worksheet, repo: CatalogRepository) -> tuple[int, int]:
    rows = list(ws.iter_rows(values_only=True))
    if len(rows) < 2:
        return 0, 0
    headers = [_cell_str(h).casefold() for h in rows[0]]
    if "code" not in headers and "dobozkod" not in headers and "dobozkód" not in headers:
        return 0, 0

    def _get(row: tuple[Any, ...], *names: str) -> str:
        for n in names:
            if n in headers:
                idx = headers.index(n)
                if idx < len(row):
                    return _cell_str(row[idx])
        return ""

    boxes = 0
    tags = 0
    for row in rows[1:]:
        code = _parse_box_code(_get(row, "code", "dobozkod", "dobozkód"))
        if not code:
            continue
        row_num_str = _get(row, "shelf_row", "sor")
        themes = _get(row, "themes", "tema", "téma", "cimkek", "címkék")
        repo.upsert_box(
            code=code,
            shelf_side=_get(row, "shelf_side", "polc") or None,
            shelf_row=int(row_num_str) if row_num_str.isdigit() else None,
            shelf_depth=_get(row, "shelf_depth", "melyseg", "mélység") or None,
            size_category=_get(row, "size_category", "meret", "méret") or None,
            material=_get(row, "material", "anyag", "alapanyag") or None,
            symmetry=_get(row, "symmetry", "matrix", "mátrix") or None,
            border_codes=_get(row, "border_codes", "szel_sarok", "szél/sarok").replace("Æ", "∅").replace("æ", "∅") or None,
            themes=themes or None,
        )
        boxes += 1
        for tok in re.split(r"[,;|]+", themes):
            cleaned = tok.strip()
            if cleaned:
                repo.ensure_tag(cleaned)
                tags += 1
    return boxes, tags


def import_boxes_from_excel(
    source: str | Path | bytes,
    repo: CatalogRepository,
) -> dict[str, int]:
    """Import box locations, contents, and theme tags from an Excel (.xlsx) workbook."""
    if isinstance(source, (bytes, bytearray)):
        wb = load_workbook(BytesIO(source), data_only=True)
    else:
        wb = load_workbook(str(source), data_only=True)

    boxes_imported = 0
    tags_imported = 0
    sheet_names = set(wb.sheetnames)

    if "Elhelyezés, dobozszámok" in sheet_names:
        boxes_imported = max(
            boxes_imported, _parse_shelf_sheet(wb["Elhelyezés, dobozszámok"], repo)
        )

    if "Dobozkódok és tartalmuk" in sheet_names:
        b_cnt, t_cnt = _parse_contents_sheet(wb["Dobozkódok és tartalmuk"], repo)
        boxes_imported = max(boxes_imported, b_cnt)
        tags_imported += t_cnt

    if boxes_imported == 0:
        for name in wb.sheetnames:
            b_cnt, t_cnt = _parse_flat_sheet(wb[name], repo)
            boxes_imported += b_cnt
            tags_imported += t_cnt

    return {
        "boxes_imported": boxes_imported,
        "tags_imported": tags_imported,
    }
