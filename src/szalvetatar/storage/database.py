from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import sqlite3
import unicodedata

DEFAULT_HUNGARIAN_TAGS: tuple[str, ...] = (
    # Themes from Excel
    "Állat",
    "Csíkos",
    "Csillag",
    "Egyéb",
    "Egyszínű",
    "Élelmiszer",
    "Esküvő",
    "Faerezet",
    "Fonott",
    "Geometriai",
    "Gyümölcs",
    "Halloween",
    "Ház",
    "Húsvét",
    "Írás",
    "Jármű",
    "Játék",
    "Karácsony",
    "Kockás",
    "Levél",
    "Márvány",
    "Mese",
    "Népi",
    "Nosztalgia",
    "Pöttyös",
    "Reklám",
    "Ruha",
    "Sport",
    "Szív",
    "Terítés",
    "Textil",
    "Újév",
    "Virág",
    "Zene",
    "Zöldség",
    # Common sub-themes & seasons
    "Hópihe",
    "Tél",
    "Ősz",
    "Tavasz",
    "Nyár",
    "Szülinap",
    "Buli",
    "Város",
    "Kert",
    "Gomba",
    # Common colors
    "Fehér",
    "Piros",
    "Kék",
    "Zöld",
    "Citrom",
    "Narancs",
    "Rózsaszín",
    "Lila",
    "Türkiz",
    "Barack",
    "Bordó",
    "Barna",
    "Arany",
    "Ezüst",
    "Fekete",
    "Drapp",
)


def normalize_tag_key(name: str) -> str:
    """Normalize a Hungarian tag name into a case- and diacritic-insensitive unique key."""
    cleaned = " ".join(name.strip().split())
    decomposed = unicodedata.normalize("NFKD", cleaned)
    ascii_folded = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return ascii_folded.casefold()


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS boxes (
    code TEXT PRIMARY KEY,
    shelf_side TEXT DEFAULT '',
    shelf_row INTEGER,
    shelf_depth TEXT DEFAULT '',
    size_category TEXT DEFAULT '',
    material TEXT DEFAULT '',
    symmetry TEXT DEFAULT '',
    border_codes TEXT DEFAULT '',
    themes TEXT DEFAULT '',
    lock_symmetry INTEGER NOT NULL DEFAULT 0,
    lock_border INTEGER NOT NULL DEFAULT 0,
    lock_themes INTEGER NOT NULL DEFAULT 0,
    legacy_count INTEGER DEFAULT 0,
    is_empty INTEGER DEFAULT 0,
    notes TEXT DEFAULT '',
    updated_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS napkins (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT DEFAULT '',
    notes TEXT DEFAULT '',
    width_mm REAL NOT NULL,
    height_mm REAL NOT NULL,
    size_category TEXT NOT NULL,
    shape TEXT NOT NULL DEFAULT 'szögletes',
    material TEXT NOT NULL DEFAULT 'T',
    symmetry TEXT DEFAULT '',
    border_code TEXT DEFAULT '',
    rotation_deg INTEGER DEFAULT 0,
    quantity INTEGER NOT NULL DEFAULT 1,
    box_code TEXT REFERENCES boxes(code) ON UPDATE CASCADE ON DELETE SET NULL,
    status TEXT NOT NULL DEFAULT 'in_box',
    cropped_path TEXT NOT NULL,
    thumbnail_path TEXT NOT NULL,
    mat_path TEXT,
    raw_path TEXT,
    quad_norm_json TEXT,
    px_per_mm REAL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS tags (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    usage_count INTEGER NOT NULL DEFAULT 0,
    last_used_at TEXT
);

CREATE TABLE IF NOT EXISTS napkin_tags (
    napkin_id INTEGER NOT NULL REFERENCES napkins(id) ON DELETE CASCADE,
    tag_id INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
    source TEXT NOT NULL DEFAULT 'manual',
    PRIMARY KEY (napkin_id, tag_id)
);

CREATE TABLE IF NOT EXISTS box_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    napkin_id INTEGER NOT NULL REFERENCES napkins(id) ON DELETE CASCADE,
    from_box TEXT,
    to_box TEXT,
    event_type TEXT NOT NULL,
    note TEXT DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS napkin_embeddings (
    napkin_id INTEGER PRIMARY KEY REFERENCES napkins(id) ON DELETE CASCADE,
    embedding_json TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS napkin_hashes (
    napkin_id INTEGER PRIMARY KEY REFERENCES napkins(id) ON DELETE CASCADE,
    p_hashes_json TEXT NOT NULL,
    c_hashes_json TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE VIRTUAL TABLE IF NOT EXISTS napkins_fts USING fts5(
    name,
    notes,
    tags_text,
    box_code,
    size_category,
    symmetry,
    border_code,
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE INDEX IF NOT EXISTS idx_napkins_box ON napkins(box_code);
CREATE INDEX IF NOT EXISTS idx_napkins_size ON napkins(size_category);
CREATE INDEX IF NOT EXISTS idx_napkins_material ON napkins(material);
CREATE INDEX IF NOT EXISTS idx_napkins_created ON napkins(created_at DESC);
"""


class Database:
    """SQLite database manager configured with WAL mode, foreign keys, and FTS5."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self, seed_tags: bool = True) -> None:
        with self.connect() as conn:
            conn.executescript(_SCHEMA_SQL)
            cols = {
                str(r["name"]) for r in conn.execute("PRAGMA table_info(napkins)").fetchall()
            }
            if "quantity" not in cols:
                conn.execute(
                    "ALTER TABLE napkins ADD COLUMN quantity INTEGER NOT NULL DEFAULT 1"
                )
            box_cols = {
                str(r["name"]) for r in conn.execute("PRAGMA table_info(boxes)").fetchall()
            }
            for lock_col in ("lock_symmetry", "lock_border", "lock_themes"):
                if lock_col not in box_cols:
                    conn.execute(
                        f"ALTER TABLE boxes ADD COLUMN {lock_col} INTEGER NOT NULL DEFAULT 0"
                    )
            # Migrate legacy 'Æ' border notation to '∅'.
            conn.execute(
                "UPDATE napkins SET border_code = REPLACE(border_code, 'Æ', '∅') WHERE border_code LIKE '%Æ%'"
            )
            conn.execute(
                "UPDATE boxes SET border_codes = REPLACE(border_codes, 'Æ', '∅') WHERE border_codes LIKE '%Æ%'"
            )
            if seed_tags:
                conn.executemany(
                    "INSERT OR IGNORE INTO tags (name, display_name) VALUES (?, ?)",
                    [(normalize_tag_key(t), t) for t in DEFAULT_HUNGARIAN_TAGS],
                )
