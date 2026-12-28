from __future__ import annotations

from pydantic import BaseModel, Field

from szalvetatar.config import DEFAULT_FOLD_DIVISOR


class TagCreateRequest(BaseModel):
    display_name: str = Field(min_length=1, max_length=64)


class BoxUpsertRequest(BaseModel):
    code: str = Field(min_length=1, max_length=16)
    shelf_side: str | None = None
    shelf_row: int | None = None
    shelf_depth: str | None = None
    size_category: str | None = None
    material: str | None = None
    symmetry: str | None = None
    border_codes: str | None = None
    themes: str | None = None
    lock_symmetry: bool | None = None
    lock_border: bool | None = None
    lock_themes: bool | None = None
    legacy_count: int | None = None
    is_empty: bool | None = None
    notes: str | None = None


class CommitScanRequest(BaseModel):
    capture_id: str = Field(min_length=1)
    name: str = ""
    notes: str = ""
    width_mm: float = Field(gt=0.0)
    height_mm: float = Field(gt=0.0)
    size_category: str = Field(min_length=1)
    shape: str = "szögletes"
    material: str = "T"
    symmetry: str = ""
    border_code: str = ""
    rotation_deg: int = 0
    quantity: int = Field(default=1, ge=1)
    box_code: str | None = None
    tags: list[str] = Field(default_factory=list)
    auto_tags: list[str] = Field(default_factory=list)
    quad_norm: list[list[float]] | None = None
    px_per_mm: float | None = None
    save_raw: bool = False


class NapkinUpdateRequest(BaseModel):
    name: str | None = None
    notes: str | None = None
    width_mm: float | None = Field(default=None, gt=0.0)
    height_mm: float | None = Field(default=None, gt=0.0)
    size_category: str | None = None
    shape: str | None = None
    material: str | None = None
    symmetry: str | None = None
    border_code: str | None = None
    rotation_deg: int | None = None
    quantity: int | None = Field(default=None, ge=1)
    box_code: str | None = None
    box_event_note: str = ""
    tags: list[str] | None = None
    auto_tags: list[str] | None = None


class ExportZipRequest(BaseModel):
    ids: list[int] = Field(default_factory=list)


class BulkClassifyRequest(BaseModel):
    ids: list[int] = Field(default_factory=list)
    only_untagged: bool = False
    apply_matrix: bool = True
    apply_material: bool = False
    min_confidence: float = Field(default=0.68, ge=0.1, le=1.0)
