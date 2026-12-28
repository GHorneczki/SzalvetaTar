from __future__ import annotations

from enum import Enum

from szalvetatar.config import (
    ELONGATED_ASPECT_RATIO,
    FAGYIS_MAX_LONG_MM,
    FAGYIS_MAX_SHORT_MM,
    KIS_HOSSZU_MAX_LONG_MM,
    KIS_HOSSZU_MAX_SHORT_MM,
    MINI_MAX_MM,
    NAGY_HOSSZU_MAX_LONG_MM,
    NAGY_HOSSZU_MAX_SHORT_MM,
    SIZE_TOLERANCE_MM,
    STANDARD_SQUARE_BOX_LIMITS_MM,
)


class Material(str, Enum):
    REGI = "R"
    NORMAL = "N"
    TISSOU = "T"


class NapkinShape(str, Enum):
    RECTANGULAR = "szögletes"
    ROUND = "kerek"
    SHAPED = "figurás"


class SizeCategory(str, Enum):
    MINI = "mini"
    FAGYIS = "fagyis"
    SIZE_13 = "13"
    SIZE_15 = "15"
    SIZE_18 = "18"
    SIZE_21 = "21"
    SIZE_23 = "23"
    EXTRA_NAGY = "extra nagy"
    KIS_HOSSZU = "kis hosszú"
    NAGY_HOSSZU = "nagy hosszú"
    KEREK = "kerek"
    FIGURAS = "figurás"


class SymmetryPattern(str, Enum):
    FOUR_SAME = "4E"
    FOUR_DIFF = "4K"
    FOUR_CONT = "4F"
    THREE_PLUS_ONE = "3+1"
    TWO_TWO_DIAG = "2+2Á"
    TWO_TWO_ADJ = "2+2Sz"
    TWO_ONE_ONE = "2+1+1"
    ONE_SIDED = "1 o."
    TWO_SIDED_DIAG = "2 o. átlós"
    TWO_SIDED_ADJ = "2 o. szomszédos"
    THREE_SIDED = "3 o."
    SOLID = "egyszínű"


class BorderCode(str, Enum):
    VVT = "VVT"
    VNT = "VNT"
    NVT = "NVT"
    NNT = "NNT"
    VV_EMPTY = "VV∅"
    VN_EMPTY = "VN∅"
    NV_EMPTY = "NV∅"
    NN_EMPTY = "NN∅"


_BORDER_CODE_ALIASES: dict[str, BorderCode] = {
    "VVT": BorderCode.VVT,
    "VNT": BorderCode.VNT,
    "NVT": BorderCode.NVT,
    "NNT": BorderCode.NNT,
    "VV∅": BorderCode.VV_EMPTY,
    "VVÆ": BorderCode.VV_EMPTY,
    "VVS": BorderCode.VV_EMPTY,
    "VN∅": BorderCode.VN_EMPTY,
    "VNÆ": BorderCode.VN_EMPTY,
    "VNS": BorderCode.VN_EMPTY,
    "NV∅": BorderCode.NV_EMPTY,
    "NVÆ": BorderCode.NV_EMPTY,
    "NVS": BorderCode.NV_EMPTY,
    "NN∅": BorderCode.NN_EMPTY,
    "NNÆ": BorderCode.NN_EMPTY,
    "NNS": BorderCode.NN_EMPTY,
    "EGYSZÍNŰ": BorderCode.NN_EMPTY,
    "EGYSZINU": BorderCode.NN_EMPTY,
}


def normalize_border_code(raw: str) -> BorderCode:
    """Normalize a border/corner/center shorthand (e.g. 'NVS', 'NV∅', 'NVÆ', 'egyszínű')."""
    cleaned = raw.strip().upper()
    if cleaned in _BORDER_CODE_ALIASES:
        return _BORDER_CODE_ALIASES[cleaned]
    raise ValueError(f"Ismeretlen szél/sarok kód: {raw!r}")


def classify_size_category(
    folded_width_mm: float,
    folded_height_mm: float,
    shape: NapkinShape,
) -> SizeCategory:
    """Suggest a storage box size category from folded napkin dimensions (mm)."""
    if shape == NapkinShape.ROUND:
        return SizeCategory.KEREK
    if shape == NapkinShape.SHAPED:
        return SizeCategory.FIGURAS

    if folded_width_mm <= 0 or folded_height_mm <= 0:
        raise ValueError("A méreteknek pozitívnak kell lenniük.")

    short_side = min(folded_width_mm, folded_height_mm)
    long_side = max(folded_width_mm, folded_height_mm)
    tol = SIZE_TOLERANCE_MM

    if (long_side / short_side) >= ELONGATED_ASPECT_RATIO:
        if long_side <= FAGYIS_MAX_LONG_MM + tol and short_side <= FAGYIS_MAX_SHORT_MM + tol:
            return SizeCategory.FAGYIS
        if (
            long_side <= KIS_HOSSZU_MAX_LONG_MM + tol
            and short_side <= KIS_HOSSZU_MAX_SHORT_MM + tol
        ):
            return SizeCategory.KIS_HOSSZU
        if (
            long_side <= NAGY_HOSSZU_MAX_LONG_MM + tol
            and short_side <= NAGY_HOSSZU_MAX_SHORT_MM + tol
        ):
            return SizeCategory.NAGY_HOSSZU

    if long_side <= MINI_MAX_MM + tol:
        return SizeCategory.MINI

    for limit_mm, category_value in STANDARD_SQUARE_BOX_LIMITS_MM:
        if long_side <= limit_mm + tol:
            return SizeCategory(category_value)

    return SizeCategory.EXTRA_NAGY
