export type AppTab = "scan" | "catalog" | "boxes";
export type ReadyStreamMode = "overlay" | "crop" | "mat";

export interface LiveDetectionStatus {
  active: boolean;
  detected: boolean;
  stable: boolean;
  stability_score: number;
  shape?: string | null;
  suggested_size_category?: string | null;
  unfolded_width_mm?: number | null;
  unfolded_height_mm?: number | null;
  folded_width_cm?: number | null;
  folded_height_cm?: number | null;
  angle_deg?: number | null;
  confidence: number;
  quad_norm?: QuadNorm | null;
  latency_ms: number;
}

export interface ScannerStatus {
  online: boolean;
  camera_open: boolean;
  camera_index?: number | null;
  preview_resolution?: [number, number];
  fps?: number;
  fourcc?: string;
  stream_fps?: number;
  calibrated: boolean;
  has_empty_mat_reference: boolean;
  calibrated_at?: number | null;
  calibration_age_seconds?: number | null;
  scans_since_calibration?: number;
  exposure_auto?: boolean;
  exposure_value?: number | null;
  capturing?: boolean;
}

export interface CalibrationResult {
  image_size: [number, number];
  detected_markers: number;
  detected_corners: number;
  reprojection_error_mm: number;
  px_per_mm_approx: number;
  legacy_pattern_used: boolean;
  mat_roi_mm: number[] | null;
}

export interface ReferenceResult {
  mat_roi_mm: number[];
  message: string;
}

export type QuadNorm = [
  [number, number],
  [number, number],
  [number, number],
  [number, number],
];

export interface TagSuggestion {
  name: string;
  confidence: number;
  category: string;
}

export interface ClassificationResult {
  material: string;
  material_confidence: number;
  symmetry: string;
  symmetry_confidence: number;
  has_edge: boolean;
  has_corner: boolean;
  has_center: boolean;
  border_code: string;
  border_confidence: number;
  suggested_tags: TagSuggestion[];
  dominant_colors: string[];
  similar_napkin_ids: number[];
  engine: string;
}

export interface BulkClassifyResult {
  processed: number;
  updated: number;
  tags_added: number;
}

export interface DuplicateMatch {
  napkin_id: number;
  name: string;
  box_code: string | null;
  size_category: string;
  width_mm?: number;
  height_mm?: number;
  material?: string;
  quantity?: number;
  thumbnail_path: string;
  cropped_path?: string;
  similarity: number;
  phash_distance: number;
  chash_distance: number;
}

export interface SiftKeypointMatch {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
}

export interface SiftComparisonResult {
  capture_id: string;
  napkin_id: number;
  similarity: number;
  matches: SiftKeypointMatch[];
  inlier_count: number;
  good_match_count: number;
  keypoints_new: number;
  keypoints_existing: number;
}

export interface CaptureResult {
  capture_id: string;
  shape: string;
  suggested_size_category: string;
  unfolded_width_mm: number;
  unfolded_height_mm: number;
  folded_width_cm: number;
  folded_height_cm: number;
  angle_deg: number;
  rectangularity: number;
  circularity: number;
  solidity: number;
  confidence: number;
  notes: string[];
  cropped_url: string;
  mat_url: string;
  overlay_url: string;
  raw_url: string | null;
  quad_norm: QuadNorm;
  rotation_deg: number;
  classification?: ClassificationResult | null;
  duplicates?: DuplicateMatch[];
}

export interface TagItem {
  id: number;
  name: string;
  display_name: string;
  usage_count: number;
  last_used_at: string | null;
}

export interface TagListResponse {
  items: TagItem[];
  quick_tags: TagItem[];
}

export interface BoxItem {
  code: string;
  shelf_side: string;
  shelf_row: number | null;
  shelf_depth: string;
  size_category: string;
  material: string;
  symmetry: string;
  border_codes: string;
  themes: string;
  lock_symmetry?: boolean;
  lock_border?: boolean;
  lock_themes?: boolean;
  legacy_count: number;
  scanned_count: number;
  is_empty: boolean;
  notes: string;
  score?: number;
  match_reasons?: string[];
}

export interface DetectedBoxContents {
  size_categories: string[];
  materials: string[];
  symmetries: string[];
  border_codes: string[];
  tags: string[];
}

export interface BoxThemeCount {
  name: string;
  count: number;
}

export interface BoxSummary {
  box: BoxItem;
  napkin_count: number;
  theme_counts: BoxThemeCount[];
  untagged_count: number;
  detected_contents?: DetectedBoxContents;
}

export interface NapkinBoxCandidateAttrs {
  size_category: string;
  material: string;
  symmetry: string;
  border_code: string;
  tags: string[];
}

export interface BoxEvent {
  id: number;
  napkin_id: number;
  from_box: string | null;
  to_box: string | null;
  event_type: "placed" | "removed" | "moved" | string;
  note: string;
  created_at: string;
}

export interface NapkinItem {
  id: number;
  name: string;
  notes: string;
  width_mm: number;
  height_mm: number;
  size_category: string;
  shape: string;
  material: string;
  symmetry: string;
  border_code: string;
  rotation_deg: number;
  quantity: number;
  box_code: string | null;
  status: "in_box" | "removed" | string;
  cropped_path: string;
  thumbnail_path: string;
  mat_path: string | null;
  raw_path: string | null;
  quad_norm: QuadNorm | null;
  px_per_mm: number | null;
  created_at: string;
  updated_at: string;
  tags: Array<{ id: number; name: string; display_name: string; source: string }>;
  tag_names: string[];
  box: BoxItem | null;
  box_events?: BoxEvent[];
}

export const SIZE_CATEGORIES = [
  "13",
  "15",
  "18",
  "21",
  "23",
  "extra nagy",
  "mini",
  "fagyis",
  "kis hosszú",
  "nagy hosszú",
  "kerek",
  "figurás",
] as const;

export const MATERIALS = [
  { code: "T", label: "Tissou" },
  { code: "N", label: "Normál" },
  { code: "R", label: "Régi" },
] as const;

export const SYMMETRY_PATTERNS = [
  "4E",
  "2+2Á",
  "2+2Sz",
  "4F",
  "4K",
  "3+1",
  "2+1+1",
  "1 o.",
  "2 o. átlós",
  "2 o. szomszédos",
  "3 o.",
  "egyszínű",
] as const;

export const BORDER_CODES = [
  "VVT",
  "VNT",
  "NVT",
  "NNT",
  "VV∅",
  "VN∅",
  "NV∅",
  "NN∅",
] as const;

export const SHELF_SIDES = ["Bal oldali polc", "Jobb oldali polc"] as const;

export function borderCodeFromFlags(
  hasEdge: boolean,
  hasCorner: boolean,
  hasCenter: boolean,
): string {
  return `${hasEdge ? "V" : "N"}${hasCorner ? "V" : "N"}${hasCenter ? "T" : "∅"}`;
}

export function normalizeBorderCodeHu(code: string): string {
  const c = (code || "").trim().toUpperCase();
  if (!c) return "";
  if (c === "EGYSZÍNŰ" || c === "EGYSZINU") return "NN∅";
  return c.replace(/[ÆS]$/, "∅");
}

function foldHuKey(value: string): string {
  return value
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .trim();
}

function splitBoxTokens(raw: string | undefined): string[] {
  if (!raw) return [];
  return raw
    .split(/[,;|]+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

export function checkBoxCompatibility(
  box: BoxItem,
  attrs: NapkinBoxCandidateAttrs,
): { compatible: boolean; reason?: string } {
  const boxSize = (box.size_category || "").trim();
  if (boxSize && attrs.size_category.trim().toLowerCase() !== boxSize.toLowerCase()) {
    return { compatible: false, reason: `Méret: ${boxSize}` };
  }

  const boxMat = (box.material || "").trim().toUpperCase();
  if (boxMat && attrs.material.trim().toUpperCase() !== boxMat) {
    return { compatible: false, reason: `Anyag: ${boxMat}` };
  }

  if (box.lock_symmetry) {
    const allowedSyms = splitBoxTokens(box.symmetry).map(foldHuKey);
    const napSym = foldHuKey(attrs.symmetry || "");
    if (allowedSyms.length > 0 && !allowedSyms.includes(napSym)) {
      return { compatible: false, reason: `Mátrix: ${box.symmetry}` };
    }
  }

  if (box.lock_border) {
    const allowedBorders = splitBoxTokens(box.border_codes).map((b) =>
      foldHuKey(normalizeBorderCodeHu(b)),
    );
    const napBorder = foldHuKey(normalizeBorderCodeHu(attrs.border_code || ""));
    if (allowedBorders.length > 0 && !allowedBorders.includes(napBorder)) {
      return { compatible: false, reason: `Szél: ${box.border_codes.replace(/Æ/g, "∅")}` };
    }
  }

  if (box.lock_themes) {
    const allowedThemes = splitBoxTokens(box.themes).map(foldHuKey);
    const napTags = new Set(attrs.tags.map(foldHuKey).filter(Boolean));
    if (allowedThemes.length > 0 && !allowedThemes.some((t) => napTags.has(t))) {
      return { compatible: false, reason: `Téma: ${box.themes}` };
    }
  }

  return { compatible: true };
}

export function borderFlagsFromCode(code: string): {
  hasEdge: boolean;
  hasCorner: boolean;
  hasCenter: boolean;
} {
  const c = (code || "").trim().toUpperCase();
  if (c === "EGYSZÍNŰ" || c === "EGYSZINU") {
    return { hasEdge: false, hasCorner: false, hasCenter: false };
  }
  return {
    hasEdge: c.startsWith("V"),
    hasCorner: c.length >= 2 && c[1] === "V",
    hasCenter: c.endsWith("T"),
  };
}
