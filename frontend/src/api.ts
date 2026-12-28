import type {
  BoxItem,
  BoxSummary,
  BulkClassifyResult,
  CalibrationResult,
  CaptureResult,
  ClassificationResult,
  LiveDetectionStatus,
  NapkinItem,
  QuadNorm,
  ReferenceResult,
  ScannerStatus,
  SiftComparisonResult,
  TagItem,
  TagListResponse,
} from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), 30_000);
  let resp: Response;
  try {
    resp = await fetch(url, { ...init, signal: init?.signal ?? controller.signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new Error("A kérés időtúllépés miatt megszakadt — ellenőrizd a kamerát.");
    }
    throw err;
  } finally {
    window.clearTimeout(timeoutId);
  }
  if (!resp.ok) {
    let message = `HTTP ${resp.status}`;
    try {
      const data = (await resp.json()) as { detail?: string };
      if (data?.detail) {
        message = data.detail;
      }
    } catch {
      // ignore non-JSON error bodies
    }
    throw new Error(message);
  }
  return (await resp.json()) as T;
}

export const api = {
  getScannerStatus(): Promise<ScannerStatus> {
    return requestJson<ScannerStatus>("/api/scanner/status");
  },

  getLiveStatus(signal?: AbortSignal): Promise<LiveDetectionStatus> {
    return requestJson<LiveDetectionStatus>("/api/scanner/live", { signal });
  },

  openCamera(cameraIndex = 1): Promise<ScannerStatus> {
    return requestJson<ScannerStatus>("/api/scanner/camera/open", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ camera_index: cameraIndex }),
    });
  },

  closeCamera(): Promise<ScannerStatus> {
    return requestJson<ScannerStatus>("/api/scanner/camera/close", {
      method: "POST",
    });
  },

  setCameraExposure(payload: {
    auto?: boolean;
    exposure?: number;
    step?: number;
  }): Promise<ScannerStatus> {
    return requestJson<ScannerStatus>("/api/scanner/camera/exposure", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  calibrate(): Promise<CalibrationResult> {
    return requestJson<CalibrationResult>("/api/scanner/calibrate", {
      method: "POST",
    });
  },

  calibrateUpload(file: File): Promise<CalibrationResult> {
    const fd = new FormData();
    fd.append("file", file);
    return requestJson<CalibrationResult>("/api/scanner/calibrate/upload", {
      method: "POST",
      body: fd,
    });
  },

  captureReference(): Promise<ReferenceResult> {
    return requestJson<ReferenceResult>("/api/scanner/reference", {
      method: "POST",
    });
  },

  referenceUpload(file: File): Promise<ReferenceResult> {
    const fd = new FormData();
    fd.append("file", file);
    return requestJson<ReferenceResult>("/api/scanner/reference/upload", {
      method: "POST",
      body: fd,
    });
  },

  capture(): Promise<CaptureResult> {
    return requestJson<CaptureResult>("/api/scanner/capture", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ padding_mm: 2.0, save_raw: false }),
    });
  },

  captureUpload(file: File): Promise<CaptureResult> {
    const fd = new FormData();
    fd.append("file", file);
    return requestJson<CaptureResult>("/api/scanner/capture/upload", {
      method: "POST",
      body: fd,
    });
  },

  recropCapture(
    captureId: string,
    quadNorm: QuadNorm,
    rotationDeg: number,
  ): Promise<CaptureResult> {
    return requestJson<CaptureResult>(`/api/scanner/captures/${captureId}/recrop`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        quad_norm: quadNorm,
        rotation_deg: rotationDeg,
      }),
    });
  },

  rotateCapture(
    captureId: string,
    clockwise: boolean,
  ): Promise<{ capture_id: string; width: number; height: number; cropped_url: string }> {
    return requestJson<{ capture_id: string; width: number; height: number; cropped_url: string }>(
      `/api/scanner/captures/${encodeURIComponent(captureId)}/rotate`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ clockwise }),
      },
    );
  },

  compareCaptureWithNapkin(
    captureId: string,
    napkinId: number,
  ): Promise<SiftComparisonResult> {
    return requestJson<SiftComparisonResult>(
      `/api/scanner/captures/${encodeURIComponent(captureId)}/compare/${napkinId}`,
    );
  },

  commitScan(payload: {
    capture_id: string;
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
    quantity?: number;
    box_code: string | null;
    tags: string[];
    auto_tags?: string[];
    quad_norm: QuadNorm;
    save_raw: boolean;
  }): Promise<NapkinItem> {
    return requestJson<NapkinItem>("/api/scanner/commit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  listTags(q = ""): Promise<TagListResponse> {
    const params = new URLSearchParams();
    if (q.trim()) params.set("q", q.trim());
    params.set("quick_limit", "6");
    return requestJson<TagListResponse>(`/api/tags?${params.toString()}`);
  },

  createTag(displayName: string): Promise<TagItem> {
    return requestJson<TagItem>("/api/tags", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ display_name: displayName }),
    });
  },

  suggestBoxes(params: {
    size_category: string;
    material: string;
    symmetry: string;
    border_code: string;
    tags: string[];
  }): Promise<{ items: BoxItem[] }> {
    const sp = new URLSearchParams();
    if (params.size_category) sp.set("size_category", params.size_category);
    if (params.material) sp.set("material", params.material);
    if (params.symmetry) sp.set("symmetry", params.symmetry);
    if (params.border_code) sp.set("border_code", params.border_code);
    for (const tag of params.tags) sp.append("tags", tag);
    sp.set("limit", "5");
    return requestJson<{ items: BoxItem[] }>(`/api/boxes/suggest?${sp.toString()}`);
  },

  listBoxes(filters?: {
    q?: string;
    shelf_side?: string;
    size_category?: string;
    material?: string;
    symmetry?: string;
    border_code?: string;
    themes?: string;
  }): Promise<{ items: BoxItem[]; last_used_box_code?: string | null }> {
    const sp = new URLSearchParams();
    if (filters?.q?.trim()) sp.set("q", filters.q.trim());
    if (filters?.shelf_side) sp.set("shelf_side", filters.shelf_side);
    if (filters?.size_category) sp.set("size_category", filters.size_category);
    if (filters?.material) sp.set("material", filters.material);
    if (filters?.symmetry) sp.set("symmetry", filters.symmetry);
    if (filters?.border_code) sp.set("border_code", filters.border_code);
    if (filters?.themes?.trim()) sp.set("themes", filters.themes.trim());
    return requestJson<{ items: BoxItem[]; last_used_box_code?: string | null }>(
      `/api/boxes?${sp.toString()}`,
    );
  },

  getBoxSummary(code: string): Promise<BoxSummary> {
    return requestJson<BoxSummary>(`/api/boxes/${encodeURIComponent(code)}/summary`);
  },

  createBox(box: Partial<BoxItem> & { code: string }): Promise<BoxItem> {
    return requestJson<BoxItem>("/api/boxes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(box),
    });
  },

  updateBox(code: string, box: Partial<BoxItem> & { code: string }): Promise<BoxItem> {
    return requestJson<BoxItem>(`/api/boxes/${encodeURIComponent(code)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(box),
    });
  },

  upsertBox(box: Partial<BoxItem> & { code: string }): Promise<BoxItem> {
    return requestJson<BoxItem>("/api/boxes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(box),
    });
  },

  importBoxesExcel(file: File): Promise<{ boxes_imported: number; tags_imported: number }> {
    const fd = new FormData();
    fd.append("file", file);
    return requestJson<{ boxes_imported: number; tags_imported: number }>(
      "/api/boxes/import-excel",
      {
        method: "POST",
        body: fd,
      },
    );
  },

  listNapkins(filters: {
    q?: string;
    tags?: string[];
    tag_mode?: "and" | "or";
    size_category?: string;
    material?: string;
    symmetry?: string;
    border_code?: string;
    box_code?: string;
    status?: string;
    min_size_cm?: string;
    max_size_cm?: string;
    min_quantity?: string;
    max_quantity?: string;
    sort?: string;
    limit?: number;
    offset?: number;
  }): Promise<{ items: NapkinItem[]; total: number }> {
    const sp = new URLSearchParams();
    if (filters.q?.trim()) sp.set("q", filters.q.trim());
    for (const t of filters.tags ?? []) sp.append("tags", t);
    if (filters.tag_mode) sp.set("tag_mode", filters.tag_mode);
    if (filters.size_category) sp.set("size_category", filters.size_category);
    if (filters.material) sp.set("material", filters.material);
    if (filters.symmetry) sp.set("symmetry", filters.symmetry);
    if (filters.border_code) sp.set("border_code", filters.border_code);
    if (filters.box_code?.trim()) sp.set("box_code", filters.box_code.trim());
    if (filters.status && filters.status !== "all") sp.set("status", filters.status);
    if (filters.min_size_cm?.trim()) sp.set("min_size_cm", filters.min_size_cm.trim());
    if (filters.max_size_cm?.trim()) sp.set("max_size_cm", filters.max_size_cm.trim());
    if (filters.min_quantity?.trim()) sp.set("min_quantity", filters.min_quantity.trim());
    if (filters.max_quantity?.trim()) sp.set("max_quantity", filters.max_quantity.trim());
    if (filters.sort) sp.set("sort", filters.sort);
    sp.set("limit", String(filters.limit ?? 24));
    sp.set("offset", String(filters.offset ?? 0));
    return requestJson<{ items: NapkinItem[]; total: number }>(
      `/api/napkins?${sp.toString()}`,
    );
  },

  getNapkin(id: number): Promise<NapkinItem> {
    return requestJson<NapkinItem>(`/api/napkins/${id}`);
  },

  updateNapkin(
    id: number,
    payload: {
      name?: string;
      notes?: string;
      width_mm?: number;
      height_mm?: number;
      size_category?: string;
      material?: string;
      symmetry?: string;
      border_code?: string;
      rotation_deg?: number;
      quantity?: number;
      box_code?: string | null;
      box_event_note?: string;
      tags?: string[];
      auto_tags?: string[];
    },
  ): Promise<NapkinItem> {
    return requestJson<NapkinItem>(`/api/napkins/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  deleteNapkin(id: number): Promise<{ deleted: boolean; id: number }> {
    return requestJson<{ deleted: boolean; id: number }>(`/api/napkins/${id}`, {
      method: "DELETE",
    });
  },

  classifyNapkin(
    id: number,
    apply = false,
  ): Promise<{ classification: ClassificationResult; napkin: NapkinItem }> {
    return requestJson<{ classification: ClassificationResult; napkin: NapkinItem }>(
      `/api/napkins/${id}/classify?apply=${apply ? "true" : "false"}`,
      { method: "POST" },
    );
  },

  classifyBulk(payload: {
    ids?: number[];
    only_untagged?: boolean;
    apply_matrix?: boolean;
    apply_material?: boolean;
    min_confidence?: number;
  }): Promise<BulkClassifyResult> {
    return requestJson<BulkClassifyResult>("/api/napkins/classify-bulk", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },
};
