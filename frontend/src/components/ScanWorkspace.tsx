import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import {
  borderCodeFromFlags,
  MATERIALS,
  SIZE_CATEGORIES,
  SYMMETRY_PATTERNS,
} from "../types";
import type {
  CalibrationResult,
  CaptureResult,
  QuadNorm,
  ReadyStreamMode,
  ScannerStatus,
  TagSuggestion,
} from "../types";
import BoxSelector from "./BoxSelector";
import DuplicateCompareModal from "./DuplicateCompareModal";
import Icon from "./Icon";
import MatCropCanvas from "./MatCropCanvas";
import MjpegStream, { STREAM_CLIENT_ID } from "./MjpegStream";
import TagSelector from "./TagSelector";

const LAST_BOX_KEY = "szalvetatar_last_box";
const READY_STREAM_MODE_KEY = "szalvetatar_ready_stream_mode";
const REVIEW_PREVIEW_MODE_KEY = "szalvetatar_review_preview_mode";
const RECAL_AGE_SECONDS = 3600;
const RECAL_SCAN_THRESHOLD = 50;

function readReadyStreamMode(): ReadyStreamMode {
  try {
    const val = window.localStorage.getItem(READY_STREAM_MODE_KEY);
    if (val === "overlay" || val === "crop" || val === "mat") return val;
  } catch {
    // ignore storage errors
  }
  return "overlay";
}

function readReviewPreviewMode(): "mat" | "cropped" {
  try {
    const val = window.localStorage.getItem(REVIEW_PREVIEW_MODE_KEY);
    if (val === "mat" || val === "cropped") return val;
  } catch {
    // ignore storage errors
  }
  return "cropped";
}

function foldHu(value: string): string {
  return value
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .trim();
}

function readStoredLastBox(): string | null {
  try {
    const val = window.localStorage.getItem(LAST_BOX_KEY);
    return val && val.trim() ? val.trim() : null;
  } catch {
    return null;
  }
}

function saveStoredLastBox(code: string | null): void {
  try {
    if (code && code.trim()) {
      window.localStorage.setItem(LAST_BOX_KEY, code.trim());
    }
  } catch {
    // ignore storage errors
  }
}

type ScanStep = "calibrate" | "reference" | "ready" | "review";

interface ScanWorkspaceProps {
  isActive: boolean;
  status: ScannerStatus;
  onRefreshStatus: () => Promise<void>;
}

export default function ScanWorkspace({
  isActive,
  status,
  onRefreshStatus,
}: ScanWorkspaceProps) {
  const [step, setStep] = useState<ScanStep>("calibrate");
  const [busy, setBusy] = useState(false);
  const [capturingCamera, setCapturingCamera] = useState(false);
  const [captureLabel, setCaptureLabel] = useState("Fénykép feldolgozása...");
  const [error, setError] = useState<string>("");
  const [notice, setNotice] = useState<string>("");
  const [streamKey, setStreamKey] = useState(0);
  const [initializedStep, setInitializedStep] = useState(false);
  const [readyStreamMode, setReadyStreamMode] = useState<ReadyStreamMode>(() =>
    readReadyStreamMode(),
  );

  const [calibration, setCalibration] = useState<CalibrationResult | null>(
    null,
  );
  const [capture, setCapture] = useState<CaptureResult | null>(null);
  const [initialQuad, setInitialQuad] = useState<QuadNorm | null>(null);
  const [quad, setQuad] = useState<QuadNorm | null>(null);
  const [rotationDeg, setRotationDeg] = useState(0);
  const [previewMode, setPreviewMode] = useState<"mat" | "cropped">(() =>
    readReviewPreviewMode(),
  );
  const [imgCacheBust, setImgCacheBust] = useState(0);
  const [dismissedDupAlert, setDismissedDupAlert] = useState(false);
  const [compareModalOpen, setCompareModalOpen] = useState(false);

  // Recalibration gentle prompt snooze baseline (60 min / 50 scans)
  const [snoozedAtAge, setSnoozedAtAge] = useState(0);
  const [snoozedAtScans, setSnoozedAtScans] = useState(0);
  const [snoozedCalAt, setSnoozedCalAt] = useState<number | null>(null);

  // Form state for review step
  const [name, setName] = useState("");
  const [notes, setNotes] = useState("");
  const [sizeCategory, setSizeCategory] = useState("18");
  const [foldedW, setFoldedW] = useState("");
  const [foldedH, setFoldedH] = useState("");
  const [material, setMaterial] = useState("T");
  const [symmetry, setSymmetry] = useState("4E");
  const [hasEdge, setHasEdge] = useState(false);
  const [hasCorner, setHasCorner] = useState(false);
  const [hasCenter, setHasCenter] = useState(true);
  const [tags, setTags] = useState<string[]>([]);
  const [suggestedTags, setSuggestedTags] = useState<TagSuggestion[]>([]);
  const [autoSelectedTagKeys, setAutoSelectedTagKeys] = useState<Set<string>>(
    new Set(),
  );
  const [boxCode, setBoxCode] = useState<string | null>(null);
  const [boxAutoPrefilled, setBoxAutoPrefilled] = useState(false);
  const [lastUsedBoxCode, setLastUsedBoxCode] = useState<string | null>(() =>
    readStoredLastBox(),
  );
  const [quantity, setQuantity] = useState(1);

  const isShaped = sizeCategory === "figurás";
  const borderCode = isShaped
    ? ""
    : borderCodeFromFlags(hasEdge, hasCorner, hasCenter);

  // Initialize lastUsedBoxCode from backend if localStorage is empty
  useEffect(() => {
    if (lastUsedBoxCode) return;
    let active = true;
    api
      .listBoxes()
      .then((res) => {
        if (!active || !res.last_used_box_code) return;
        setLastUsedBoxCode(res.last_used_box_code);
        saveStoredLastBox(res.last_used_box_code);
      })
      .catch(() => {
        // ignore transient errors
      });
    return () => {
      active = false;
    };
  }, [lastUsedBoxCode]);

  // Sync initial pipeline step once we receive backend state
  useEffect(() => {
    if (initializedStep || !status.online) return;
    if (status.calibrated && status.has_empty_mat_reference) {
      setStep("ready");
    } else if (status.calibrated) {
      setStep("reference");
    } else {
      setStep("calibrate");
    }
    setInitializedStep(true);
  }, [initializedStep, status]);

  // Reset snooze baseline whenever a fresh calibration timestamp arrives
  useEffect(() => {
    const calAt = status.calibrated_at ?? null;
    if (calAt !== null && calAt !== snoozedCalAt) {
      setSnoozedCalAt(calAt);
      setSnoozedAtAge(0);
      setSnoozedAtScans(0);
    }
  }, [status.calibrated_at, snoozedCalAt]);

  const ageSinceSnooze = Math.max(
    0,
    (status.calibration_age_seconds ?? 0) - snoozedAtAge,
  );
  const scansSinceSnooze = Math.max(
    0,
    (status.scans_since_calibration ?? 0) - snoozedAtScans,
  );
  const shouldPromptRecalibrate =
    step === "ready" &&
    status.calibrated &&
    (ageSinceSnooze >= RECAL_AGE_SECONDS ||
      scansSinceSnooze >= RECAL_SCAN_THRESHOLD);

  const handleSnoozeRecal = () => {
    setSnoozedAtAge(status.calibration_age_seconds ?? 0);
    setSnoozedAtScans(status.scans_since_calibration ?? 0);
  };

  const updateReadyStreamMode = (mode: ReadyStreamMode) => {
    setReadyStreamMode(mode);
    try {
      window.localStorage.setItem(READY_STREAM_MODE_KEY, mode);
    } catch {
      // ignore storage errors
    }
  };

  const updatePreviewMode = (mode: "mat" | "cropped") => {
    setPreviewMode(mode);
    try {
      window.localStorage.setItem(REVIEW_PREVIEW_MODE_KEY, mode);
    } catch {
      // ignore storage errors
    }
  };

  const applyCapture = useCallback(
    (res: CaptureResult) => {
      setCapture(res);
      setInitialQuad(res.quad_norm);
      setQuad(res.quad_norm);
      setRotationDeg(res.rotation_deg);
      setSizeCategory(res.suggested_size_category);
      setFoldedW(res.folded_width_cm.toFixed(1));
      setFoldedH(res.folded_height_cm.toFixed(1));
      setName("");
      setNotes("");
      setQuantity(1);
      const cls = res.classification;
      const isFiguras =
        res.suggested_size_category === "figurás" || res.shape === "figurás";
      setMaterial(cls?.material || "T");
      if (!isFiguras && cls?.symmetry) {
        setSymmetry(cls.symmetry);
        setHasEdge(cls.has_edge);
        setHasCorner(cls.has_corner);
        setHasCenter(cls.has_center);
      } else {
        setSymmetry("4E");
        setHasEdge(false);
        setHasCorner(false);
        setHasCenter(true);
      }
      const suggestions = cls?.suggested_tags ?? [];
      setSuggestedTags(suggestions);
      const prefill = suggestions
        .filter((s) => s.confidence >= 0.72)
        .slice(0, 4)
        .map((s) => s.name);
      setTags(prefill);
      setAutoSelectedTagKeys(new Set(prefill.map(foldHu)));
      // Default to last used box (auto-cleared if incompatible with this napkin)
      const prefillBox = lastUsedBoxCode ?? readStoredLastBox();
      setBoxCode(prefillBox);
      setBoxAutoPrefilled(Boolean(prefillBox));
      setDismissedDupAlert(false);
      setCompareModalOpen((res.duplicates?.length ?? 0) > 0);
      // Preserve the user's preferred post-capture view across scans
      setImgCacheBust(Date.now());
      setStep("review");
    },
    [lastUsedBoxCode],
  );

  const handleOpenCamera = async () => {
    setBusy(true);
    setError("");
    try {
      await api.openCamera(1);
      await onRefreshStatus();
      setStreamKey((k) => k + 1);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Nem sikerült megnyitni a kamerát.",
      );
    } finally {
      setBusy(false);
    }
  };

  const handleCalibrate = async () => {
    setBusy(true);
    setCapturingCamera(true);
    setCaptureLabel("Kalibráció folyamatban...");
    setError("");
    setNotice("");
    try {
      const res = await api.calibrate();
      setCalibration(res);
      await onRefreshStatus();
      setSnoozedAtAge(0);
      setSnoozedAtScans(0);
      setStep("reference");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Sikertelen kalibráció.");
    } finally {
      setCapturingCamera(false);
      setStreamKey((k) => k + 1);
      setBusy(false);
    }
  };

  const handleReference = async () => {
    setBusy(true);
    setCapturingCamera(true);
    setCaptureLabel("Referenciakép rögzítése...");
    setError("");
    setNotice("");
    try {
      await api.captureReference();
      await onRefreshStatus();
      setStep("ready");
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Nem sikerült rögzíteni a referenciaképet.",
      );
    } finally {
      setCapturingCamera(false);
      setStreamKey((k) => k + 1);
      setBusy(false);
    }
  };

  const handleCapture = async () => {
    setBusy(true);
    setCapturingCamera(true);
    setCaptureLabel("Fénykép feldolgozása...");
    setError("");
    setNotice("");
    let succeeded = false;
    try {
      const res = await api.capture();
      succeeded = true;
      await onRefreshStatus();
      applyCapture(res);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Nem sikerült elkészíteni a képet.",
      );
    } finally {
      setCapturingCamera(false);
      if (!succeeded) {
        setStreamKey((k) => k + 1);
      }
      setBusy(false);
    }
  };

  const applyRecrop = useCallback(
    async (nextQuad: QuadNorm, nextRot: number) => {
      if (!capture) return;
      setBusy(true);
      setError("");
      try {
        const res = await api.recropCapture(
          capture.capture_id,
          nextQuad,
          nextRot,
        );
        setCapture(res);
        setQuad(res.quad_norm);
        setRotationDeg(res.rotation_deg);
        setFoldedW(res.folded_width_cm.toFixed(1));
        setFoldedH(res.folded_height_cm.toFixed(1));
        setSizeCategory(res.suggested_size_category);
        if (res.classification?.suggested_tags) {
          setSuggestedTags(res.classification.suggested_tags);
        }
        setImgCacheBust(Date.now());
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Nem sikerült újravágni a képet.",
        );
      } finally {
        setBusy(false);
      }
    },
    [capture],
  );

  const handleRotate = async (deltaDeg: number) => {
    if (!capture) return;
    setBusy(true);
    setError("");
    try {
      await api.rotateCapture(capture.capture_id, deltaDeg > 0);
      const nextRot = (((rotationDeg + deltaDeg) % 360) + 360) % 360;
      setRotationDeg(nextRot);
      setFoldedW(foldedH);
      setFoldedH(foldedW);
      setImgCacheBust(Date.now());
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Nem sikerült elforgatni a képet.",
      );
    } finally {
      setBusy(false);
    }
  };

  const handleSymmetrySelect = (pattern: string) => {
    setSymmetry(pattern);
    if (pattern === "egyszínű") {
      setHasEdge(false);
      setHasCorner(false);
      setHasCenter(false);
    }
  };

  const handleBorderToggle = (
    which: "edge" | "corner" | "center",
    value: boolean,
  ) => {
    const nextEdge = which === "edge" ? value : hasEdge;
    const nextCorner = which === "corner" ? value : hasCorner;
    const nextCenter = which === "center" ? value : hasCenter;
    setHasEdge(nextEdge);
    setHasCorner(nextCorner);
    setHasCenter(nextCenter);
    if (!nextEdge && !nextCorner && !nextCenter) {
      setSymmetry("egyszínű");
    } else if (symmetry === "egyszínű") {
      setSymmetry("4E");
    }
  };

  const handleDiscardCapture = () => {
    setCompareModalOpen(false);
    setCapture(null);
    setError("");
    setStreamKey((k) => k + 1);
    setStep("ready");
  };

  const handleCommit = async () => {
    if (!capture || !quad) return;
    setBusy(true);
    setError("");
    try {
      const wMm = Math.max(
        1,
        parseFloat(foldedW.replace(",", ".")) * 10 ||
          capture.folded_width_cm * 10,
      );
      const hMm = Math.max(
        1,
        parseFloat(foldedH.replace(",", ".")) * 10 ||
          capture.folded_height_cm * 10,
      );
      const saved = await api.commitScan({
        capture_id: capture.capture_id,
        name: name.trim(),
        notes: notes.trim(),
        width_mm: wMm,
        height_mm: hMm,
        size_category: sizeCategory,
        shape: isShaped
          ? "figurás"
          : sizeCategory === "kerek"
            ? "kerek"
            : capture.shape,
        material,
        symmetry: isShaped ? "" : symmetry,
        border_code: borderCode,
        rotation_deg: rotationDeg,
        quantity: Math.max(1, Math.floor(quantity) || 1),
        box_code: boxCode || null,
        tags,
        auto_tags: tags.filter((t) => autoSelectedTagKeys.has(foldHu(t))),
        quad_norm: quad,
        save_raw: false,
      });
      if (saved.box_code) {
        setLastUsedBoxCode(saved.box_code);
        saveStoredLastBox(saved.box_code);
      }
      setNotice(
        saved.box_code
          ? `Elmentve (#${saved.id}, doboz: #${saved.box_code}).`
          : `Elmentve (#${saved.id}, nincs dobozban).`,
      );
      setCapture(null);
      setStreamKey((k) => k + 1);
      setStep("ready");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Sikertelen mentés.");
    } finally {
      setBusy(false);
    }
  };

  const handleStepperClick = (target: "calibrate" | "reference" | "ready") => {
    if (busy) return;
    if (target === "calibrate") {
      setCapture(null);
      setError("");
      setNotice("");
      setStep("calibrate");
      setStreamKey((k) => k + 1);
      return;
    }
    if (target === "reference" && status.calibrated) {
      setCapture(null);
      setError("");
      setNotice("");
      setStep("reference");
      setStreamKey((k) => k + 1);
      return;
    }
    if (
      target === "ready" &&
      status.calibrated &&
      status.has_empty_mat_reference
    ) {
      setCapture(null);
      setError("");
      setStep("ready");
      setStreamKey((k) => k + 1);
    }
  };

  const streamView = step === "ready" ? readyStreamMode : "full";
  // Pause MJPEG stream politely when tab is hidden so sockets stay completely free
  const showLiveStream =
    isActive &&
    step !== "review" &&
    !capturingCamera &&
    status.online &&
    status.camera_open;

  const calDone = status.calibrated;
  const refDone = status.calibrated && status.has_empty_mat_reference;
  const scanActive = step === "ready" || step === "review";
  const duplicates = capture?.duplicates ?? [];

  return (
    <main className={`scan-workspace${isActive ? "" : " tab-pane-hidden"}`}>
      {/* Left side: live camera feed OR interactive crop canvas */}
      <section className="stage-pane">
        <div className="stage-canvas-wrap">
          {step !== "review" &&
            status.online &&
            status.camera_open &&
            !capturingCamera && (
              <button
                type="button"
                className="stage-float-btn"
                title="Élőkép frissítése"
                aria-label="Élőkép frissítése"
                disabled={busy}
                onClick={() => setStreamKey((k) => k + 1)}
              >
                <Icon name="refresh" size={20} />
              </button>
            )}

          {step === "review" && capture && quad ? (
            previewMode === "mat" ? (
              <MatCropCanvas
                matUrl={`/api/scanner${capture.mat_url}?t=${imgCacheBust}`}
                quad={quad}
                rotationDeg={rotationDeg}
                disabled={busy}
                onChange={setQuad}
                onCommit={(nextQuad) => void applyRecrop(nextQuad, rotationDeg)}
              />
            ) : (
              <img
                className="stage-media"
                src={`/api/scanner${capture.cropped_url}?t=${imgCacheBust}`}
                alt="Kivágott szalvéta"
              />
            )
          ) : capturingCamera ? (
            <div className="stage-empty">
              <div className="capture-loader">
                <div className="shutter-pulse">
                  <Icon name="photo_camera" size={30} />
                </div>
                <span className="stage-empty-title">{captureLabel}</span>
                <div
                  className="m3-progress-track"
                  role="progressbar"
                  aria-label={captureLabel}
                >
                  <div className="m3-progress-bar" />
                </div>
              </div>
            </div>
          ) : showLiveStream ? (
            <MjpegStream
              className="stage-media"
              src={`/api/scanner/stream?view=${streamView}&cid=${STREAM_CLIENT_ID}&k=${streamKey}`}
              alt="Kamera élőkép"
            />
          ) : (
            <div className="stage-empty">
              <div className="stage-empty-icon">
                <Icon name="videocam_off" size={28} />
              </div>
              <span className="stage-empty-title">Kamera nem elérhető.</span>
              {status.online && !status.camera_open && (
                <button
                  type="button"
                  className="btn-dark"
                  disabled={busy}
                  onClick={() => void handleOpenCamera()}
                >
                  <Icon name="videocam" size={16} />
                  Kamera megnyitása
                </button>
              )}
            </div>
          )}
        </div>

        <div className="stage-bar">
          {step === "review" && capture ? (
            <>
              <div className="stage-bar-group">
                <button
                  type="button"
                  className="btn-dark btn-dark-icon"
                  title="Forgatás balra 90°"
                  aria-label="Forgatás balra 90°"
                  disabled={busy}
                  onClick={() => void handleRotate(-90)}
                >
                  <Icon name="rotate_left" size={18} />
                </button>
                <button
                  type="button"
                  className="btn-dark btn-dark-icon"
                  title="Forgatás jobbra 90°"
                  aria-label="Forgatás jobbra 90°"
                  disabled={busy}
                  onClick={() => void handleRotate(90)}
                >
                  <Icon name="rotate_right" size={18} />
                </button>
                <button
                  type="button"
                  className="btn-dark btn-dark-icon"
                  title="Vágás visszaállítása"
                  aria-label="Vágás visszaállítása"
                  disabled={busy || !initialQuad}
                  onClick={() => {
                    if (initialQuad) void applyRecrop(initialQuad, 0);
                  }}
                >
                  <Icon name="restart_alt" size={18} />
                </button>
              </div>
              <div className="stage-bar-group">
                <button
                  type="button"
                  className={`btn-dark${previewMode === "cropped" ? " active" : ""}`}
                  title="Kivágott szalvéta nézet"
                  onClick={() => updatePreviewMode("cropped")}
                >
                  <Icon name="image" size={16} />
                  Kivágva
                </button>
                <button
                  type="button"
                  className={`btn-dark${previewMode === "mat" ? " active" : ""}`}
                  title="Sarokpontok szerkesztése a filcen"
                  onClick={() => updatePreviewMode("mat")}
                >
                  <Icon name="tune" size={16} />
                  Körvonal
                </button>
              </div>
            </>
          ) : (
            <>
              <div
                className="stage-bar-group"
                style={{ color: "#9aa0a6", fontSize: 12 }}
              >
                {step === "ready" ? "Élő nézet" : "Teljes kép"}
              </div>
              <div className="stage-bar-group">
                {step === "ready" && status.online && status.camera_open && (
                  <>
                    <button
                      type="button"
                      className={`btn-dark btn-dark-icon${readyStreamMode === "overlay" ? " active" : ""}`}
                      title="Élő keret"
                      aria-label="Élő keret"
                      disabled={busy}
                      onClick={() => updateReadyStreamMode("overlay")}
                    >
                      <Icon name="crop_free" size={18} />
                    </button>
                    <button
                      type="button"
                      className={`btn-dark btn-dark-icon${readyStreamMode === "crop" ? " active" : ""}`}
                      title="Élő vágás"
                      aria-label="Élő vágás"
                      disabled={busy}
                      onClick={() => updateReadyStreamMode("crop")}
                    >
                      <Icon name="crop" size={18} />
                    </button>
                    <button
                      type="button"
                      className={`btn-dark btn-dark-icon${readyStreamMode === "mat" ? " active" : ""}`}
                      title="Nyers filc"
                      aria-label="Nyers filc"
                      disabled={busy}
                      onClick={() => updateReadyStreamMode("mat")}
                    >
                      <Icon name="grid_off" size={18} />
                    </button>
                  </>
                )}
              </div>
            </>
          )}
        </div>
      </section>

      {/* Right side: Design B Material Connected Stepper + step instructions or review form */}
      <aside className="side-pane">
        <nav className="stepper-b" aria-label="Szkennelési fázisok">
          <button
            type="button"
            className={`stepper-b-step${step === "calibrate" ? " active" : calDone ? " done" : ""}`}
            onClick={() => handleStepperClick("calibrate")}
          >
            <span className="stepper-b-dot">
              {calDone && step !== "calibrate" ? (
                <Icon name="check" size={16} />
              ) : (
                "1"
              )}
            </span>
            <span className="stepper-b-label">Kalibráció</span>
          </button>

          <span
            className={`stepper-b-line${calDone ? " done" : ""}`}
            aria-hidden="true"
          />

          <button
            type="button"
            className={`stepper-b-step${step === "reference" ? " active" : refDone ? " done" : ""}`}
            disabled={!calDone}
            onClick={() => handleStepperClick("reference")}
          >
            <span className="stepper-b-dot">
              {refDone && step !== "reference" ? (
                <Icon name="check" size={16} />
              ) : (
                "2"
              )}
            </span>
            <span className="stepper-b-label">Referencia</span>
          </button>

          <span
            className={`stepper-b-line${refDone ? " done" : ""}`}
            aria-hidden="true"
          />

          <button
            type="button"
            className={`stepper-b-step${scanActive ? " active" : ""}`}
            disabled={!refDone}
            onClick={() => handleStepperClick("ready")}
          >
            <span className="stepper-b-dot">3</span>
            <span className="stepper-b-label">Szkennelés</span>
          </button>
        </nav>

        <div className="side-scroll">
          {error && <div className="error-line">{error}</div>}
          {notice && !error && (
            <div className="notice-banner">
              <Icon name="check" size={16} />
              <span>{notice}</span>
            </div>
          )}

          {step === "calibrate" && (
            <div className="step-card">
              <p className="step-instruction">
                Helyezd a kalibrációs lapot a fekete filcre.
              </p>
              <button
                type="button"
                className="btn btn-primary btn-lg"
                disabled={busy || !status.camera_open}
                onClick={() => void handleCalibrate()}
              >
                <Icon name="straighten" size={18} />
                {busy ? "Kalibrálás..." : "Kalibrálás"}
              </button>
            </div>
          )}

          {step === "reference" && (
            <div className="step-card">
              {calibration && (
                <div className="step-meta tabular">
                  <span>Markerek: {calibration.detected_markers}</span>
                  <span>Sarkok: {calibration.detected_corners}</span>
                  <span>
                    Hiba: {calibration.reprojection_error_mm.toFixed(2)} mm
                  </span>
                </div>
              )}
              <p className="step-instruction">
                Vedd le a kalibrációs lapot, és hagyd teljesen üresen a filcet.
              </p>
              <button
                type="button"
                className="btn btn-primary btn-lg"
                disabled={busy || !status.camera_open}
                onClick={() => void handleReference()}
              >
                <Icon name="layers" size={18} />
                {busy ? "Rögzítés..." : "Referenciakép készítése"}
              </button>
            </div>
          )}

          {step === "ready" && (
            <div className="step-card">
              {shouldPromptRecalibrate && (
                <div className="recal-banner" role="alert">
                  <div className="recal-banner-head">
                    <Icon
                      name="schedule"
                      size={18}
                      style={{ color: "var(--warn)", marginTop: 1 }}
                    />
                    <span>
                      {ageSinceSnooze >= RECAL_AGE_SECONDS
                        ? `Több mint ${Math.floor(ageSinceSnooze / 60)} perce volt az utolsó kalibráció.`
                        : `Már ${scansSinceSnooze} szalvéta készült az utolsó kalibráció óta.`}{" "}
                      Szeretnéd újrakalibrálni a kamerát?
                    </span>
                  </div>
                  <div className="recal-banner-actions">
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={handleSnoozeRecal}
                    >
                      Nem, folytatás
                    </button>
                    <button
                      type="button"
                      className="btn btn-sm btn-primary"
                      onClick={() => handleStepperClick("calibrate")}
                    >
                      Újrakalibrálás
                    </button>
                  </div>
                </div>
              )}

              <p className="step-instruction">
                Helyezd a szétterített szalvétát a fekete filcre, majd készíts
                fényképet.
              </p>
              <button
                type="button"
                className="btn btn-primary btn-lg"
                disabled={busy || !status.camera_open}
                onClick={() => void handleCapture()}
              >
                <Icon name="photo_camera" size={19} />
                {busy ? "Feldolgozás..." : "Fénykép készítése"}
              </button>
            </div>
          )}

          {step === "review" && capture && (
            <>
              {duplicates.length > 0 && !dismissedDupAlert && (
                <div className="dup-alert-card" role="alert">
                  <div className="dup-alert-head">
                    <Icon name="warning" size={18} />
                    <span>Hasonló szalvéta már szerepel a katalógusban</span>
                  </div>
                  <div className="dup-list">
                    {duplicates.slice(0, 3).map((d) => (
                      <div key={d.napkin_id} className="dup-item">
                        <img
                          className="dup-thumb"
                          src={`/api/media/${d.thumbnail_path}`}
                          alt={`#${d.napkin_id}`}
                        />
                        <div className="dup-meta">
                          <a
                            className="meta-link-light dup-title"
                            href={`/?tab=catalog&napkin=${d.napkin_id}`}
                            target="_blank"
                            rel="noopener noreferrer"
                          >
                            <span>{d.name || `Szalvéta #${d.napkin_id}`}</span>
                            <Icon name="open_in_new" size={13} />
                          </a>
                          <span
                            className="muted tabular"
                            style={{ display: "flex", flexWrap: "wrap", gap: 6, alignItems: "center", marginTop: 2 }}
                          >
                            <span>#{d.napkin_id}</span>
                            {d.width_mm && d.height_mm ? (
                              <span>
                                · {(d.width_mm / 10).toFixed(1)}×{(d.height_mm / 10).toFixed(1)} cm
                              </span>
                            ) : null}
                            {d.box_code ? (
                              <a
                                className="meta-link-light"
                                href={`/?tab=boxes&box=${encodeURIComponent(d.box_code)}`}
                                target="_blank"
                                rel="noopener noreferrer"
                              >
                                #{d.box_code}
                                <Icon name="open_in_new" size={12} />
                              </a>
                            ) : (
                              <span>· Nincs dobozban</span>
                            )}
                            {d.quantity && d.quantity > 1 ? <span>· {d.quantity} db</span> : null}
                          </span>
                        </div>
                        <span className="dup-score tabular">
                          {Math.round(d.similarity * 100)}%
                        </span>
                      </div>
                    ))}
                  </div>
                  <div className="dup-actions">
                    <button
                      type="button"
                      className="btn btn-sm btn-tonal"
                      onClick={() => setCompareModalOpen(true)}
                    >
                      <Icon name="compare" size={15} />
                      Összehasonlítás
                    </button>
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => setDismissedDupAlert(true)}
                    >
                      Mentés mégis
                    </button>
                    <button
                      type="button"
                      className="btn btn-sm btn-danger"
                      onClick={handleDiscardCapture}
                    >
                      Elvetés
                    </button>
                  </div>
                </div>
              )}

              {(capture.confidence === 0 || capture.notes.length > 0) && (
                <div
                  style={{
                    fontSize: 12,
                    color: "var(--warn)",
                    background: "var(--warn-soft)",
                    padding: "8px 10px",
                    borderRadius: "var(--radius-sm)",
                  }}
                >
                  {capture.notes[0]}
                </div>
              )}

              <div className="field">
                <div className="field-row">
                  <span className="field-label">Méret (összehajtva)</span>
                  <span className="muted tabular">{rotationDeg}°</span>
                </div>
                <div className="size-dims-row">
                  <input
                    className="input tabular"
                    value={foldedW}
                    onChange={(e) => setFoldedW(e.target.value)}
                    aria-label="Szélesség cm"
                  />
                  <span className="muted">×</span>
                  <input
                    className="input tabular"
                    value={foldedH}
                    onChange={(e) => setFoldedH(e.target.value)}
                    aria-label="Magasság cm"
                  />
                  <span className="muted">cm</span>
                </div>
                <div className="chip-group">
                  {SIZE_CATEGORIES.map((cat) => (
                    <button
                      key={cat}
                      type="button"
                      className={`chip${sizeCategory === cat ? " active" : ""}`}
                      onClick={() => setSizeCategory(cat)}
                    >
                      {cat}
                    </button>
                  ))}
                </div>
              </div>

              <hr className="divider" />

              <div className="field">
                <span className="field-label">Alapanyag</span>
                <div className="mat-grid">
                  {MATERIALS.map((m) => (
                    <button
                      key={m.code}
                      type="button"
                      className={`mat-btn${material === m.code ? " active" : ""}`}
                      onClick={() => setMaterial(m.code)}
                    >
                      <span>{m.code}</span>
                      <span style={{ opacity: 0.72, fontWeight: 400 }}>
                        {m.label}
                      </span>
                    </button>
                  ))}
                </div>
              </div>

              <hr className="divider" />

              <div className="field">
                <div className="field-row">
                  <span className="field-label">Mátrix</span>
                  {!isShaped && (
                    <span className="code-badge">{borderCode}</span>
                  )}
                </div>
                {isShaped ? (
                  <span className="muted">
                    Figurás szalvétánál nincs mátrix kategorizáció.
                  </span>
                ) : (
                  <>
                    <div className="chip-group">
                      {SYMMETRY_PATTERNS.map((pat) => (
                        <button
                          key={pat}
                          type="button"
                          className={`chip${symmetry === pat ? " active" : ""}`}
                          onClick={() => handleSymmetrySelect(pat)}
                        >
                          {pat}
                        </button>
                      ))}
                    </div>
                    <div className="checkbox-row" style={{ marginTop: 4 }}>
                      <label className="checkbox-label">
                        <input
                          type="checkbox"
                          checked={hasEdge}
                          onChange={(e) =>
                            handleBorderToggle("edge", e.target.checked)
                          }
                        />
                        Van széle
                      </label>
                      <label className="checkbox-label">
                        <input
                          type="checkbox"
                          checked={hasCorner}
                          onChange={(e) =>
                            handleBorderToggle("corner", e.target.checked)
                          }
                        />
                        Van sarka
                      </label>
                      <label className="checkbox-label">
                        <input
                          type="checkbox"
                          checked={hasCenter}
                          onChange={(e) =>
                            handleBorderToggle("center", e.target.checked)
                          }
                        />
                        Teljes
                      </label>
                    </div>
                  </>
                )}
              </div>

              <hr className="divider" />

              <div className="field">
                <div className="field-row">
                  <span className="field-label">Címkék</span>
                  {suggestedTags.length > 0 && (
                    <button
                      type="button"
                      className="btn btn-sm btn-ghost"
                      style={{ height: 24, fontSize: 12, padding: "0 8px" }}
                      onClick={() => {
                        const existingKeys = new Set(tags.map(foldHu));
                        const toAdd = suggestedTags
                          .map((s) => s.name)
                          .filter((n) => !existingKeys.has(foldHu(n)));
                        if (toAdd.length === 0) return;
                        setTags([...tags, ...toAdd]);
                        setAutoSelectedTagKeys((prev) => {
                          const next = new Set(prev);
                          toAdd.forEach((n) => next.add(foldHu(n)));
                          return next;
                        });
                      }}
                    >
                      Mind
                    </button>
                  )}
                </div>
                {suggestedTags.length > 0 && (
                  <div className="chip-group">
                    {suggestedTags.map((s) => {
                      const key = foldHu(s.name);
                      const active = tags.some((t) => foldHu(t) === key);
                      return (
                        <button
                          key={s.name}
                          type="button"
                          className={`chip${active ? " active" : ""}`}
                          title={`${Math.round(s.confidence * 100)}%`}
                          onClick={() => {
                            if (active) {
                              setTags(tags.filter((t) => foldHu(t) !== key));
                            } else {
                              setTags([...tags, s.name]);
                              setAutoSelectedTagKeys((prev) => {
                                const next = new Set(prev);
                                next.add(key);
                                return next;
                              });
                            }
                          }}
                        >
                          {active ? s.name : `+ ${s.name}`}
                        </button>
                      );
                    })}
                  </div>
                )}
                <TagSelector selected={tags} onChange={setTags} />
              </div>

              <hr className="divider" />

              <div className="field">
                <span className="field-label">Doboz</span>
                <BoxSelector
                  value={boxCode}
                  onChange={(next) => {
                    setBoxCode(next);
                    setBoxAutoPrefilled(false);
                  }}
                  lastUsedBoxCode={lastUsedBoxCode}
                  defaultSizeCategory={sizeCategory}
                  defaultMaterial={material}
                  napkinAttrs={{
                    size_category: sizeCategory,
                    material,
                    symmetry: isShaped ? "" : symmetry,
                    border_code: borderCode,
                    tags,
                  }}
                  onIncompatibleAutoClear={
                    boxAutoPrefilled
                      ? () => {
                          setBoxCode(null);
                          setBoxAutoPrefilled(false);
                        }
                      : undefined
                  }
                />
              </div>

              <hr className="divider" />

              <div className="field">
                <div className="field-row">
                  <span className="field-label">Darabszám</span>
                  <div className="qty-stepper">
                    <button
                      type="button"
                      className="qty-stepper-btn"
                      disabled={quantity <= 1}
                      aria-label="Kevesebb"
                      onClick={() => setQuantity((q) => Math.max(1, q - 1))}
                    >
                      <Icon name="remove" size={16} />
                    </button>
                    <input
                      type="number"
                      min={1}
                      className="qty-stepper-input"
                      value={quantity}
                      aria-label="Darabszám"
                      onChange={(e) => {
                        const v = Number.parseInt(e.target.value, 10);
                        if (Number.isFinite(v) && v >= 1) setQuantity(v);
                      }}
                    />
                    <button
                      type="button"
                      className="qty-stepper-btn"
                      aria-label="Több"
                      onClick={() => setQuantity((q) => q + 1)}
                    >
                      <Icon name="add" size={16} />
                    </button>
                  </div>
                </div>
              </div>

              <hr className="divider" />

              <div className="field">
                <span className="field-label">Név / megjegyzés</span>
                <input
                  className="input"
                  placeholder="Név (opcionális)"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                />
                <input
                  className="input"
                  placeholder="Megjegyzés (opcionális)"
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                />
              </div>
            </>
          )}
        </div>

        {step === "review" && capture && (
          <div className="side-footer">
            <button
              type="button"
              className="btn"
              disabled={busy}
              onClick={handleDiscardCapture}
            >
              Új fotó
            </button>
            <button
              type="button"
              className="btn btn-primary"
              style={{ flex: 1 }}
              disabled={busy}
              onClick={() => void handleCommit()}
            >
              <Icon name="check" size={16} />
              {busy ? "Mentés..." : "Mentés"}
            </button>
          </div>
        )}
      </aside>

      {compareModalOpen && capture && duplicates.length > 0 && (
        <DuplicateCompareModal
          capture={capture}
          imgCacheBust={imgCacheBust}
          duplicates={duplicates}
          onKeep={() => setCompareModalOpen(false)}
          onDiscard={handleDiscardCapture}
          onQuantityUpdated={(match, newQty) => {
            setNotice(
              `A(z) #${match.napkin_id} szalvéta darabszáma frissítve: ${newQty} db.`,
            );
            handleDiscardCapture();
          }}
        />
      )}
    </main>
  );
}
