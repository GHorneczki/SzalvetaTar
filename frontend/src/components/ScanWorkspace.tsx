import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import {
  borderCodeFromFlags,
  MATERIALS,
  SIZE_CATEGORIES,
  SYMMETRY_PATTERNS,
} from "../types";
import type {
  BoxItem,
  CalibrationResult,
  CaptureResult,
  LiveDetectionStatus,
  QuadNorm,
  ReadyStreamMode,
  ScannerStatus,
  TagSuggestion,
} from "../types";
import MatCropCanvas from "./MatCropCanvas";
import MjpegStream, { STREAM_CLIENT_ID } from "./MjpegStream";
import TagSelector from "./TagSelector";

function foldHu(value: string): string {
  return value
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .trim();
}

type ScanStep = "calibrate" | "reference" | "ready" | "review";

interface ScanWorkspaceProps {
  status: ScannerStatus;
  onRefreshStatus: () => Promise<void>;
  resetSignal: number;
}

export default function ScanWorkspace({
  status,
  onRefreshStatus,
  resetSignal,
}: ScanWorkspaceProps) {
  const [step, setStep] = useState<ScanStep>("calibrate");
  const [busy, setBusy] = useState(false);
  const [capturingCamera, setCapturingCamera] = useState(false);
  const [error, setError] = useState<string>("");
  const [notice, setNotice] = useState<string>("");
  const [streamKey, setStreamKey] = useState(0);
  const [initializedStep, setInitializedStep] = useState(false);
  const [readyStreamMode, setReadyStreamMode] = useState<ReadyStreamMode>("overlay");
  const [liveStatus, setLiveStatus] = useState<LiveDetectionStatus | null>(null);

  const [calibration, setCalibration] = useState<CalibrationResult | null>(null);
  const [capture, setCapture] = useState<CaptureResult | null>(null);
  const [initialQuad, setInitialQuad] = useState<QuadNorm | null>(null);
  const [quad, setQuad] = useState<QuadNorm | null>(null);
  const [rotationDeg, setRotationDeg] = useState(0);
  const [previewMode, setPreviewMode] = useState<"mat" | "cropped">("mat");
  const [imgCacheBust, setImgCacheBust] = useState(0);

  // Form state for step 7 (review)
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
  const [autoSelectedTagKeys, setAutoSelectedTagKeys] = useState<Set<string>>(new Set());
  const [boxCode, setBoxCode] = useState<string | null>(null);
  const [boxInput, setBoxInput] = useState("");
  const [boxSuggestions, setBoxSuggestions] = useState<BoxItem[]>([]);

  const isShaped = sizeCategory === "figurás";
  const borderCode = isShaped ? "" : borderCodeFromFlags(hasEdge, hasCorner, hasCenter);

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

  // Reset to step 1 when user clicks "Újrakalibrálás" in the top bar
  useEffect(() => {
    if (resetSignal === 0) return;
    setStep("calibrate");
    setCapture(null);
    setError("");
    setNotice("");
    setStreamKey((k) => k + 1);
  }, [resetSignal]);

  // Poll live-crop status sequentially while ready for scanning
  useEffect(() => {
    if (step !== "ready" || capturingCamera || !status.online || !status.camera_open) {
      setLiveStatus(null);
      return;
    }
    let active = true;
    let timerId: number | undefined;
    let controller: AbortController | null = null;

    const poll = async () => {
      if (!active) return;
      controller = new AbortController();
      try {
        const next = await api.getLiveStatus(controller.signal);
        if (active) setLiveStatus(next);
      } catch {
        // Ignore transient poll errors/aborts while switching stream modes
      } finally {
        if (active) {
          timerId = window.setTimeout(() => void poll(), 350);
        }
      }
    };

    void poll();
    return () => {
      active = false;
      if (timerId !== undefined) window.clearTimeout(timerId);
      controller?.abort();
    };
  }, [step, capturingCamera, status.online, status.camera_open]);

  // Fetch live box suggestions whenever classification attributes change during review
  useEffect(() => {
    if (step !== "review") return;
    let active = true;
    const timer = window.setTimeout(() => {
      api
        .suggestBoxes({
          size_category: sizeCategory,
          material,
          symmetry: isShaped ? "" : symmetry,
          border_code: borderCode,
          tags,
        })
        .then((res) => {
          if (!active) return;
          setBoxSuggestions(res.items);
          setBoxCode((prev) => {
            if (prev !== null) return prev;
            return res.items[0]?.code ?? null;
          });
        })
        .catch(() => {
          if (active) setBoxSuggestions([]);
        });
    }, 120);
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [step, sizeCategory, material, symmetry, borderCode, isShaped, tags]);

  const applyCapture = useCallback((res: CaptureResult) => {
    setCapture(res);
    setInitialQuad(res.quad_norm);
    setQuad(res.quad_norm);
    setRotationDeg(res.rotation_deg);
    setSizeCategory(res.suggested_size_category);
    setFoldedW(res.folded_width_cm.toFixed(1));
    setFoldedH(res.folded_height_cm.toFixed(1));
    setName("");
    setNotes("");
    const cls = res.classification;
    const isFiguras = res.suggested_size_category === "figurás" || res.shape === "figurás";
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
    setBoxCode(null);
    setBoxInput("");
    setPreviewMode("mat");
    setImgCacheBust(Date.now());
    setStep("review");
  }, []);

  const handleOpenCamera = async () => {
    setBusy(true);
    setError("");
    try {
      await api.openCamera(1);
      await onRefreshStatus();
      setStreamKey((k) => k + 1);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Nem sikerült megnyitni a kamerát.");
    } finally {
      setBusy(false);
    }
  };

  const handleCalibrate = async (uploadFile?: File) => {
    setBusy(true);
    if (!uploadFile) setCapturingCamera(true);
    setError("");
    setNotice("");
    try {
      const res = uploadFile ? await api.calibrateUpload(uploadFile) : await api.calibrate();
      setCalibration(res);
      await onRefreshStatus();
      setStep("reference");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Sikertelen kalibráció.");
    } finally {
      if (!uploadFile) {
        setCapturingCamera(false);
        setStreamKey((k) => k + 1);
      }
      setBusy(false);
    }
  };

  const handleReference = async (uploadFile?: File) => {
    setBusy(true);
    if (!uploadFile) setCapturingCamera(true);
    setError("");
    setNotice("");
    try {
      if (uploadFile) {
        await api.referenceUpload(uploadFile);
      } else {
        await api.captureReference();
      }
      await onRefreshStatus();
      setStep("ready");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Nem sikerült rögzíteni a referenciaképet.");
    } finally {
      if (!uploadFile) {
        setCapturingCamera(false);
        setStreamKey((k) => k + 1);
      }
      setBusy(false);
    }
  };

  const handleCapture = async (uploadFile?: File) => {
    setBusy(true);
    if (!uploadFile) setCapturingCamera(true);
    setError("");
    setNotice("");
    let succeeded = false;
    try {
      const res = uploadFile ? await api.captureUpload(uploadFile) : await api.capture();
      succeeded = true;
      applyCapture(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Nem sikerült elkészíteni a képet.");
    } finally {
      if (!uploadFile) {
        setCapturingCamera(false);
        if (!succeeded) {
          setStreamKey((k) => k + 1);
        }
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
        const res = await api.recropCapture(capture.capture_id, nextQuad, nextRot);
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
        setError(err instanceof Error ? err.message : "Nem sikerült újravágni a képet.");
      } finally {
        setBusy(false);
      }
    },
    [capture],
  );

  const handleRotate = async (deltaDeg: number) => {
    if (!capture || !quad) return;
    const nextRot = ((rotationDeg + deltaDeg) % 360 + 360) % 360;
    await applyRecrop(quad, nextRot);
  };

  const handleSymmetrySelect = (pattern: string) => {
    setSymmetry(pattern);
    if (pattern === "egyszínű") {
      setHasEdge(false);
      setHasCorner(false);
      setHasCenter(false);
    }
  };

  const handleBorderToggle = (which: "edge" | "corner" | "center", value: boolean) => {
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

  const handleCommit = async () => {
    if (!capture || !quad) return;
    setBusy(true);
    setError("");
    try {
      const wMm = Math.max(1, parseFloat(foldedW.replace(",", ".")) * 10 || capture.folded_width_cm * 10);
      const hMm = Math.max(1, parseFloat(foldedH.replace(",", ".")) * 10 || capture.folded_height_cm * 10);
      const chosenBox = boxInput.trim() || boxCode;
      const saved = await api.commitScan({
        capture_id: capture.capture_id,
        name: name.trim(),
        notes: notes.trim(),
        width_mm: wMm,
        height_mm: hMm,
        size_category: sizeCategory,
        shape: isShaped ? "figurás" : sizeCategory === "kerek" ? "kerek" : capture.shape,
        material,
        symmetry: isShaped ? "" : symmetry,
        border_code: borderCode,
        rotation_deg: rotationDeg,
        box_code: chosenBox || null,
        tags,
        auto_tags: tags.filter((t) => autoSelectedTagKeys.has(foldHu(t))),
        quad_norm: quad,
        save_raw: true,
      });
      setNotice(
        saved.box_code
          ? `Elmentve (#${saved.id}, doboz: ${saved.box_code}).`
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

  const streamView = step === "ready" ? readyStreamMode : "full";
  const showLiveStream = step !== "review" && !capturingCamera && status.online && status.camera_open;

  return (
    <main className="scan-workspace">
      {/* Left side: live camera feed OR interactive mat crop canvas */}
      <section className="stage-pane">
        <div className="stage-canvas-wrap">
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
              <span>Nagyfelbontású felvétel készítése...</span>
            </div>
          ) : showLiveStream ? (
            <MjpegStream
              className="stage-media"
              src={`/api/scanner/stream?view=${streamView}&cid=${STREAM_CLIENT_ID}&k=${streamKey}`}
              alt="Kamera élőkép"
            />
          ) : (
            <div className="stage-empty">
              <span>{status.online ? "A kamera nincs megnyitva." : "A kamera ügynök nem elérhető."}</span>
              {status.online && !status.camera_open && (
                <button type="button" className="btn-dark" disabled={busy} onClick={() => void handleOpenCamera()}>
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
                  className="btn-dark"
                  disabled={busy}
                  onClick={() => void handleRotate(-90)}
                >
                  ↺ 90°
                </button>
                <button
                  type="button"
                  className="btn-dark"
                  disabled={busy}
                  onClick={() => void handleRotate(90)}
                >
                  ↻ 90°
                </button>
                <button
                  type="button"
                  className="btn-dark"
                  disabled={busy || !initialQuad}
                  onClick={() => {
                    if (initialQuad) void applyRecrop(initialQuad, 0);
                  }}
                >
                  Alaphelyzet
                </button>
              </div>
              <div className="stage-bar-group">
                <button
                  type="button"
                  className={`btn-dark${previewMode === "mat" ? " active" : ""}`}
                  onClick={() => setPreviewMode("mat")}
                >
                  Filc + keret
                </button>
                <button
                  type="button"
                  className={`btn-dark${previewMode === "cropped" ? " active" : ""}`}
                  onClick={() => setPreviewMode("cropped")}
                >
                  Kivágva
                </button>
              </div>
            </>
          ) : (
            <>
              <div className="stage-bar-group muted" style={{ color: "#a1a1aa", fontSize: 12 }}>
                {step === "ready" ? (
                  liveStatus?.detected ? (
                    <>
                      <span
                        className="status-dot"
                        style={{
                          background: liveStatus.stable ? "#22c55e" : "#f59e0b",
                        }}
                      />
                      <span className="tabular" style={{ color: "#e4e4e7" }}>
                        {liveStatus.folded_width_cm?.toFixed(1)} × {liveStatus.folded_height_cm?.toFixed(1)} cm
                      </span>
                      <span>·</span>
                      <strong style={{ color: "#e4e4e7", fontWeight: 500 }}>
                        {liveStatus.suggested_size_category}
                      </strong>
                      <span>·</span>
                      <span>{liveStatus.stable ? "Stabil" : "Igazítás..."}</span>
                    </>
                  ) : (
                    "Üres filc — helyezd fel a szalvétát"
                  )
                ) : (
                  "Nézet: teljes kép"
                )}
              </div>
              <div className="stage-bar-group">
                {step === "ready" && status.online && status.camera_open && (
                  <>
                    <button
                      type="button"
                      className={`btn-dark${readyStreamMode === "overlay" ? " active" : ""}`}
                      disabled={busy}
                      onClick={() => setReadyStreamMode("overlay")}
                    >
                      Élő keret
                    </button>
                    <button
                      type="button"
                      className={`btn-dark${readyStreamMode === "crop" ? " active" : ""}`}
                      disabled={busy}
                      onClick={() => setReadyStreamMode("crop")}
                    >
                      Élő vágás
                    </button>
                    <button
                      type="button"
                      className={`btn-dark${readyStreamMode === "mat" ? " active" : ""}`}
                      disabled={busy}
                      onClick={() => setReadyStreamMode("mat")}
                    >
                      Nyers filc
                    </button>
                  </>
                )}
                {status.online && status.camera_open && (
                  <button
                    type="button"
                    className="btn-dark"
                    disabled={busy}
                    onClick={() => setStreamKey((k) => k + 1)}
                  >
                    Frissítés
                  </button>
                )}
              </div>
            </>
          )}
        </div>
      </section>

      {/* Right side: guided step instructions OR button/checkbox classification form */}
      <aside className="side-pane">
        <div className="side-scroll">
          {error && <div className="error-line">{error}</div>}
          {notice && !error && (
            <div className="muted" style={{ color: "var(--ok)", fontWeight: 500 }}>
              {notice}
            </div>
          )}

          {step === "calibrate" && (
            <div className="step-card">
              <div className="step-index">1 / 3 · Kalibráció</div>
              <p className="step-instruction">Helyezd a kalibrációs lapot a fekete filcre.</p>
              <button
                type="button"
                className="btn btn-primary btn-lg"
                disabled={busy || !status.camera_open}
                onClick={() => void handleCalibrate()}
              >
                {busy ? "Kalibrálás..." : "Kalibrálás"}
              </button>
              <label className="upload-link">
                Kép feltöltése
                <input
                  type="file"
                  accept="image/*"
                  hidden
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) void handleCalibrate(f);
                    e.target.value = "";
                  }}
                />
              </label>
            </div>
          )}

          {step === "reference" && (
            <div className="step-card">
              <div className="step-index">2 / 3 · Referenciakép</div>
              {calibration && (
                <div className="step-meta tabular">
                  <span>Markerek: {calibration.detected_markers}</span>
                  <span>Sarkok: {calibration.detected_corners}</span>
                  <span>Hiba: {calibration.reprojection_error_mm.toFixed(2)} mm</span>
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
                {busy ? "Rögzítés..." : "Referenciakép készítése"}
              </button>
              <label className="upload-link">
                Üres filc kép feltöltése
                <input
                  type="file"
                  accept="image/*"
                  hidden
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) void handleReference(f);
                    e.target.value = "";
                  }}
                />
              </label>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                style={{ alignSelf: "flex-start" }}
                onClick={() => setStep("calibrate")}
              >
                Vissza a kalibráláshoz
              </button>
            </div>
          )}

          {step === "ready" && (
            <div className="step-card">
              <div className="step-index">3 / 3 · Szkennelés</div>
              <p className="step-instruction">
                Helyezd a szétterített szalvétát a fekete filcre, majd készíts fényképet.
              </p>
              {liveStatus?.detected && (
                <div className="step-meta tabular">
                  <span>
                    Összehajtva: {liveStatus.folded_width_cm?.toFixed(1)} ×{" "}
                    {liveStatus.folded_height_cm?.toFixed(1)} cm
                  </span>
                  <span>Dobozméret: {liveStatus.suggested_size_category}</span>
                  <span style={{ color: liveStatus.stable ? "var(--ok)" : "var(--warn)" }}>
                    {liveStatus.stable ? "Stabil" : "Mozgásban"}
                  </span>
                </div>
              )}
              <button
                type="button"
                className="btn btn-primary btn-lg"
                disabled={busy || !status.camera_open}
                onClick={() => void handleCapture()}
              >
                {busy ? "Feldolgozás..." : "Fénykép készítése"}
              </button>
              <label className="upload-link">
                Szalvéta kép feltöltése
                <input
                  type="file"
                  accept="image/*"
                  hidden
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) void handleCapture(f);
                    e.target.value = "";
                  }}
                />
              </label>
              <div className="divider" />
              <div className="chip-group">
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setStep("reference")}
                >
                  Új referenciakép
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setStep("calibrate")}
                >
                  Újrakalibrálás
                </button>
              </div>
            </div>
          )}

          {step === "review" && capture && (
            <>
              {(capture.confidence === 0 || capture.notes.length > 0) && (
                <div className="muted" style={{ fontSize: 12, color: "var(--accent, #a16207)" }}>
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
                      <span style={{ opacity: 0.72, fontWeight: 400 }}>{m.label}</span>
                    </button>
                  ))}
                </div>
              </div>

              <hr className="divider" />

              <div className="field">
                <div className="field-row">
                  <span className="field-label">Mátrix</span>
                  {!isShaped && <span className="code-badge">{borderCode}</span>}
                </div>
                {isShaped ? (
                  <span className="muted">Figurás szalvétánál nincs mátrix kategorizáció.</span>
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
                          onChange={(e) => handleBorderToggle("edge", e.target.checked)}
                        />
                        Van széle
                      </label>
                      <label className="checkbox-label">
                        <input
                          type="checkbox"
                          checked={hasCorner}
                          onChange={(e) => handleBorderToggle("corner", e.target.checked)}
                        />
                        Van sarka
                      </label>
                      <label className="checkbox-label">
                        <input
                          type="checkbox"
                          checked={hasCenter}
                          onChange={(e) => handleBorderToggle("center", e.target.checked)}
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
                      style={{ height: 20, fontSize: 11, padding: "0 4px" }}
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
                <div className="field-row">
                  <span className="field-label">Hely (Doboz)</span>
                  <button
                    type="button"
                    className={`chip${boxCode === "" ? " active" : ""}`}
                    style={{ height: 22, fontSize: 11 }}
                    onClick={() => {
                      setBoxCode("");
                      setBoxInput("");
                    }}
                  >
                    Kivéve
                  </button>
                </div>

                {boxSuggestions.length > 0 && (
                  <div className="box-suggestions">
                    {boxSuggestions.map((b) => {
                      const active = !boxInput.trim() && boxCode === b.code;
                      return (
                        <button
                          key={b.code}
                          type="button"
                          className={`box-sug-btn${active ? " active" : ""}`}
                          onClick={() => {
                            setBoxCode(b.code);
                            setBoxInput("");
                          }}
                        >
                          <span>
                            <strong className="tabular">{b.code}</strong>
                            {" · "}
                            <span>
                              {[b.size_category, b.material, b.symmetry, b.border_codes]
                                .filter(Boolean)
                                .join(" ")}
                            </span>
                          </span>
                          <span className="muted">
                            {[b.shelf_side, b.shelf_row ? `${b.shelf_row}. sor` : "", b.shelf_depth]
                              .filter(Boolean)
                              .join(" ")}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                )}

                <input
                  className="input tabular"
                  placeholder="Másik dobozkód (pl. 126)..."
                  value={boxInput}
                  onChange={(e) => setBoxInput(e.target.value)}
                />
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
              onClick={() => {
                setCapture(null);
                setError("");
                setStreamKey((k) => k + 1);
                setStep("ready");
              }}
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
              {busy ? "Mentés..." : "Mentés"}
            </button>
          </div>
        )}
      </aside>
    </main>
  );
}
