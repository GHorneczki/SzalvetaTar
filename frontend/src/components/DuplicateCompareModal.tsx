import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { CaptureResult, DuplicateMatch, SiftComparisonResult } from "../types";
import Icon from "./Icon";

const LINE_COLORS = ["#fbbc04", "#34a853", "#8ab4f8", "#f28b82", "#fdd663", "#81c995"];
const SHOW_SIFT_KEY = "szalvetatar_show_sift";

function readShowSiftPref(): boolean {
  try {
    return window.localStorage.getItem(SHOW_SIFT_KEY) !== "0";
  } catch {
    return true;
  }
}

function saveShowSiftPref(value: boolean): void {
  try {
    window.localStorage.setItem(SHOW_SIFT_KEY, value ? "1" : "0");
  } catch {
    // ignore storage errors
  }
}

interface DuplicateCompareModalProps {
  capture: CaptureResult;
  imgCacheBust: number;
  duplicates: DuplicateMatch[];
  onKeep: () => void;
  onDiscard: () => void;
  onQuantityUpdated: (match: DuplicateMatch, newQuantity: number) => void;
}

export default function DuplicateCompareModal({
  capture,
  imgCacheBust,
  duplicates,
  onKeep,
  onDiscard,
  onQuantityUpdated,
}: DuplicateCompareModalProps) {
  const [selectedId, setSelectedId] = useState<number>(duplicates[0]?.napkin_id ?? 0);
  const [showDetails, setShowDetails] = useState<boolean>(() => readShowSiftPref());
  const [comparison, setComparison] = useState<SiftComparisonResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [targetQty, setTargetQty] = useState<number>((duplicates[0]?.quantity ?? 1) + 1);
  const [savingQty, setSavingQty] = useState(false);
  const [qtyError, setQtyError] = useState("");
  const cacheRef = useRef<Map<number, SiftComparisonResult>>(new Map());

  const selectedMatch =
    duplicates.find((d) => d.napkin_id === selectedId) ?? duplicates[0] ?? null;

  useEffect(() => {
    cacheRef.current.clear();
  }, [capture.capture_id, imgCacheBust]);

  useEffect(() => {
    if (selectedMatch) {
      setTargetQty((selectedMatch.quantity ?? 1) + 1);
      setQtyError("");
    }
  }, [selectedMatch?.napkin_id, selectedMatch?.quantity]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onKeep();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onKeep]);

  useEffect(() => {
    if (!selectedMatch || !showDetails) {
      setLoading(false);
      return;
    }
    const cached = cacheRef.current.get(selectedMatch.napkin_id);
    if (cached) {
      setComparison(cached);
      setLoading(false);
      return;
    }
    let active = true;
    setLoading(true);
    setComparison(null);
    api
      .compareCaptureWithNapkin(capture.capture_id, selectedMatch.napkin_id)
      .then((res) => {
        cacheRef.current.set(selectedMatch.napkin_id, res);
        if (active) setComparison(res);
      })
      .catch(() => {
        if (active) setComparison(null);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [capture.capture_id, selectedMatch?.napkin_id, showDetails]);

  if (!selectedMatch) return null;

  const toggleDetails = () => {
    setShowDetails((prev) => {
      const next = !prev;
      saveShowSiftPref(next);
      return next;
    });
  };

  const handleSaveQty = async () => {
    const cleanQty = Math.max(1, Math.floor(targetQty) || 1);
    setSavingQty(true);
    setQtyError("");
    try {
      await api.updateNapkin(selectedMatch.napkin_id, { quantity: cleanQty });
      onQuantityUpdated(selectedMatch, cleanQty);
    } catch (err) {
      setQtyError(err instanceof Error ? err.message : "Nem sikerült menteni a darabszámot.");
      setSavingQty(false);
    }
  };

  const activeSimilarity = comparison?.similarity ?? selectedMatch.similarity;
  const matches = comparison?.matches ?? [];
  const hasMultiple = duplicates.length > 1;
  const otherMatches = duplicates.slice(1);
  // Use compact 400x400 thumbnail for instant, lag-free side-by-side rendering
  const existingImgUrl = `/api/media/${selectedMatch.thumbnail_path || selectedMatch.cropped_path}`;
  const newImgUrl = `/api/scanner${capture.cropped_url}?t=${imgCacheBust}`;
  const pointCount =
    comparison && comparison.inlier_count >= 4
      ? comparison.inlier_count
      : comparison?.good_match_count ?? 0;

  const sizeLabel =
    selectedMatch.width_mm && selectedMatch.height_mm
      ? `${(selectedMatch.width_mm / 10).toFixed(1)} × ${(selectedMatch.height_mm / 10).toFixed(1)} cm`
      : selectedMatch.size_category;

  const catMat = selectedMatch.size_category
    ? /^\d+$/.test(selectedMatch.size_category)
      ? `${selectedMatch.size_category}${selectedMatch.material || ""}`
      : `${selectedMatch.size_category}${selectedMatch.material ? ` ${selectedMatch.material}` : ""}`
    : "";

  const renderSidebarCard = (d: DuplicateMatch) => {
    const isActive = d.napkin_id === selectedMatch.napkin_id;
    return (
      <button
        key={d.napkin_id}
        type="button"
        className={`compare-other-card${isActive ? " active" : ""}`}
        onClick={() => setSelectedId(d.napkin_id)}
      >
        <img
          className="compare-other-thumb"
          src={`/api/media/${d.thumbnail_path}`}
          alt={`#${d.napkin_id}`}
          decoding="async"
        />
        <div className="compare-other-meta tabular">
          <span>#{d.napkin_id}</span>
          <span style={{ color: "var(--warn)" }}>{Math.round(d.similarity * 100)}%</span>
        </div>
        <span className="compare-other-box">
          {d.box_code ? `Doboz: #${d.box_code}` : "Nincs dobozban"}
          {d.quantity && d.quantity > 1 ? ` · ${d.quantity} db` : ""}
        </span>
      </button>
    );
  };

  return (
    <div className="modal-backdrop" style={{ zIndex: 75 }} onClick={onKeep}>
      <div
        className="compare-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="compare-modal-title"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-header">
          <div className="compare-header-meta">
            <h2 id="compare-modal-title" className="modal-title">
              <Icon name="warning" size={20} style={{ color: "var(--warn)" }} />
              Hasonló szalvéta található a katalógusban
            </h2>
            <span className="match-pill">{Math.round(activeSimilarity * 100)}% egyezés</span>
          </div>
          <button type="button" className="icon-btn" aria-label="Bezárás" onClick={onKeep}>
            <Icon name="close" size={20} />
          </button>
        </div>

        <div className="compare-body">
          <div className={`compare-layout${hasMultiple ? "" : " single"}`}>
            {hasMultiple && (
              <aside className="compare-sidebar" aria-label="Találatok listája">
                <span className="compare-sidebar-group-label" style={{ marginTop: 0 }}>
                  Legjobb egyezés
                </span>
                {renderSidebarCard(duplicates[0])}
                {otherMatches.length > 0 && (
                  <>
                    <span className="compare-sidebar-group-label">További egyezések:</span>
                    {otherMatches.map(renderSidebarCard)}
                  </>
                )}
              </aside>
            )}

            <div className="compare-main">
              {qtyError && <div className="error-line">{qtyError}</div>}

              <div className="compare-stage">
                <div className="compare-stage-topbar">
                  <button
                    type="button"
                    className={`compare-eye-btn${showDetails ? " active" : ""}`}
                    title={
                      showDetails
                        ? "Egyező pontok elrejtése"
                        : "Egyező pontok megjelenítése"
                    }
                    aria-label={
                      showDetails
                        ? "Egyező pontok elrejtése"
                        : "Egyező pontok megjelenítése"
                    }
                    onClick={toggleDetails}
                  >
                    <Icon name={showDetails ? "visibility" : "visibility_off"} size={17} />
                  </button>
                  <span className="tabular" style={{ color: "#c4c7c5" }}>
                    {!showDetails
                      ? "Egyező pontok elrejtve"
                      : loading
                        ? "Számítás..."
                        : comparison
                          ? `${pointCount} egyező pont`
                          : "—"}
                  </span>
                </div>

                <div className="compare-pair-wrap">
                  <div className="compare-pair-grid">
                    <div className="compare-img-box">
                      <img
                        className="compare-img"
                        src={newImgUrl}
                        alt="Új szalvéta"
                        decoding="async"
                      />
                    </div>
                    <div className="compare-img-box">
                      <img
                        className="compare-img"
                        src={existingImgUrl}
                        alt={`#${selectedMatch.napkin_id}`}
                        decoding="async"
                      />
                    </div>
                  </div>

                  {showDetails && matches.length > 0 && (
                    <svg
                      className="compare-lines-svg"
                      viewBox="0 0 816 400"
                      preserveAspectRatio="xMidYMid meet"
                      aria-hidden="true"
                    >
                      {matches.map((m, idx) => {
                        const color = LINE_COLORS[idx % LINE_COLORS.length];
                        const x1 = m.x1 * 400;
                        const y1 = m.y1 * 400;
                        const x2 = 416 + m.x2 * 400;
                        const y2 = m.y2 * 400;
                        return (
                          <g key={idx} opacity={0.85}>
                            <line
                              x1={x1}
                              y1={y1}
                              x2={x2}
                              y2={y2}
                              stroke={color}
                              strokeWidth="1.5"
                            />
                            <circle cx={x1} cy={y1} r="3.5" fill={color} stroke="#141416" strokeWidth="1" />
                            <circle cx={x2} cy={y2} r="3.5" fill={color} stroke="#141416" strokeWidth="1" />
                          </g>
                        );
                      })}
                    </svg>
                  )}
                </div>

                <div className="compare-captions">
                  <div className="compare-caption">
                    <div className="compare-caption-row">
                      <span className="compare-caption-title">Új szalvéta</span>
                      <span className="compare-caption-sub tabular">
                        {capture.folded_width_cm.toFixed(1)} × {capture.folded_height_cm.toFixed(1)} cm
                      </span>
                    </div>
                  </div>

                  <div className="compare-caption">
                    <div className="compare-caption-row">
                      <a
                        className="meta-link"
                        href={`/?tab=catalog&napkin=${selectedMatch.napkin_id}`}
                        target="_blank"
                        rel="noopener noreferrer"
                        title="Szalvéta megnyitása új lapon"
                      >
                        <span className="compare-caption-title">
                          #{selectedMatch.napkin_id} ·{" "}
                          {selectedMatch.name || `Szalvéta #${selectedMatch.napkin_id}`}
                        </span>
                        <Icon name="open_in_new" size={14} />
                      </a>
                      <span className="compare-caption-sub tabular">
                        {sizeLabel}
                        {catMat ? ` · ${catMat}` : ""}
                      </span>
                    </div>
                    <div className="compare-caption-row">
                      {selectedMatch.box_code ? (
                        <a
                          className="meta-link"
                          href={`/?tab=boxes&box=${encodeURIComponent(selectedMatch.box_code)}`}
                          target="_blank"
                          rel="noopener noreferrer"
                          title="Doboz megnyitása új lapon"
                        >
                          Doboz: #{selectedMatch.box_code}
                          <Icon name="open_in_new" size={14} />
                        </a>
                      ) : (
                        <span className="compare-caption-sub">Nincs dobozban</span>
                      )}
                      <span className="compare-caption-sub tabular">
                        Jelenleg: {selectedMatch.quantity ?? 1} db
                      </span>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>

        <div className="compare-footer">
          <div className="compare-footer-group">
            <span className="field-label" style={{ fontSize: 12 }}>
              Darabszám:
            </span>
            <div className="qty-stepper">
              <button
                type="button"
                className="qty-stepper-btn"
                disabled={savingQty || targetQty <= 1}
                aria-label="Kevesebb"
                onClick={() => setTargetQty((q) => Math.max(1, q - 1))}
              >
                <Icon name="remove" size={16} />
              </button>
              <input
                type="number"
                min={1}
                className="qty-stepper-input"
                value={targetQty}
                disabled={savingQty}
                aria-label="Új darabszám"
                onChange={(e) => {
                  const v = Number.parseInt(e.target.value, 10);
                  if (Number.isFinite(v) && v >= 1) setTargetQty(v);
                }}
              />
              <button
                type="button"
                className="qty-stepper-btn"
                disabled={savingQty}
                aria-label="Több"
                onClick={() => setTargetQty((q) => q + 1)}
              >
                <Icon name="add" size={16} />
              </button>
            </div>
            <button
              type="button"
              className="btn btn-tonal btn-sm"
              disabled={savingQty}
              onClick={() => void handleSaveQty()}
            >
              <Icon name="check" size={15} />
              {savingQty ? "Mentés..." : "Darabszám mentése"}
            </button>
          </div>

          <div className="compare-footer-group">
            <button type="button" className="btn" disabled={savingQty} onClick={onKeep}>
              Megtartás és szerkesztés
            </button>
            <button
              type="button"
              className="btn btn-danger-solid"
              disabled={savingQty}
              onClick={onDiscard}
            >
              <Icon name="delete" size={16} />
              Elvetés
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
