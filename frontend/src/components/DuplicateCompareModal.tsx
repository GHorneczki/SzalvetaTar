import { useEffect, useState } from "react";
import { api } from "../api";
import type { CaptureResult, DuplicateMatch, SiftComparisonResult } from "../types";
import Icon from "./Icon";

const LINE_COLORS = ["#fbbc04", "#34a853", "#8ab4f8", "#f28b82", "#fdd663", "#81c995"];

interface DuplicateCompareModalProps {
  capture: CaptureResult;
  imgCacheBust: number;
  duplicates: DuplicateMatch[];
  onKeep: () => void;
  onDiscard: () => void;
}

export default function DuplicateCompareModal({
  capture,
  imgCacheBust,
  duplicates,
  onKeep,
  onDiscard,
}: DuplicateCompareModalProps) {
  const [selectedId, setSelectedId] = useState<number>(duplicates[0]?.napkin_id ?? 0);
  const [showDetails, setShowDetails] = useState(true);
  const [comparison, setComparison] = useState<SiftComparisonResult | null>(null);
  const [loading, setLoading] = useState(false);

  const selectedMatch =
    duplicates.find((d) => d.napkin_id === selectedId) ?? duplicates[0] ?? null;

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onKeep();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onKeep]);

  useEffect(() => {
    if (!selectedMatch) return;
    let active = true;
    setLoading(true);
    setComparison(null);
    api
      .compareCaptureWithNapkin(capture.capture_id, selectedMatch.napkin_id)
      .then((res) => {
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
  }, [capture.capture_id, selectedMatch?.napkin_id]);

  if (!selectedMatch) return null;

  const activeSimilarity = comparison?.similarity ?? selectedMatch.similarity;
  const matches = comparison?.matches ?? [];
  const otherMatches = duplicates.filter((d) => d.napkin_id !== selectedMatch.napkin_id);
  const existingImgUrl = `/api/media/${selectedMatch.cropped_path || selectedMatch.thumbnail_path}`;
  const newImgUrl = `/api/scanner${capture.cropped_url}?t=${imgCacheBust}`;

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
            <span className="match-pill">
              {Math.round(activeSimilarity * 100)}% egyezés
            </span>
          </div>
          <button type="button" className="icon-btn" aria-label="Bezárás" onClick={onKeep}>
            <Icon name="close" size={20} />
          </button>
        </div>

        <div className="compare-body">
          <div className="compare-controls">
            <button
              type="button"
              className={`chip${showDetails ? " active" : ""}`}
              onClick={() => setShowDetails((v) => !v)}
            >
              <Icon name="compare" size={15} />
              Egyező részletek (SIFT)
              {!loading && comparison && (
                <span className="tabular" style={{ opacity: 0.85 }}>
                  ({comparison.inlier_count >= 4 ? comparison.inlier_count : comparison.good_match_count} pont)
                </span>
              )}
            </button>

            <span className="muted" style={{ fontSize: 12 }}>
              {loading
                ? "Részletes SIFT összehasonlítás számítása..."
                : comparison && matches.length > 0
                  ? `${matches.length} kiemelt egyező pont látható`
                  : comparison
                    ? "Nem található kiemelkedő közös SIFT kulcspont"
                    : "Összehasonlító adatok"}
            </span>
          </div>

          <div className="compare-stage">
            <svg
              className="compare-svg"
              viewBox="0 0 860 400"
              role="img"
              aria-label="Új szalvéta és meglévő szalvéta összehasonlítása"
            >
              <rect x="0" y="0" width="400" height="400" rx="10" fill="#202124" />
              <rect x="460" y="0" width="400" height="400" rx="10" fill="#202124" />

              <image
                href={newImgUrl}
                x="0"
                y="0"
                width="400"
                height="400"
                preserveAspectRatio="xMidYMid meet"
              />
              <image
                href={existingImgUrl}
                x="460"
                y="0"
                width="400"
                height="400"
                preserveAspectRatio="xMidYMid meet"
              />

              {showDetails &&
                matches.map((m, idx) => {
                  const color = LINE_COLORS[idx % LINE_COLORS.length];
                  const x1 = m.x1 * 400;
                  const y1 = m.y1 * 400;
                  const x2 = 460 + m.x2 * 400;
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
                      <circle cx={x1} cy={y1} r="4" fill={color} stroke="#141416" strokeWidth="1" />
                      <circle cx={x2} cy={y2} r="4" fill={color} stroke="#141416" strokeWidth="1" />
                    </g>
                  );
                })}
            </svg>

            <div className="compare-captions">
              <div className="compare-caption">
                <span className="compare-caption-title">Új szalvéta</span>
                <span className="compare-caption-sub tabular">
                  {capture.folded_width_cm.toFixed(1)} × {capture.folded_height_cm.toFixed(1)} cm
                </span>
              </div>
              <div className="compare-caption">
                <span className="compare-caption-title">
                  {selectedMatch.name || `Szalvéta #${selectedMatch.napkin_id}`}
                </span>
                <span className="compare-caption-sub tabular">
                  #{selectedMatch.napkin_id} ·{" "}
                  {selectedMatch.box_code ? `Doboz: #${selectedMatch.box_code}` : "Nincs dobozban"}
                </span>
              </div>
            </div>
          </div>

          {otherMatches.length > 0 && (
            <div className="compare-others">
              <span className="field-label">További egyezések:</span>
              <div className="compare-others-strip">
                {duplicates.map((d) => {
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
                      />
                      <div className="compare-other-meta tabular">
                        <span>#{d.napkin_id}</span>
                        <span style={{ color: "var(--warn)" }}>
                          {Math.round(d.similarity * 100)}%
                        </span>
                      </div>
                      <span className="compare-other-box">
                        {d.box_code ? `Doboz: #${d.box_code}` : "Nincs dobozban"}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        <div className="modal-footer">
          <button type="button" className="btn" onClick={onKeep}>
            Megtartás és szerkesztés
          </button>
          <button type="button" className="btn btn-danger-solid" onClick={onDiscard}>
            <Icon name="delete" size={16} />
            Elvetés (már megvan)
          </button>
        </div>
      </div>
    </div>
  );
}
