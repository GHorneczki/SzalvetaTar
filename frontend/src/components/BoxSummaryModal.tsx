import { useEffect, useState } from "react";
import { api } from "../api";
import { MATERIALS } from "../types";
import type { BoxItem, BoxSummary } from "../types";
import Icon from "./Icon";
import { DetailFormSkeleton } from "./Skeleton";

function splitTokens(raw: string | undefined): string[] {
  if (!raw) return [];
  return raw
    .split(/[,;|]+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

interface BoxSummaryModalProps {
  boxCode: string;
  onClose: () => void;
  onEdit: (box: BoxItem) => void;
  onOpenInCatalog: (boxCode: string) => void;
}

export default function BoxSummaryModal({
  boxCode,
  onClose,
  onEdit,
  onOpenInCatalog,
}: BoxSummaryModalProps) {
  const [summary, setSummary] = useState<BoxSummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose]);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    api
      .getBoxSummary(boxCode)
      .then((res) => {
        if (active) setSummary(res);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Betöltési hiba.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [boxCode]);

  const box = summary?.box;
  const matLabel = box?.material
    ? (() => {
        const found = MATERIALS.find((m) => m.code === box.material.toUpperCase());
        return found ? `${found.code} · ${found.label}` : box.material;
      })()
    : "—";

  const locationText = box
    ? [box.shelf_side, box.shelf_row ? `${box.shelf_row}. sor` : "", box.shelf_depth]
        .filter(Boolean)
        .join(" · ") || "Nincs megadva"
    : "—";

  const symmetries = splitTokens(box?.symmetry);
  const borders = splitTokens(box?.border_codes);
  const declaredThemes = splitTokens(box?.themes);
  const maxThemeCount = Math.max(
    1,
    summary?.untagged_count ?? 0,
    ...(summary?.theme_counts.map((t) => t.count) ?? [0]),
  );

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="box-summary-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="box-summary-title"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-header">
          <div className="compare-header-meta">
            <h2 id="box-summary-title" className="modal-title">
              <Icon name="inventory_2" size={20} style={{ color: "var(--primary)" }} />
              Doboz #{box?.code ?? boxCode}
            </h2>
            {summary && (
              <span className="code-badge tabular">{summary.napkin_count} db</span>
            )}
          </div>
          <button type="button" className="icon-btn" aria-label="Bezárás" onClick={onClose}>
            <Icon name="close" size={20} />
          </button>
        </div>

        <div className="modal-body">
          {error && <div className="error-line">{error}</div>}
          {loading && !summary ? (
            <DetailFormSkeleton />
          ) : (
            summary &&
            box && (
              <>
                <div className="summary-grid">
                  <div className="summary-stat">
                    <span className="summary-stat-label">Elhelyezkedés</span>
                    <span className="summary-stat-value">{locationText}</span>
                  </div>
                  <div className="summary-stat">
                    <span className="summary-stat-label">Méret</span>
                    <span className="summary-stat-value">{box.size_category || "—"}</span>
                  </div>
                  <div className="summary-stat">
                    <span className="summary-stat-label">Alapanyag</span>
                    <span className="summary-stat-value">{matLabel}</span>
                  </div>
                </div>

                {(symmetries.length > 0 || borders.length > 0) && (
                  <div className="field-row" style={{ flexWrap: "wrap", alignItems: "flex-start", gap: 14 }}>
                    {symmetries.length > 0 && (
                      <div className="field">
                        <span className="field-label" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                          Mátrix
                          {box.lock_symmetry && <Icon name="lock" size={13} style={{ color: "var(--primary)" }} />}
                        </span>
                        <div className="chip-group">
                          {symmetries.map((s) => (
                            <span key={s} className="code-badge">
                              {s}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                    {borders.length > 0 && (
                      <div className="field">
                        <span className="field-label" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                          Szél / sarok
                          {box.lock_border && <Icon name="lock" size={13} style={{ color: "var(--primary)" }} />}
                        </span>
                        <div className="chip-group">
                          {borders.map((b) => (
                            <span key={b} className="code-badge neutral">
                              {b}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}

                {declaredThemes.length > 0 && (
                  <div className="field">
                    <span className="field-label" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                      Beállított témák
                      {box.lock_themes && <Icon name="lock" size={13} style={{ color: "var(--primary)" }} />}
                    </span>
                    <div className="chip-group">
                      {declaredThemes.map((t) => (
                        <span key={t} className="card-tag">
                          {t}
                        </span>
                      ))}
                    </div>
                  </div>
                )}

                {box.notes && (
                  <div className="field">
                    <span className="field-label">Megjegyzés</span>
                    <span style={{ fontSize: 13 }}>{box.notes}</span>
                  </div>
                )}

                <hr className="divider" />

                <div className="field">
                  <span className="field-label">Témák szerinti darabszám</span>
                  {summary.napkin_count === 0 && summary.theme_counts.length === 0 ? (
                    <span className="muted" style={{ fontSize: 13 }}>
                      Még nincs szkennelt szalvéta ebben a dobozban.
                    </span>
                  ) : (
                    <div className="theme-breakdown">
                      {summary.theme_counts.map((tc) => (
                        <div key={tc.name} className="theme-row">
                          <span className="theme-name">{tc.name}</span>
                          <div className="theme-bar-track">
                            <div
                              className="theme-bar-fill"
                              style={{
                                width: `${tc.count > 0 ? Math.max(4, (tc.count / maxThemeCount) * 100) : 0}%`,
                              }}
                            />
                          </div>
                          <span className="theme-count">{tc.count} db</span>
                        </div>
                      ))}
                      {summary.untagged_count > 0 && (
                        <div className="theme-row">
                          <span className="theme-name muted">Címke nélkül</span>
                          <div className="theme-bar-track">
                            <div
                              className="theme-bar-fill"
                              style={{
                                width: `${Math.max(4, (summary.untagged_count / maxThemeCount) * 100)}%`,
                                background: "var(--border-strong)",
                              }}
                            />
                          </div>
                          <span className="theme-count">{summary.untagged_count} db</span>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </>
            )
          )}
        </div>

        <div className="modal-footer">
          <button type="button" className="btn btn-ghost" onClick={onClose}>
            Bezárás
          </button>
          {box && (
            <>
              <button type="button" className="btn" onClick={() => onEdit(box)}>
                <Icon name="edit" size={16} />
                Szerkesztés
              </button>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => onOpenInCatalog(box.code)}
              >
                <Icon name="open_in_new" size={16} />
                Megnyitás a katalógusban
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
