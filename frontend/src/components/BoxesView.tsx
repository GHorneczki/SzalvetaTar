import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import {
  BORDER_CODES,
  MATERIALS,
  SHELF_SIDES,
  SIZE_CATEGORIES,
  SYMMETRY_PATTERNS,
} from "../types";
import type { BoxItem } from "../types";
import BoxModal from "./BoxModal";
import BoxSummaryModal from "./BoxSummaryModal";
import Icon from "./Icon";
import { BoxTableSkeleton } from "./Skeleton";
import TagSelector from "./TagSelector";

const BOXES_FILTERS_OPEN_KEY = "szalvetatar_boxes_show_filters";

function readBoxesShowFiltersPref(): boolean {
  try {
    return window.localStorage.getItem(BOXES_FILTERS_OPEN_KEY) !== "0";
  } catch {
    return true;
  }
}

interface BoxesViewProps {
  onOpenBox: (boxCode: string) => void;
  initialSummaryBoxCode?: string;
  onClearInitialSummaryBoxCode?: () => void;
}

export default function BoxesView({
  onOpenBox,
  initialSummaryBoxCode = "",
  onClearInitialSummaryBoxCode,
}: BoxesViewProps) {
  const [boxes, setBoxes] = useState<BoxItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [showFilters, setShowFilters] = useState<boolean>(() => readBoxesShowFiltersPref());

  const [q, setQ] = useState("");
  const [shelfSide, setShelfSide] = useState("");
  const [sizeCategory, setSizeCategory] = useState("");
  const [material, setMaterial] = useState("");
  const [symmetry, setSymmetry] = useState("");
  const [borderCode, setBorderCode] = useState("");
  const [themeTags, setThemeTags] = useState<string[]>([]);

  const [modalState, setModalState] = useState<{
    mode: "create" | "edit";
    box?: BoxItem;
  } | null>(null);
  const [summaryBoxCode, setSummaryBoxCode] = useState<string | null>(
    initialSummaryBoxCode || null,
  );

  useEffect(() => {
    if (initialSummaryBoxCode) {
      setSummaryBoxCode(initialSummaryBoxCode);
      onClearInitialSummaryBoxCode?.();
    }
  }, [initialSummaryBoxCode, onClearInitialSummaryBoxCode]);

  const load = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const res = await api.listBoxes({
        q,
        shelf_side: shelfSide,
        size_category: sizeCategory,
        material,
        symmetry,
        border_code: borderCode,
        themes: themeTags.join(","),
      });
      setBoxes(res.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Betöltési hiba.");
    } finally {
      setLoading(false);
    }
  }, [q, shelfSide, sizeCategory, material, symmetry, borderCode, themeTags]);

  useEffect(() => {
    const t = window.setTimeout(() => void load(), 150);
    return () => window.clearTimeout(t);
  }, [load]);

  const clearFilters = () => {
    setQ("");
    setShelfSide("");
    setSizeCategory("");
    setMaterial("");
    setSymmetry("");
    setBorderCode("");
    setThemeTags([]);
  };

  const hasActiveFilters = Boolean(
    q.trim() || shelfSide || sizeCategory || material || symmetry || borderCode || themeTags.length > 0,
  );

  return (
    <main className="page-scroll">
      <div className="toolbar">
        <div className="input-with-icon" style={{ flex: "1 1 220px", maxWidth: 320 }}>
          <Icon name="search" size={16} />
          <input
            className="input"
            placeholder="Doboz keresése (kód, téma, méret)..."
            value={q}
            onChange={(e) => setQ(e.target.value)}
          />
        </div>
        <button
          type="button"
          className={`btn btn-sm${showFilters ? " btn-tonal" : ""}`}
          onClick={() =>
            setShowFilters((s) => {
              const next = !s;
              try {
                window.localStorage.setItem(BOXES_FILTERS_OPEN_KEY, next ? "1" : "0");
              } catch {
                // ignore storage errors
              }
              return next;
            })
          }
        >
          <Icon name="filter_list" size={16} />
          Szűrők
        </button>
        {hasActiveFilters && (
          <button type="button" className="btn btn-sm btn-ghost" onClick={clearFilters}>
            <Icon name="close" size={15} />
            Törlés
          </button>
        )}
        <div style={{ flex: 1 }} />
        <span className="muted tabular" style={{ fontSize: 13 }}>{boxes.length} doboz</span>
        <button
          type="button"
          className="btn btn-sm btn-primary"
          onClick={() => setModalState({ mode: "create" })}
        >
          <Icon name="add" size={16} />
          Új doboz
        </button>
      </div>

      {showFilters && (
        <div className="filter-panel">
          <div className="field-row" style={{ flexWrap: "wrap", gap: 14, alignItems: "flex-start" }}>
            <div className="field" style={{ minWidth: 200 }}>
              <span className="field-label">Polc</span>
              <div className="chip-group">
                <button
                  type="button"
                  className={`chip${shelfSide === "" ? " active" : ""}`}
                  onClick={() => setShelfSide("")}
                >
                  Minden polc
                </button>
                {SHELF_SIDES.map((side) => (
                  <button
                    key={side}
                    type="button"
                    className={`chip${shelfSide === side ? " active" : ""}`}
                    onClick={() => setShelfSide(shelfSide === side ? "" : side)}
                  >
                    {side}
                  </button>
                ))}
              </div>
            </div>

            <div className="field" style={{ minWidth: 200 }}>
              <span className="field-label">Alapanyag</span>
              <div className="chip-group">
                <button
                  type="button"
                  className={`chip${material === "" ? " active" : ""}`}
                  onClick={() => setMaterial("")}
                >
                  Mind
                </button>
                {MATERIALS.map((m) => (
                  <button
                    key={m.code}
                    type="button"
                    className={`chip${material === m.code ? " active" : ""}`}
                    onClick={() => setMaterial(material === m.code ? "" : m.code)}
                  >
                    {m.code} · {m.label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="field">
            <span className="field-label">Méret</span>
            <div className="chip-group">
              <button
                type="button"
                className={`chip${sizeCategory === "" ? " active" : ""}`}
                onClick={() => setSizeCategory("")}
              >
                Mind
              </button>
              {SIZE_CATEGORIES.map((cat) => (
                <button
                  key={cat}
                  type="button"
                  className={`chip${sizeCategory === cat ? " active" : ""}`}
                  onClick={() => setSizeCategory(sizeCategory === cat ? "" : cat)}
                >
                  {cat}
                </button>
              ))}
            </div>
          </div>

          <div className="field">
            <span className="field-label">Mátrix</span>
            <div className="chip-group">
              <button
                type="button"
                className={`chip${symmetry === "" ? " active" : ""}`}
                onClick={() => setSymmetry("")}
              >
                Mind
              </button>
              {SYMMETRY_PATTERNS.map((pat) => (
                <button
                  key={pat}
                  type="button"
                  className={`chip${symmetry === pat ? " active" : ""}`}
                  onClick={() => setSymmetry(symmetry === pat ? "" : pat)}
                >
                  {pat}
                </button>
              ))}
            </div>
          </div>

          <div className="field">
            <span className="field-label">Szél / sarok</span>
            <div className="chip-group">
              <button
                type="button"
                className={`chip${borderCode === "" ? " active" : ""}`}
                onClick={() => setBorderCode("")}
              >
                Mind
              </button>
              {BORDER_CODES.map((bc) => (
                <button
                  key={bc}
                  type="button"
                  className={`chip${borderCode === bc ? " active" : ""}`}
                  onClick={() => setBorderCode(borderCode === bc ? "" : bc)}
                >
                  {bc}
                </button>
              ))}
            </div>
          </div>

          <div className="field">
            <span className="field-label">Téma szűrő</span>
            <TagSelector selected={themeTags} onChange={setThemeTags} />
          </div>
        </div>
      )}

      {error && <div className="error-line">{error}</div>}

      {loading && boxes.length === 0 ? (
        <BoxTableSkeleton rows={8} />
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Kód</th>
                <th>Polc</th>
                <th>Méret / Anyag</th>
                <th>Mátrix / Szél</th>
                <th>Témák</th>
                <th>Darab</th>
                <th style={{ width: 92 }} />
              </tr>
            </thead>
            <tbody>
              {boxes.length === 0 ? (
                <tr>
                  <td colSpan={7} className="muted" style={{ textAlign: "center", padding: 28 }}>
                    Nincs találat a megadott szűrőkre.
                  </td>
                </tr>
              ) : (
                boxes.map((b) => (
                  <tr
                    key={b.code}
                    className="box-row-clickable"
                    onClick={() => setSummaryBoxCode(b.code)}
                  >
                    <td className="tabular" style={{ fontWeight: 600 }}>
                      #{b.code}
                    </td>
                    <td>
                      {[b.shelf_side, b.shelf_row ? `${b.shelf_row}. sor` : "", b.shelf_depth]
                        .filter(Boolean)
                        .join(" · ") || "—"}
                    </td>
                    <td>
                      {b.size_category || "—"} {b.material}
                    </td>
                    <td>
                      <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                        {[b.symmetry, b.border_codes].filter(Boolean).join(" · ") || "—"}
                        {(b.lock_symmetry || b.lock_border) && (
                          <Icon name="lock" size={13} style={{ color: "var(--primary)" }} />
                        )}
                      </span>
                    </td>
                    <td style={{ maxWidth: 280 }}>
                      <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                        {b.themes || (b.is_empty ? "üres" : "—")}
                        {b.lock_themes && (
                          <Icon name="lock" size={13} style={{ color: "var(--primary)" }} />
                        )}
                      </span>
                    </td>
                    <td className="tabular">{b.scanned_count}</td>
                    <td style={{ whiteSpace: "nowrap", textAlign: "right" }}>
                      <button
                        type="button"
                        className="icon-btn"
                        title="Doboz összegzése"
                        aria-label={`#${b.code} összegzése`}
                        onClick={(e) => {
                          e.stopPropagation();
                          setSummaryBoxCode(b.code);
                        }}
                      >
                        <Icon name="open_in_new" size={18} />
                      </button>
                      <button
                        type="button"
                        className="icon-btn"
                        title="Doboz szerkesztése"
                        aria-label={`#${b.code} szerkesztése`}
                        onClick={(e) => {
                          e.stopPropagation();
                          setModalState({ mode: "edit", box: b });
                        }}
                      >
                        <Icon name="edit" size={18} />
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      )}

      {summaryBoxCode && (
        <BoxSummaryModal
          boxCode={summaryBoxCode}
          onClose={() => setSummaryBoxCode(null)}
          onEdit={(box) => {
            setSummaryBoxCode(null);
            setModalState({ mode: "edit", box });
          }}
          onOpenInCatalog={(code) => {
            setSummaryBoxCode(null);
            onOpenBox(code);
          }}
        />
      )}

      {modalState && (
        <BoxModal
          mode={modalState.mode}
          initialBox={modalState.box}
          onClose={() => setModalState(null)}
          onSaved={() => {
            setModalState(null);
            void load();
          }}
        />
      )}
    </main>
  );
}
