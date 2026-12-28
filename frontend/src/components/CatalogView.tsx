import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import { BORDER_CODES, MATERIALS, SIZE_CATEGORIES, SYMMETRY_PATTERNS } from "../types";
import type { NapkinItem } from "../types";
import Icon from "./Icon";
import NapkinDetailModal from "./NapkinDetailModal";
import { CatalogGridSkeleton } from "./Skeleton";
import TagSelector from "./TagSelector";

interface CatalogViewProps {
  initialBoxFilter: string;
  onClearInitialBoxFilter: () => void;
}

export default function CatalogView({
  initialBoxFilter,
  onClearInitialBoxFilter,
}: CatalogViewProps) {
  const [items, setItems] = useState<NapkinItem[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);

  const [q, setQ] = useState("");
  const [sizeCategory, setSizeCategory] = useState("");
  const [material, setMaterial] = useState("");
  const [symmetry, setSymmetry] = useState("");
  const [borderCode, setBorderCode] = useState("");
  const [status, setStatus] = useState("all");
  const [boxCode, setBoxCode] = useState(initialBoxFilter);
  const [tags, setTags] = useState<string[]>([]);
  const [tagMode, setTagMode] = useState<"and" | "or">("and");
  const [minSize, setMinSize] = useState("");
  const [maxSize, setMaxSize] = useState("");
  const [sort, setSort] = useState("newest");

  const [selectedIds, setSelectedIds] = useState<Set<number>>(new Set());
  const [activeId, setActiveId] = useState<number | null>(null);
  const [showFilters, setShowFilters] = useState(true);

  useEffect(() => {
    if (initialBoxFilter) {
      setBoxCode(initialBoxFilter);
      onClearInitialBoxFilter();
    }
  }, [initialBoxFilter, onClearInitialBoxFilter]);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const res = await api.listNapkins({
        q,
        tags,
        tag_mode: tagMode,
        size_category: sizeCategory,
        material,
        symmetry,
        border_code: borderCode,
        box_code: boxCode,
        status,
        min_size_cm: minSize,
        max_size_cm: maxSize,
        sort,
      });
      setItems(res.items);
      setTotal(res.total);
    } finally {
      setLoading(false);
    }
  }, [q, tags, tagMode, sizeCategory, material, symmetry, borderCode, boxCode, status, minSize, maxSize, sort]);

  useEffect(() => {
    const t = window.setTimeout(() => void load(), 150);
    return () => window.clearTimeout(t);
  }, [load]);

  const toggleSelect = (id: number) => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const handleExportZip = () => {
    const sp = new URLSearchParams();
    if (selectedIds.size > 0) {
      selectedIds.forEach((id) => sp.append("ids", String(id)));
    } else {
      if (q.trim()) sp.set("q", q.trim());
      tags.forEach((t) => sp.append("tags", t));
      sp.set("tag_mode", tagMode);
      if (sizeCategory) sp.set("size_category", sizeCategory);
      if (material) sp.set("material", material);
      if (symmetry) sp.set("symmetry", symmetry);
      if (borderCode) sp.set("border_code", borderCode);
      if (boxCode.trim()) sp.set("box_code", boxCode.trim());
      if (status !== "all") sp.set("status", status);
    }
    window.location.href = `/api/export/zip?${sp.toString()}`;
  };

  const clearFilters = () => {
    setQ("");
    setBoxCode("");
    setSizeCategory("");
    setMaterial("");
    setSymmetry("");
    setBorderCode("");
    setStatus("all");
    setTags([]);
    setMinSize("");
    setMaxSize("");
    setSort("newest");
  };

  const hasActiveFilters = Boolean(
    q.trim() ||
      boxCode.trim() ||
      sizeCategory ||
      material ||
      symmetry ||
      borderCode ||
      status !== "all" ||
      tags.length > 0 ||
      minSize ||
      maxSize,
  );

  return (
    <main className="page-scroll">
      <div className="toolbar">
        <div className="input-with-icon" style={{ flex: "1 1 220px", maxWidth: 320 }}>
          <Icon name="search" size={16} />
          <input
            className="input"
            placeholder="Keresés (név, címke, doboz, kód)..."
            value={q}
            onChange={(e) => setQ(e.target.value)}
          />
        </div>
        <input
          className="input tabular"
          style={{ width: 96 }}
          placeholder="Doboz"
          value={boxCode}
          onChange={(e) => setBoxCode(e.target.value)}
        />
        <button
          type="button"
          className={`btn btn-sm${showFilters ? " btn-tonal" : ""}`}
          onClick={() => setShowFilters((s) => !s)}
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
        <span className="muted tabular" style={{ fontSize: 13 }}>{total} db</span>
        <button
          type="button"
          className="btn btn-sm"
          title="Szűrt vagy kijelölt szalvéták letöltése (képek + CSV/JSON)"
          onClick={handleExportZip}
        >
          <Icon name="download" size={16} />
          {selectedIds.size > 0 ? `ZIP (${selectedIds.size})` : "ZIP letöltés"}
        </button>
        <a
          className="btn btn-sm"
          href="/api/export/backup"
          title="Teljes biztonsági mentés letöltése (SQLite adatbázis + összes kép)"
          style={{ textDecoration: "none" }}
        >
          <Icon name="backup" size={16} />
          Mentés
        </a>
      </div>

      {showFilters && (
        <div className="filter-panel">
          <div className="field">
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

          <div className="field">
            <span className="field-label">Méret kategória</span>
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

          <div className="field-row" style={{ flexWrap: "wrap", gap: 12 }}>
            <div className="chip-group">
              {[
                { key: "all", label: "Minden állapot" },
                { key: "in_box", label: "Dobozban" },
                { key: "removed", label: "Nincs dobozban" },
              ].map((s) => (
                <button
                  key={s.key}
                  type="button"
                  className={`chip${status === s.key ? " active" : ""}`}
                  onClick={() => setStatus(s.key)}
                >
                  {s.label}
                </button>
              ))}
            </div>

            <div className="chip-group" style={{ alignItems: "center" }}>
              <input
                className="input tabular"
                style={{ width: 76, height: 30 }}
                placeholder="min cm"
                value={minSize}
                onChange={(e) => setMinSize(e.target.value)}
              />
              <span className="muted">–</span>
              <input
                className="input tabular"
                style={{ width: 76, height: 30 }}
                placeholder="max cm"
                value={maxSize}
                onChange={(e) => setMaxSize(e.target.value)}
              />
              <div className="chip-group">
                {[
                  { id: "newest", label: "Legújabb" },
                  { id: "name", label: "Név" },
                  { id: "size_asc", label: "Méret ↑" },
                  { id: "size_desc", label: "Méret ↓" },
                ].map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    className={`chip${sort === opt.id ? " active" : ""}`}
                    onClick={() => setSort(opt.id)}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="field">
            <div className="field-row">
              <span className="field-label">Címke szűrő</span>
              <div className="chip-group">
                <button
                  type="button"
                  className={`chip chip-sm${tagMode === "and" ? " active" : ""}`}
                  onClick={() => setTagMode("and")}
                >
                  ÉS
                </button>
                <button
                  type="button"
                  className={`chip chip-sm${tagMode === "or" ? " active" : ""}`}
                  onClick={() => setTagMode("or")}
                >
                  VAGY
                </button>
              </div>
            </div>
            <TagSelector selected={tags} onChange={setTags} />
          </div>
        </div>
      )}

      {loading && items.length === 0 ? (
        <CatalogGridSkeleton count={10} />
      ) : items.length === 0 ? (
        <div className="muted" style={{ padding: "32px 0", textAlign: "center" }}>
          Nincs találat a megadott szűrőkre.
        </div>
      ) : (
        <div className="napkin-grid">
          {items.map((item) => {
            const isSelected = selectedIds.has(item.id);
            const codeLine = [
              `${item.size_category}${item.material}`,
              item.symmetry,
              item.border_code,
            ]
              .filter(Boolean)
              .join(" · ");
            return (
              <div
                key={item.id}
                className={`napkin-card${isSelected ? " selected" : ""}`}
                onClick={() => setActiveId(item.id)}
              >
                <div className="napkin-card-img-wrap">
                  <input
                    type="checkbox"
                    className="napkin-card-select"
                    checked={isSelected}
                    onClick={(e) => e.stopPropagation()}
                    onChange={() => toggleSelect(item.id)}
                    aria-label="Kijelölés exportáláshoz"
                  />
                  <img
                    className="napkin-card-img"
                    src={`/api/media/${item.thumbnail_path}`}
                    alt={item.name || codeLine}
                    loading="lazy"
                  />
                </div>
                <div className="napkin-card-body">
                  <div className="napkin-card-title">{item.name || codeLine}</div>
                  <div className="napkin-card-meta tabular">
                    <span>
                      {(item.width_mm / 10).toFixed(1)}×{(item.height_mm / 10).toFixed(1)} cm
                    </span>
                    <span className={`code-badge${item.box_code ? "" : " neutral"}`}>
                      {item.box_code ? `#${item.box_code}` : "Nincs dobozban"}
                    </span>
                  </div>
                  {item.tag_names.length > 0 && (
                    <div className="card-tags">
                      {item.tag_names.slice(0, 3).map((t) => (
                        <span key={t} className="card-tag">
                          {t}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}

      {activeId !== null && (
        <NapkinDetailModal
          napkinId={activeId}
          onClose={() => setActiveId(null)}
          onSaved={() => void load()}
          onDeleted={(id) => {
            setSelectedIds((prev) => {
              const next = new Set(prev);
              next.delete(id);
              return next;
            });
            void load();
          }}
        />
      )}
    </main>
  );
}
