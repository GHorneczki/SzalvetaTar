import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import { MATERIALS, SIZE_CATEGORIES } from "../types";
import type { NapkinItem } from "../types";
import NapkinDetailModal from "./NapkinDetailModal";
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
  const [loading, setLoading] = useState(false);

  const [q, setQ] = useState("");
  const [sizeCategory, setSizeCategory] = useState("");
  const [material, setMaterial] = useState("");
  const [status, setStatus] = useState("all");
  const [boxCode, setBoxCode] = useState(initialBoxFilter);
  const [tags, setTags] = useState<string[]>([]);
  const [tagMode, setTagMode] = useState<"and" | "or">("and");
  const [minSize, setMinSize] = useState("");
  const [maxSize, setMaxSize] = useState("");
  const [sort, setSort] = useState("newest");

  const [selectedIds, setSelectedIds] = useState<Set<number>>(new Set());
  const [activeId, setActiveId] = useState<number | null>(null);
  const [showFilters, setShowFilters] = useState(false);
  const [classifying, setClassifying] = useState(false);
  const [classifyNotice, setClassifyNotice] = useState("");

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
  }, [q, tags, tagMode, sizeCategory, material, boxCode, status, minSize, maxSize, sort]);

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

  const handleBulkClassify = async () => {
    setClassifying(true);
    setClassifyNotice("");
    try {
      const res = await api.classifyBulk({
        ids: Array.from(selectedIds),
        only_untagged: selectedIds.size === 0,
      });
      setClassifyNotice(
        `Osztályozva: ${res.processed} db (+${res.tags_added} címke)`,
      );
      await load();
    } catch (err) {
      setClassifyNotice(
        err instanceof Error ? err.message : "Sikertelen osztályozás.",
      );
    } finally {
      setClassifying(false);
    }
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
      if (boxCode.trim()) sp.set("box_code", boxCode.trim());
      if (status !== "all") sp.set("status", status);
    }
    window.location.href = `/api/export/zip?${sp.toString()}`;
  };

  return (
    <main className="page-scroll">
      <div className="toolbar">
        <input
          className="input"
          style={{ maxWidth: 260 }}
          placeholder="Keresés (név, címke, doboz, kód)..."
          value={q}
          onChange={(e) => setQ(e.target.value)}
        />
        <input
          className="input tabular"
          style={{ width: 92 }}
          placeholder="Doboz"
          value={boxCode}
          onChange={(e) => setBoxCode(e.target.value)}
        />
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
              {m.code}
            </button>
          ))}
        </div>
        <button
          type="button"
          className={`btn btn-sm${showFilters ? " btn-primary" : ""}`}
          onClick={() => setShowFilters((s) => !s)}
        >
          Szűrők
        </button>
        <div style={{ flex: 1 }} />
        <span className="muted tabular">{total} db</span>
        {classifyNotice && (
          <span className="muted tabular" style={{ color: "var(--ok)" }}>
            {classifyNotice}
          </span>
        )}
        <button
          type="button"
          className="btn btn-sm"
          disabled={classifying}
          onClick={() => void handleBulkClassify()}
        >
          {classifying
            ? "Osztályozás..."
            : selectedIds.size > 0
              ? `Automatikus (${selectedIds.size})`
              : "Automatikus címkézés"}
        </button>
        <button type="button" className="btn btn-sm" onClick={handleExportZip}>
          {selectedIds.size > 0 ? `ZIP (${selectedIds.size})` : "ZIP letöltés"}
        </button>
        <a className="btn btn-sm" href="/api/export/backup" style={{ textDecoration: "none" }}>
          Mentés
        </a>
      </div>

      {showFilters && (
        <div className="toolbar" style={{ flexDirection: "column", alignItems: "stretch" }}>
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

          <div className="field-row" style={{ flexWrap: "wrap" }}>
            <div className="chip-group">
              {[
                { key: "all", label: "Minden állapot" },
                { key: "in_box", label: "Dobozban" },
                { key: "removed", label: "Kivéve" },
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
                style={{ width: 72, height: 28 }}
                placeholder="min cm"
                value={minSize}
                onChange={(e) => setMinSize(e.target.value)}
              />
              <span className="muted">–</span>
              <input
                className="input tabular"
                style={{ width: 72, height: 28 }}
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
                  className={`chip${tagMode === "and" ? " active" : ""}`}
                  style={{ height: 22, fontSize: 11 }}
                  onClick={() => setTagMode("and")}
                >
                  ÉS
                </button>
                <button
                  type="button"
                  className={`chip${tagMode === "or" ? " active" : ""}`}
                  style={{ height: 22, fontSize: 11 }}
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
        <span className="muted">Betöltés...</span>
      ) : items.length === 0 ? (
        <span className="muted">Nincs találat.</span>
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
                  <div className="napkin-card-title">
                    {item.name || codeLine}
                  </div>
                  <div className="napkin-card-meta tabular">
                    <span>
                      {(item.width_mm / 10).toFixed(1)}×{(item.height_mm / 10).toFixed(1)} cm
                    </span>
                    <span className="code-badge">
                      {item.box_code ? `#${item.box_code}` : "Kivéve"}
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
