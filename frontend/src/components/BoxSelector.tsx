import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import type { BoxItem } from "../types";
import BoxModal from "./BoxModal";
import Icon from "./Icon";

function foldHu(value: string): string {
  return value
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .trim();
}

function normalizeBoxCode(raw: string): string {
  const cleaned = raw.trim();
  if (/^\d+$/.test(cleaned) && cleaned.length < 3) {
    return cleaned.padStart(3, "0");
  }
  return cleaned;
}

interface BoxSelectorProps {
  value: string | null;
  onChange: (code: string | null) => void;
  lastUsedBoxCode?: string | null;
  defaultSizeCategory?: string;
  defaultMaterial?: string;
  placeholder?: string;
}

export default function BoxSelector({
  value,
  onChange,
  lastUsedBoxCode,
  defaultSizeCategory = "18",
  defaultMaterial = "T",
  placeholder = "Doboz keresése vagy új kód...",
}: BoxSelectorProps) {
  const [boxes, setBoxes] = useState<BoxItem[]>([]);
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState(false);
  const [createCode, setCreateCode] = useState<string | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);

  const loadBoxes = useCallback(async () => {
    try {
      const res = await api.listBoxes();
      setBoxes(res.items);
    } catch {
      // keep existing state on transient errors
    }
  }, []);

  useEffect(() => {
    void loadBoxes();
  }, [loadBoxes]);

  useEffect(() => {
    const onOutside = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", onOutside);
    return () => document.removeEventListener("mousedown", onOutside);
  }, []);

  const filtered = useMemo(() => {
    const qNorm = foldHu(query);
    if (!qNorm) return boxes.slice(0, 40);
    return boxes
      .filter((b) => {
        const hay = foldHu(
          [
            b.code,
            b.size_category,
            b.material,
            b.symmetry,
            b.border_codes,
            b.themes,
            b.shelf_side,
          ].join(" "),
        );
        return hay.includes(qNorm);
      })
      .slice(0, 40);
  }, [boxes, query]);

  const exactCodeExists = useMemo(() => {
    const raw = query.trim();
    if (!raw) return true;
    const norm = normalizeBoxCode(raw).toLowerCase();
    return boxes.some((b) => b.code.toLowerCase() === norm || b.code.toLowerCase() === raw.toLowerCase());
  }, [boxes, query]);

  const selectedBox = useMemo(
    () => (value ? boxes.find((b) => b.code === value) ?? null : null),
    [boxes, value],
  );

  const openCreateModal = (rawCode: string) => {
    setCreateCode(rawCode.trim());
    setOpen(false);
  };

  return (
    <div className="tag-picker" ref={containerRef}>
      <div className="chip-group">
        <button
          type="button"
          className={`chip${!value ? " active" : ""}`}
          onClick={() => onChange(null)}
        >
          Nincs dobozban
        </button>
        {lastUsedBoxCode && (
          <button
            type="button"
            className={`chip${value === lastUsedBoxCode ? " active" : ""}`}
            onClick={() => onChange(lastUsedBoxCode)}
          >
            <Icon name="schedule" size={14} />
            Legutóbbi: #{lastUsedBoxCode}
          </button>
        )}
      </div>

      {value && (
        <div className="selected-tags">
          <span className="selected-tag">
            <Icon name="inventory_2" size={14} />
            <strong>#{value}</strong>
            {selectedBox && (
              <span style={{ opacity: 0.8 }}>
                {[selectedBox.size_category, selectedBox.material, selectedBox.themes]
                  .filter(Boolean)
                  .slice(0, 2)
                  .join(" · ")}
              </span>
            )}
            <button
              type="button"
              aria-label="Doboz eltávolítása"
              onClick={() => onChange(null)}
            >
              <Icon name="close" size={14} />
            </button>
          </span>
        </div>
      )}

      <div style={{ position: "relative" }}>
        <div className="input-with-icon">
          <Icon name="search" size={16} />
          <input
            type="text"
            className="input"
            placeholder={placeholder}
            value={query}
            onFocus={() => setOpen(true)}
            onChange={(e) => {
              setQuery(e.target.value);
              setOpen(true);
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter" && query.trim()) {
                e.preventDefault();
                const norm = normalizeBoxCode(query).toLowerCase();
                const exact = boxes.find((b) => b.code.toLowerCase() === norm);
                if (exact) {
                  onChange(exact.code);
                  setQuery("");
                  setOpen(false);
                } else if (!exactCodeExists) {
                  openCreateModal(query);
                } else if (filtered.length > 0) {
                  onChange(filtered[0].code);
                  setQuery("");
                  setOpen(false);
                }
              }
            }}
          />
        </div>

        {open && (
          <div className="tag-dropdown" role="listbox">
            {!exactCodeExists && query.trim() && (
              <button
                type="button"
                className="tag-option create"
                onClick={() => openCreateModal(query)}
              >
                <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                  <Icon name="add" size={16} />
                  Új doboz létrehozása: „{query.trim()}”
                </span>
              </button>
            )}
            {filtered.map((b) => (
              <button
                key={b.code}
                type="button"
                className="tag-option"
                onClick={() => {
                  onChange(b.code);
                  setQuery("");
                  setOpen(false);
                }}
              >
                <span>
                  <strong className="tabular">#{b.code}</strong>
                  {" · "}
                  <span className="muted">
                    {[b.size_category, b.material, b.symmetry, b.border_codes]
                      .filter(Boolean)
                      .join(" ")}
                  </span>
                </span>
                {b.themes && (
                  <span
                    className="muted"
                    style={{
                      fontSize: 12,
                      maxWidth: 150,
                      whiteSpace: "nowrap",
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                    }}
                  >
                    {b.themes}
                  </span>
                )}
              </button>
            ))}
            {filtered.length === 0 && exactCodeExists && (
              <div className="tag-option muted">Nincs további találat</div>
            )}
          </div>
        )}
      </div>

      {createCode !== null && (
        <BoxModal
          mode="create"
          initialBox={{
            code: createCode,
            size_category: defaultSizeCategory,
            material: defaultMaterial,
          }}
          onClose={() => setCreateCode(null)}
          onSaved={(created) => {
            setBoxes((prev) =>
              [...prev.filter((b) => b.code !== created.code), created].sort((a, b) =>
                a.code.localeCompare(b.code),
              ),
            );
            onChange(created.code);
            setQuery("");
            setCreateCode(null);
          }}
        />
      )}
    </div>
  );
}
