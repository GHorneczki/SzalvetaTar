import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { checkBoxCompatibility } from "../types";
import type { BoxItem, NapkinBoxCandidateAttrs } from "../types";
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
  napkinAttrs?: NapkinBoxCandidateAttrs;
  onIncompatibleAutoClear?: () => void;
  placeholder?: string;
}

export default function BoxSelector({
  value,
  onChange,
  lastUsedBoxCode,
  defaultSizeCategory = "18",
  defaultMaterial = "T",
  napkinAttrs,
  onIncompatibleAutoClear,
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

  const filteredWithCompat = useMemo(() => {
    const qNorm = foldHu(query);
    const matching = !qNorm
      ? boxes
      : boxes.filter((b) => {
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
        });
    const annotated = matching.map((b) => ({
      box: b,
      check: napkinAttrs ? checkBoxCompatibility(b, napkinAttrs) : { compatible: true },
    }));
    // Show compatible boxes first so valid choices are immediately at the top
    annotated.sort((a, b) => Number(b.check.compatible) - Number(a.check.compatible));
    return annotated.slice(0, 40);
  }, [boxes, query, napkinAttrs]);

  const exactCodeExists = useMemo(() => {
    const raw = query.trim();
    if (!raw) return true;
    const norm = normalizeBoxCode(raw).toLowerCase();
    return boxes.some(
      (b) => b.code.toLowerCase() === norm || b.code.toLowerCase() === raw.toLowerCase(),
    );
  }, [boxes, query]);

  const selectedBox = useMemo(
    () => (value ? boxes.find((b) => b.code === value) ?? null : null),
    [boxes, value],
  );

  const selectedCheck = useMemo(
    () =>
      selectedBox && napkinAttrs
        ? checkBoxCompatibility(selectedBox, napkinAttrs)
        : { compatible: true },
    [selectedBox, napkinAttrs],
  );

  const lastBoxCheck = useMemo(() => {
    if (!lastUsedBoxCode || !napkinAttrs) return { compatible: true };
    const b = boxes.find((item) => item.code === lastUsedBoxCode);
    return b ? checkBoxCompatibility(b, napkinAttrs) : { compatible: true };
  }, [boxes, lastUsedBoxCode, napkinAttrs]);

  useEffect(() => {
    if (selectedBox && !selectedCheck.compatible && onIncompatibleAutoClear) {
      onIncompatibleAutoClear();
    }
  }, [selectedBox, selectedCheck.compatible, onIncompatibleAutoClear]);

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
            disabled={!lastBoxCheck.compatible}
            title={
              lastBoxCheck.compatible
                ? undefined
                : `Nem kompatibilis (${lastBoxCheck.reason})`
            }
            onClick={() => {
              if (lastBoxCheck.compatible) onChange(lastUsedBoxCode);
            }}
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

      {selectedBox && !selectedCheck.compatible && (
        <div className="error-line" style={{ fontSize: 12, padding: "6px 10px" }}>
          Nem tehető a(z) #{selectedBox.code} dobozba ({selectedCheck.reason}).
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
                  const chk = napkinAttrs
                    ? checkBoxCompatibility(exact, napkinAttrs)
                    : { compatible: true };
                  if (chk.compatible) {
                    onChange(exact.code);
                    setQuery("");
                    setOpen(false);
                  }
                } else if (!exactCodeExists) {
                  openCreateModal(query);
                } else {
                  const firstOk = filteredWithCompat.find((item) => item.check.compatible);
                  if (firstOk) {
                    onChange(firstOk.box.code);
                    setQuery("");
                    setOpen(false);
                  }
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
            {filteredWithCompat.map(({ box: b, check }) => (
              <button
                key={b.code}
                type="button"
                className={`tag-option${check.compatible ? "" : " disabled"}`}
                disabled={!check.compatible}
                title={check.compatible ? undefined : `Nem kompatibilis: ${check.reason}`}
                onClick={() => {
                  if (!check.compatible) return;
                  onChange(b.code);
                  setQuery("");
                  setOpen(false);
                }}
              >
                <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                  <strong className="tabular">#{b.code}</strong>
                  <span>·</span>
                  <span className="muted">
                    {[b.size_category, b.material, b.symmetry, b.border_codes]
                      .filter(Boolean)
                      .join(" ")}
                  </span>
                  {(b.lock_symmetry || b.lock_border || b.lock_themes) && (
                    <Icon name="lock" size={12} style={{ color: "var(--text-muted)" }} />
                  )}
                </span>
                {check.compatible ? (
                  b.themes && (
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
                  )
                ) : (
                  <span className="incompatible-badge">{check.reason}</span>
                )}
              </button>
            ))}
            {filteredWithCompat.length === 0 && exactCodeExists && (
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
            size_category: napkinAttrs?.size_category || defaultSizeCategory,
            material: napkinAttrs?.material || defaultMaterial,
            symmetry: napkinAttrs?.symmetry || "",
            border_codes: napkinAttrs?.border_code || "",
            themes: napkinAttrs?.tags.join(", ") || "",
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
