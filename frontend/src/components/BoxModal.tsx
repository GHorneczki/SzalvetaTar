import { useEffect, useState } from "react";
import { api } from "../api";
import {
  BORDER_CODES,
  MATERIALS,
  normalizeBorderCodeHu,
  SHELF_SIDES,
  SIZE_CATEGORIES,
  SYMMETRY_PATTERNS,
} from "../types";
import type { BoxItem, DetectedBoxContents } from "../types";
import Icon from "./Icon";
import TagSelector from "./TagSelector";

function parseList(raw: string | undefined): string[] {
  if (!raw) return [];
  return raw
    .split(/[,;|]+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

function toggleValue(list: string[], value: string): string[] {
  return list.includes(value) ? list.filter((v) => v !== value) : [...list, value];
}

interface BoxModalProps {
  mode: "create" | "edit";
  initialBox?: Partial<BoxItem> & { code?: string };
  onClose: () => void;
  onSaved: (box: BoxItem) => void;
}

export default function BoxModal({ mode, initialBox, onClose, onSaved }: BoxModalProps) {
  const [code, setCode] = useState(initialBox?.code ?? "");
  const [sizeCategory, setSizeCategory] = useState(initialBox?.size_category || "18");
  const [material, setMaterial] = useState((initialBox?.material || "T").toUpperCase());
  const [symmetries, setSymmetries] = useState<string[]>(() => parseList(initialBox?.symmetry));
  const [borderCodes, setBorderCodes] = useState<string[]>(() =>
    parseList(initialBox?.border_codes).map(normalizeBorderCodeHu).filter(Boolean),
  );
  const [themes, setThemes] = useState<string[]>(() => parseList(initialBox?.themes));
  const [lockSymmetry, setLockSymmetry] = useState<boolean>(Boolean(initialBox?.lock_symmetry));
  const [lockBorder, setLockBorder] = useState<boolean>(Boolean(initialBox?.lock_border));
  const [lockThemes, setLockThemes] = useState<boolean>(Boolean(initialBox?.lock_themes));
  const [shelfSide, setShelfSide] = useState(initialBox?.shelf_side ?? "");
  const [shelfRow, setShelfRow] = useState(
    initialBox?.shelf_row !== null && initialBox?.shelf_row !== undefined
      ? String(initialBox.shelf_row)
      : "",
  );
  const [shelfDepth, setShelfDepth] = useState(initialBox?.shelf_depth ?? "");
  const [notes, setNotes] = useState(initialBox?.notes ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [detected, setDetected] = useState<DetectedBoxContents | null>(null);
  const [detectedCount, setDetectedCount] = useState(0);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose]);

  useEffect(() => {
    if (mode !== "edit" || !initialBox?.code) return;
    let active = true;
    api
      .getBoxSummary(initialBox.code)
      .then((res) => {
        if (!active) return;
        setDetectedCount(res.napkin_count);
        setDetected(res.detected_contents ?? null);
      })
      .catch(() => {
        // ignore transient errors
      });
    return () => {
      active = false;
    };
  }, [mode, initialBox?.code]);

  const applyDetectedContents = () => {
    if (!detected) return;
    if (detected.size_categories.length > 0) setSizeCategory(detected.size_categories[0]);
    if (detected.materials.length > 0) setMaterial(detected.materials[0].toUpperCase());
    if (detected.symmetries.length > 0) setSymmetries(detected.symmetries);
    if (detected.border_codes.length > 0) {
      setBorderCodes(detected.border_codes.map(normalizeBorderCodeHu).filter(Boolean));
    }
    if (detected.tags.length > 0) setThemes(detected.tags);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleanedCode = code.trim();
    if (!cleanedCode) {
      setError("A dobozkód megadása kötelező.");
      return;
    }
    setBusy(true);
    setError("");
    const parsedRow = shelfRow.trim() ? Number.parseInt(shelfRow.trim(), 10) : null;
    const payload: Partial<BoxItem> & { code: string } = {
      code: cleanedCode,
      size_category: sizeCategory,
      material,
      symmetry: symmetries.join(", "),
      border_codes: borderCodes.join(", "),
      themes: themes.join(", "),
      lock_symmetry: lockSymmetry,
      lock_border: lockBorder,
      lock_themes: lockThemes,
      shelf_side: shelfSide,
      shelf_row: Number.isNaN(parsedRow as number) ? null : parsedRow,
      shelf_depth: shelfDepth.trim(),
      notes: notes.trim(),
    };
    try {
      const saved =
        mode === "create"
          ? await api.createBox(payload)
          : await api.updateBox(initialBox?.code || cleanedCode, payload);
      onSaved(saved);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Mentési hiba.");
      setBusy(false);
    }
  };

  const detectedLineParts = detected
    ? [
        detected.size_categories.length > 0 ? `Méret: ${detected.size_categories.join(", ")}` : "",
        detected.materials.length > 0 ? `Anyag: ${detected.materials.join(", ")}` : "",
        detected.symmetries.length > 0 ? `Mátrix: ${detected.symmetries.join(", ")}` : "",
        detected.border_codes.length > 0 ? `Szél: ${detected.border_codes.join(", ")}` : "",
        detected.tags.length > 0 ? `Címkék: ${detected.tags.slice(0, 5).join(", ")}` : "",
      ].filter(Boolean)
    : [];

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="modal-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="box-modal-title"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-header">
          <h2 id="box-modal-title" className="modal-title">
            <Icon name="inventory_2" size={20} style={{ color: "var(--primary)" }} />
            {mode === "create" ? "Új doboz létrehozása" : `Doboz szerkesztése: #${initialBox?.code}`}
          </h2>
          <button type="button" className="icon-btn" aria-label="Bezárás" onClick={onClose}>
            <Icon name="close" size={20} />
          </button>
        </div>

        <form onSubmit={(e) => void handleSubmit(e)} style={{ display: "contents" }}>
          <div className="modal-body">
            {error && <div className="error-line">{error}</div>}

            {mode === "edit" && detected && detectedCount > 0 && detectedLineParts.length > 0 && (
              <div className="detected-contents-banner">
                <div className="detected-contents-text">
                  <span className="detected-contents-title">
                    Dobozban található ({detectedCount} db):
                  </span>
                  <span className="muted" style={{ fontSize: 12 }}>
                    {detectedLineParts.join(" · ")}
                  </span>
                </div>
                <button
                  type="button"
                  className="btn btn-sm btn-tonal"
                  onClick={applyDetectedContents}
                >
                  <Icon name="auto_awesome" size={15} />
                  Kitöltés a doboz tartalmából
                </button>
              </div>
            )}

            <div className="field">
              <label className="field-label" htmlFor="box-code-input">
                Dobozkód (egyedi azonosító)
              </label>
              <input
                id="box-code-input"
                className="input tabular"
                placeholder="pl. 126"
                value={code}
                disabled={mode === "edit"}
                autoFocus={mode === "create"}
                onChange={(e) => setCode(e.target.value)}
              />
            </div>

            <div className="field">
              <span className="field-label">Méret</span>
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

            <div className="field">
              <div className="field-row">
                <span className="field-label">Mátrix</span>
                <button
                  type="button"
                  className={`lock-toggle-btn${lockSymmetry ? " active" : ""}`}
                  title={
                    lockSymmetry
                      ? "Zárolva: csak a kijelölt mátrixú szalvéták tehetők bele"
                      : "Nincs zárolva: kattints a mátrix zárolásához"
                  }
                  aria-label="Mátrix zárolása"
                  aria-pressed={lockSymmetry}
                  onClick={() => setLockSymmetry((v) => !v)}
                >
                  <Icon name={lockSymmetry ? "lock" : "lock_open"} size={15} />
                </button>
              </div>
              <div className="chip-group">
                {SYMMETRY_PATTERNS.map((pat) => (
                  <button
                    key={pat}
                    type="button"
                    className={`chip${symmetries.includes(pat) ? " active" : ""}`}
                    onClick={() => setSymmetries((prev) => toggleValue(prev, pat))}
                  >
                    {pat}
                  </button>
                ))}
              </div>
            </div>

            <div className="field">
              <div className="field-row">
                <span className="field-label">Szél / sarok</span>
                <button
                  type="button"
                  className={`lock-toggle-btn${lockBorder ? " active" : ""}`}
                  title={
                    lockBorder
                      ? "Zárolva: csak a kijelölt szél/sarok kódú szalvéták tehetők bele"
                      : "Nincs zárolva: kattints a szél/sarok zárolásához"
                  }
                  aria-label="Szél / sarok zárolása"
                  aria-pressed={lockBorder}
                  onClick={() => setLockBorder((v) => !v)}
                >
                  <Icon name={lockBorder ? "lock" : "lock_open"} size={15} />
                </button>
              </div>
              <div className="chip-group">
                {BORDER_CODES.map((bc) => (
                  <button
                    key={bc}
                    type="button"
                    className={`chip${borderCodes.includes(bc) ? " active" : ""}`}
                    onClick={() => setBorderCodes((prev) => toggleValue(prev, bc))}
                  >
                    {bc}
                  </button>
                ))}
              </div>
            </div>

            <div className="field">
              <div className="field-row">
                <span className="field-label">Témák (címkék)</span>
                <button
                  type="button"
                  className={`lock-toggle-btn${lockThemes ? " active" : ""}`}
                  title={
                    lockThemes
                      ? "Zárolva: csak legalább egy egyező témájú szalvéta tehető bele"
                      : "Nincs zárolva: kattints a témák zárolásához"
                  }
                  aria-label="Témák zárolása"
                  aria-pressed={lockThemes}
                  onClick={() => setLockThemes((v) => !v)}
                >
                  <Icon name={lockThemes ? "lock" : "lock_open"} size={15} />
                </button>
              </div>
              <TagSelector selected={themes} onChange={setThemes} />
            </div>

            <div className="field">
              <span className="field-label">Polc helye (opcionális)</span>
              <div className="chip-group">
                <button
                  type="button"
                  className={`chip${shelfSide === "" ? " active" : ""}`}
                  onClick={() => setShelfSide("")}
                >
                  Nincs megadva
                </button>
                {SHELF_SIDES.map((side) => (
                  <button
                    key={side}
                    type="button"
                    className={`chip${shelfSide === side ? " active" : ""}`}
                    onClick={() => setShelfSide(side)}
                  >
                    {side}
                  </button>
                ))}
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "100px 1fr", gap: 8 }}>
                <input
                  className="input tabular"
                  placeholder="Sor (pl. 3)"
                  value={shelfRow}
                  onChange={(e) => setShelfRow(e.target.value)}
                />
                <input
                  className="input"
                  placeholder="Mélység / hely (pl. elöl)"
                  value={shelfDepth}
                  onChange={(e) => setShelfDepth(e.target.value)}
                />
              </div>
            </div>

            <div className="field">
              <label className="field-label" htmlFor="box-notes-input">
                Megjegyzés (opcionális)
              </label>
              <input
                id="box-notes-input"
                className="input"
                placeholder="Megjegyzés..."
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
              />
            </div>
          </div>

          <div className="modal-footer">
            <button type="button" className="btn btn-ghost" disabled={busy} onClick={onClose}>
              Mégse
            </button>
            <button type="submit" className="btn btn-primary" disabled={busy}>
              <Icon name="check" size={16} />
              {busy ? "Mentés..." : mode === "create" ? "Doboz létrehozása" : "Mentés"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
