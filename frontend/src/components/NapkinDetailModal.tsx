import { useEffect, useState } from "react";
import { api } from "../api";
import {
  borderCodeFromFlags,
  borderFlagsFromCode,
  MATERIALS,
  SIZE_CATEGORIES,
  SYMMETRY_PATTERNS,
} from "../types";
import type { BoxItem, NapkinItem, QuadNorm, TagSuggestion } from "../types";
import MatCropCanvas from "./MatCropCanvas";
import TagSelector from "./TagSelector";

function foldHu(value: string): string {
  return value
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .trim();
}

interface NapkinDetailModalProps {
  napkinId: number;
  onClose: () => void;
  onSaved: (updated: NapkinItem) => void;
  onDeleted: (id: number) => void;
}

export default function NapkinDetailModal({
  napkinId,
  onClose,
  onSaved,
  onDeleted,
}: NapkinDetailModalProps) {
  const [item, setItem] = useState<NapkinItem | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [viewMode, setViewMode] = useState<"cropped" | "mat">("cropped");
  const [cacheBust, setCacheBust] = useState(Date.now());

  const [name, setName] = useState("");
  const [notes, setNotes] = useState("");
  const [sizeCategory, setSizeCategory] = useState("18");
  const [foldedW, setFoldedW] = useState("");
  const [foldedH, setFoldedH] = useState("");
  const [material, setMaterial] = useState("T");
  const [symmetry, setSymmetry] = useState("");
  const [hasEdge, setHasEdge] = useState(false);
  const [hasCorner, setHasCorner] = useState(false);
  const [hasCenter, setHasCenter] = useState(false);
  const [tags, setTags] = useState<string[]>([]);
  const [suggestedTags, setSuggestedTags] = useState<TagSuggestion[]>([]);
  const [autoSelectedTagKeys, setAutoSelectedTagKeys] = useState<Set<string>>(new Set());
  const [boxCode, setBoxCode] = useState<string | null>(null);
  const [boxEventNote, setBoxEventNote] = useState("");
  const [quad, setQuad] = useState<QuadNorm | null>(null);
  const [rotationDeg, setRotationDeg] = useState(0);
  const [boxSuggestions, setBoxSuggestions] = useState<BoxItem[]>([]);

  const isShaped = sizeCategory === "figurás";
  const borderCode = isShaped ? "" : borderCodeFromFlags(hasEdge, hasCorner, hasCenter);

  useEffect(() => {
    let active = true;
    api
      .getNapkin(napkinId)
      .then((data) => {
        if (!active) return;
        setItem(data);
        setName(data.name);
        setNotes(data.notes);
        setSizeCategory(data.size_category);
        setFoldedW((data.width_mm / 10).toFixed(1));
        setFoldedH((data.height_mm / 10).toFixed(1));
        setMaterial(data.material);
        setSymmetry(data.symmetry);
        const flags = borderFlagsFromCode(data.border_code);
        setHasEdge(flags.hasEdge);
        setHasCorner(flags.hasCorner);
        setHasCenter(flags.hasCenter);
        setTags(data.tag_names);
        setBoxCode(data.box_code);
        setQuad(data.quad_norm);
        setRotationDeg(data.rotation_deg);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Betöltési hiba.");
      });
    return () => {
      active = false;
    };
  }, [napkinId]);

  useEffect(() => {
    if (!item) return;
    let active = true;
    api
      .suggestBoxes({
        size_category: sizeCategory,
        material,
        symmetry: isShaped ? "" : symmetry,
        border_code: borderCode,
        tags,
      })
      .then((res) => {
        if (active) setBoxSuggestions(res.items);
      })
      .catch(() => {
        if (active) setBoxSuggestions([]);
      });
    return () => {
      active = false;
    };
  }, [item, sizeCategory, material, symmetry, borderCode, isShaped, tags]);

  const handleSave = async () => {
    if (!item) return;
    setBusy(true);
    setError("");
    try {
      const updated = await api.updateNapkin(item.id, {
        name: name.trim(),
        notes: notes.trim(),
        width_mm: Math.max(1, parseFloat(foldedW.replace(",", ".")) * 10 || item.width_mm),
        height_mm: Math.max(1, parseFloat(foldedH.replace(",", ".")) * 10 || item.height_mm),
        size_category: sizeCategory,
        material,
        symmetry: isShaped ? "" : symmetry,
        border_code: borderCode,
        box_code: boxCode && boxCode.trim() ? boxCode.trim() : null,
        box_event_note: boxEventNote.trim(),
        tags,
        auto_tags: tags.filter((t) => autoSelectedTagKeys.has(foldHu(t))),
      });
      setItem(updated);
      setBoxEventNote("");
      onSaved(updated);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Mentési hiba.");
    } finally {
      setBusy(false);
    }
  };

  const handleRecrop = async (nextQuad: QuadNorm, nextRot: number) => {
    if (!item) return;
    setBusy(true);
    setError("");
    try {
      const updated = await api.recropNapkin(item.id, nextQuad, nextRot);
      setItem(updated);
      setQuad(updated.quad_norm);
      setRotationDeg(updated.rotation_deg);
      setFoldedW((updated.width_mm / 10).toFixed(1));
      setFoldedH((updated.height_mm / 10).toFixed(1));
      setSizeCategory(updated.size_category);
      setCacheBust(Date.now());
      onSaved(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Újravágási hiba.");
    } finally {
      setBusy(false);
    }
  };

  const handleSuggest = async () => {
    if (!item) return;
    setBusy(true);
    setError("");
    try {
      const res = await api.classifyNapkin(item.id, false);
      const cls = res.classification;
      setSuggestedTags(cls.suggested_tags);
      if (!isShaped && !symmetry && cls.symmetry) {
        setSymmetry(cls.symmetry);
        setHasEdge(cls.has_edge);
        setHasCorner(cls.has_corner);
        setHasCenter(cls.has_center);
      }
      const existingKeys = new Set(tags.map(foldHu));
      const newTags = cls.suggested_tags
        .filter((s) => s.confidence >= 0.72)
        .map((s) => s.name)
        .filter((n) => !existingKeys.has(foldHu(n)));
      if (newTags.length > 0) {
        setTags([...tags, ...newTags]);
        setAutoSelectedTagKeys((prev) => {
          const next = new Set(prev);
          newTags.forEach((n) => next.add(foldHu(n)));
          return next;
        });
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Nem sikerült javaslatot készíteni.");
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async () => {
    if (!item) return;
    if (!window.confirm("Biztosan törlöd ezt a szalvétát?")) return;
    setBusy(true);
    try {
      await api.deleteNapkin(item.id);
      onDeleted(item.id);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Törlési hiba.");
      setBusy(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-panel" onClick={(e) => e.stopPropagation()}>
        <section className="stage-pane">
          <div className="stage-canvas-wrap">
            {item &&
              (viewMode === "mat" && item.mat_path && quad ? (
                <MatCropCanvas
                  matUrl={`/api/media/${item.mat_path}?t=${cacheBust}`}
                  quad={quad}
                  rotationDeg={rotationDeg}
                  disabled={busy}
                  onChange={setQuad}
                  onCommit={(q) => void handleRecrop(q, rotationDeg)}
                />
              ) : (
                <img
                  className="stage-media"
                  src={`/api/media/${item.cropped_path}?t=${cacheBust}`}
                  alt={item.name || "Szalvéta"}
                />
              ))}
          </div>
          {item && (
            <div className="stage-bar">
              <div className="stage-bar-group">
                {item.mat_path && quad && (
                  <>
                    <button
                      type="button"
                      className="btn-dark"
                      disabled={busy}
                      onClick={() => void handleRecrop(quad, (rotationDeg + 270) % 360)}
                    >
                      ↺ 90°
                    </button>
                    <button
                      type="button"
                      className="btn-dark"
                      disabled={busy}
                      onClick={() => void handleRecrop(quad, (rotationDeg + 90) % 360)}
                    >
                      ↻ 90°
                    </button>
                  </>
                )}
                <a
                  className="btn-dark"
                  href={`/api/media/${item.cropped_path}`}
                  download={`szalveta_${item.id}.jpg`}
                  style={{ textDecoration: "none" }}
                >
                  Letöltés
                </a>
              </div>
              {item.mat_path && (
                <div className="stage-bar-group">
                  <button
                    type="button"
                    className={`btn-dark${viewMode === "cropped" ? " active" : ""}`}
                    onClick={() => setViewMode("cropped")}
                  >
                    Kivágva
                  </button>
                  <button
                    type="button"
                    className={`btn-dark${viewMode === "mat" ? " active" : ""}`}
                    onClick={() => setViewMode("mat")}
                  >
                    Újravágás
                  </button>
                </div>
              )}
            </div>
          )}
        </section>

        <aside className="side-pane">
          <div className="side-scroll">
            <div className="field-row">
              <span className="muted tabular">#{napkinId}</span>
              <div className="chip-group">
                {item && (
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={busy}
                    onClick={() => void handleSuggest()}
                  >
                    Automatikus javaslat
                  </button>
                )}
                <button type="button" className="btn btn-sm btn-ghost" onClick={onClose}>
                  Bezárás
                </button>
              </div>
            </div>
            {error && <div className="error-line">{error}</div>}
            {!item ? (
              <span className="muted">Betöltés...</span>
            ) : (
              <>
                <div className="field">
                  <span className="field-label">Név / megjegyzés</span>
                  <input className="input" value={name} onChange={(e) => setName(e.target.value)} />
                  <input
                    className="input"
                    placeholder="Megjegyzés"
                    value={notes}
                    onChange={(e) => setNotes(e.target.value)}
                  />
                </div>

                <div className="field">
                  <span className="field-label">Méret (összehajtva)</span>
                  <div className="size-dims-row">
                    <input
                      className="input tabular"
                      value={foldedW}
                      onChange={(e) => setFoldedW(e.target.value)}
                    />
                    <span className="muted">×</span>
                    <input
                      className="input tabular"
                      value={foldedH}
                      onChange={(e) => setFoldedH(e.target.value)}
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
                        {m.code} · {m.label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="field">
                  <div className="field-row">
                    <span className="field-label">Mátrix</span>
                    {!isShaped && <span className="code-badge">{borderCode}</span>}
                  </div>
                  {isShaped ? (
                    <span className="muted">Figurás szalvétánál nincs mátrix.</span>
                  ) : (
                    <>
                      <div className="chip-group">
                        {SYMMETRY_PATTERNS.map((pat) => (
                          <button
                            key={pat}
                            type="button"
                            className={`chip${symmetry === pat ? " active" : ""}`}
                            onClick={() => {
                              setSymmetry(pat);
                              if (pat === "egyszínű") {
                                setHasEdge(false);
                                setHasCorner(false);
                                setHasCenter(false);
                              }
                            }}
                          >
                            {pat}
                          </button>
                        ))}
                      </div>
                      <div className="checkbox-row">
                        <label className="checkbox-label">
                          <input
                            type="checkbox"
                            checked={hasEdge}
                            onChange={(e) => setHasEdge(e.target.checked)}
                          />
                          Van széle
                        </label>
                        <label className="checkbox-label">
                          <input
                            type="checkbox"
                            checked={hasCorner}
                            onChange={(e) => setHasCorner(e.target.checked)}
                          />
                          Van sarka
                        </label>
                        <label className="checkbox-label">
                          <input
                            type="checkbox"
                            checked={hasCenter}
                            onChange={(e) => setHasCenter(e.target.checked)}
                          />
                          Teljes
                        </label>
                      </div>
                    </>
                  )}
                </div>

                <div className="field">
                  <span className="field-label">Címkék</span>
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

                <div className="field">
                  <div className="field-row">
                    <span className="field-label">Doboz / Állapot</span>
                    <button
                      type="button"
                      className={`chip${!boxCode ? " active" : ""}`}
                      style={{ height: 22, fontSize: 11 }}
                      onClick={() => setBoxCode(null)}
                    >
                      Kivétel a dobozból
                    </button>
                  </div>
                  <input
                    className="input tabular"
                    placeholder="Dobozkód (üres = kivéve)"
                    value={boxCode ?? ""}
                    onChange={(e) => setBoxCode(e.target.value || null)}
                  />
                  {boxSuggestions.length > 0 && (
                    <div className="chip-group">
                      {boxSuggestions.slice(0, 4).map((b) => (
                        <button
                          key={b.code}
                          type="button"
                          className={`chip${boxCode === b.code ? " active" : ""}`}
                          onClick={() => setBoxCode(b.code)}
                        >
                          {b.code}
                        </button>
                      ))}
                    </div>
                  )}
                  <input
                    className="input"
                    placeholder="Áthelyezés megjegyzése (opcionális)"
                    value={boxEventNote}
                    onChange={(e) => setBoxEventNote(e.target.value)}
                  />
                </div>

                {item.box_events && item.box_events.length > 0 && (
                  <div className="field">
                    <span className="field-label">Doboz előzmények</span>
                    <div className="events-list">
                      {item.box_events.map((ev) => (
                        <div key={ev.id} className="event-item">
                          <span className="tabular">{ev.created_at.slice(0, 16)}</span>
                          {" · "}
                          {ev.event_type === "removed"
                            ? `Kivéve (${ev.from_box ?? "-"})`
                            : ev.event_type === "moved"
                              ? `${ev.from_box ?? "-"} → ${ev.to_box ?? "-"}`
                              : `Berakva (${ev.to_box ?? "-"})`}
                          {ev.note ? ` · ${ev.note}` : ""}
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </>
            )}
          </div>
          <div className="side-footer">
            <button type="button" className="btn btn-danger" disabled={busy} onClick={() => void handleDelete()}>
              Törlés
            </button>
            <button
              type="button"
              className="btn btn-primary"
              style={{ flex: 1 }}
              disabled={busy || !item}
              onClick={() => void handleSave()}
            >
              {busy ? "Mentés..." : "Mentés"}
            </button>
          </div>
        </aside>
      </div>
    </div>
  );
}
