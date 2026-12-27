import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import type { BoxItem } from "../types";

interface BoxesViewProps {
  onOpenBox: (boxCode: string) => void;
}

export default function BoxesView({ onOpenBox }: BoxesViewProps) {
  const [boxes, setBoxes] = useState<BoxItem[]>([]);
  const [q, setQ] = useState("");
  const [shelfSide, setShelfSide] = useState("");
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const [editing, setEditing] = useState<Partial<BoxItem> & { code: string } | null>(null);

  const load = useCallback(async () => {
    const res = await api.listBoxes({ q, shelf_side: shelfSide });
    setBoxes(res.items);
  }, [q, shelfSide]);

  useEffect(() => {
    const t = window.setTimeout(() => void load(), 150);
    return () => window.clearTimeout(t);
  }, [load]);

  const handleImportExcel = async (file: File) => {
    setBusy(true);
    setError("");
    setMessage("");
    try {
      const res = await api.importBoxesExcel(file);
      setMessage(`Importálva: ${res.boxes_imported} doboz, ${res.tags_imported} címke.`);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Excel import hiba.");
    } finally {
      setBusy(false);
    }
  };

  const handleSaveBox = async () => {
    if (!editing || !editing.code.trim()) return;
    setBusy(true);
    setError("");
    try {
      await api.upsertBox(editing);
      setEditing(null);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Mentési hiba.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <main className="page-scroll">
      <div className="toolbar">
        <input
          className="input"
          style={{ maxWidth: 240 }}
          placeholder="Doboz keresése (kód, téma, méret)..."
          value={q}
          onChange={(e) => setQ(e.target.value)}
        />
        <div className="chip-group">
          {["", "Bal oldali polc", "Jobb oldali polc"].map((side) => (
            <button
              key={side || "all"}
              type="button"
              className={`chip${shelfSide === side ? " active" : ""}`}
              onClick={() => setShelfSide(side)}
            >
              {side || "Minden polc"}
            </button>
          ))}
        </div>
        <div style={{ flex: 1 }} />
        <span className="muted tabular">{boxes.length} doboz</span>
        <button
          type="button"
          className="btn btn-sm"
          onClick={() =>
            setEditing({
              code: "",
              shelf_side: "Jobb oldali polc",
              shelf_row: 1,
              shelf_depth: "",
              size_category: "18",
              material: "T",
              symmetry: "",
              border_codes: "",
              themes: "",
            })
          }
        >
          + Új doboz
        </button>
        <label className="btn btn-sm" style={{ cursor: busy ? "not-allowed" : "pointer" }}>
          Excel importálás
          <input
            type="file"
            accept=".xlsx"
            hidden
            disabled={busy}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleImportExcel(f);
              e.target.value = "";
            }}
          />
        </label>
      </div>

      {error && <div className="error-line">{error}</div>}
      {message && (
        <div className="muted" style={{ color: "var(--ok)", fontWeight: 500 }}>
          {message}
        </div>
      )}

      {editing && (
        <div className="toolbar" style={{ flexWrap: "wrap", gap: 8 }}>
          <input
            className="input tabular"
            style={{ width: 80 }}
            placeholder="Kód"
            value={editing.code}
            onChange={(e) => setEditing({ ...editing, code: e.target.value })}
          />
          <input
            className="input"
            style={{ width: 90 }}
            placeholder="Méret"
            value={editing.size_category ?? ""}
            onChange={(e) => setEditing({ ...editing, size_category: e.target.value })}
          />
          <input
            className="input"
            style={{ width: 58 }}
            placeholder="T/N/R"
            value={editing.material ?? ""}
            onChange={(e) => setEditing({ ...editing, material: e.target.value })}
          />
          <input
            className="input"
            style={{ width: 120 }}
            placeholder="Mátrix"
            value={editing.symmetry ?? ""}
            onChange={(e) => setEditing({ ...editing, symmetry: e.target.value })}
          />
          <input
            className="input"
            style={{ width: 120 }}
            placeholder="Szél/sarok"
            value={editing.border_codes ?? ""}
            onChange={(e) => setEditing({ ...editing, border_codes: e.target.value })}
          />
          <input
            className="input"
            style={{ minWidth: 160, flex: 1 }}
            placeholder="Témák"
            value={editing.themes ?? ""}
            onChange={(e) => setEditing({ ...editing, themes: e.target.value })}
          />
          <button type="button" className="btn btn-sm btn-primary" disabled={busy} onClick={() => void handleSaveBox()}>
            Mentés
          </button>
          <button type="button" className="btn btn-sm" onClick={() => setEditing(null)}>
            Mégse
          </button>
        </div>
      )}

      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Kód</th>
              <th>Polc</th>
              <th>Méret / Anyag</th>
              <th>Mátrix / Szél</th>
              <th>Témák</th>
              <th>Szkennelt / Excel</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {boxes.map((b) => (
              <tr key={b.code}>
                <td className="tabular" style={{ fontWeight: 600 }}>
                  {b.code}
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
                  {[b.symmetry, b.border_codes].filter(Boolean).join(" · ") || "—"}
                </td>
                <td style={{ maxWidth: 280 }}>{b.themes || (b.is_empty ? "üres" : "—")}</td>
                <td className="tabular">
                  {b.scanned_count} / {b.legacy_count}
                </td>
                <td style={{ whiteSpace: "nowrap" }}>
                  <button
                    type="button"
                    className="btn btn-sm btn-ghost"
                    onClick={() => onOpenBox(b.code)}
                  >
                    Megnyitás
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm btn-ghost"
                    onClick={() => setEditing(b)}
                  >
                    Szerkesztés
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </main>
  );
}
