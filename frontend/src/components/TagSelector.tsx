import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import type { TagItem } from "../types";
import Icon from "./Icon";

interface TagSelectorProps {
  selected: string[];
  onChange: (next: string[]) => void;
}

function foldHu(value: string): string {
  return value
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .trim();
}

export default function TagSelector({ selected, onChange }: TagSelectorProps) {
  const [allTags, setAllTags] = useState<TagItem[]>([]);
  const [quickTags, setQuickTags] = useState<TagItem[]>([]);
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let active = true;
    api
      .listTags()
      .then((res) => {
        if (!active) return;
        setAllTags(res.items);
        setQuickTags(res.quick_tags);
      })
      .catch(() => {
        // leave empty on transient errors
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const onOutsideClick = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", onOutsideClick);
    return () => document.removeEventListener("mousedown", onOutsideClick);
  }, []);

  const selectedKeys = useMemo(() => new Set(selected.map(foldHu)), [selected]);

  const filtered = useMemo(() => {
    const qKey = foldHu(query);
    return allTags
      .filter((t) => !selectedKeys.has(t.name))
      .filter((t) => !qKey || t.name.includes(qKey) || foldHu(t.display_name).includes(qKey))
      .slice(0, 30);
  }, [allTags, query, selectedKeys]);

  const exactMatchExists = useMemo(() => {
    const qKey = foldHu(query);
    if (!qKey) return true;
    return allTags.some((t) => foldHu(t.display_name) === qKey) || selectedKeys.has(qKey);
  }, [allTags, query, selectedKeys]);

  const toggleTag = (name: string) => {
    const key = foldHu(name);
    if (selectedKeys.has(key)) {
      onChange(selected.filter((t) => foldHu(t) !== key));
    } else {
      onChange([...selected, name]);
    }
  };

  const addCustomTag = async (raw: string) => {
    const cleaned = raw.trim();
    if (!cleaned) return;
    const display = cleaned.charAt(0).toUpperCase() + cleaned.slice(1);
    try {
      const created = await api.createTag(display);
      setAllTags((prev) =>
        prev.some((t) => t.id === created.id) ? prev : [created, ...prev],
      );
      if (!selectedKeys.has(foldHu(created.display_name))) {
        onChange([...selected, created.display_name]);
      }
    } catch {
      if (!selectedKeys.has(foldHu(display))) {
        onChange([...selected, display]);
      }
    }
    setQuery("");
    setOpen(false);
  };

  return (
    <div className="tag-picker" ref={containerRef}>
      {quickTags.length > 0 && (
        <div className="chip-group">
          {quickTags.map((tag) => {
            const active = selectedKeys.has(foldHu(tag.display_name));
            return (
              <button
                key={tag.id}
                type="button"
                className={`chip${active ? " active" : ""}`}
                onClick={() => toggleTag(tag.display_name)}
              >
                {tag.display_name}
              </button>
            );
          })}
        </div>
      )}

      {selected.length > 0 && (
        <div className="selected-tags">
          {selected.map((name) => (
            <span key={name} className="selected-tag">
              {name}
              <button
                type="button"
                aria-label={`${name} eltávolítása`}
                onClick={() => toggleTag(name)}
              >
                <Icon name="close" size={13} />
              </button>
            </span>
          ))}
        </div>
      )}

      <div style={{ position: "relative" }}>
        <div className="input-with-icon">
          <Icon name="search" size={16} />
          <input
            type="text"
            className="input"
            placeholder="Címke keresése vagy új hozzáadása..."
            value={query}
            onFocus={() => setOpen(true)}
            onChange={(e) => {
              setQuery(e.target.value);
              setOpen(true);
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter" && query.trim()) {
                e.preventDefault();
                if (filtered.length > 0 && foldHu(filtered[0].display_name) === foldHu(query)) {
                  toggleTag(filtered[0].display_name);
                  setQuery("");
                  setOpen(false);
                } else if (!exactMatchExists) {
                  void addCustomTag(query);
                } else if (filtered.length > 0) {
                  toggleTag(filtered[0].display_name);
                  setQuery("");
                  setOpen(false);
                }
              }
            }}
          />
        </div>

        {open && (
          <div className="tag-dropdown" role="listbox">
            {!exactMatchExists && query.trim() && (
              <button
                type="button"
                className="tag-option create"
                onClick={() => void addCustomTag(query)}
              >
                <span>+ Új címke hozzáadása: „{query.trim()}”</span>
              </button>
            )}
            {filtered.map((tag) => (
              <button
                key={tag.id}
                type="button"
                className="tag-option"
                onClick={() => {
                  toggleTag(tag.display_name);
                  setQuery("");
                  setOpen(false);
                }}
              >
                <span>{tag.display_name}</span>
                {tag.usage_count > 0 && <span className="muted tabular">{tag.usage_count}</span>}
              </button>
            ))}
            {filtered.length === 0 && exactMatchExists && (
              <div className="tag-option muted">Nincs további találat</div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
