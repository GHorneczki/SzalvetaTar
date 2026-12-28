import { useEffect } from "react";
import Icon from "./Icon";

interface ConfirmModalProps {
  title: string;
  message: string;
  previewImageUrl?: string;
  previewCaption?: string;
  confirmLabel?: string;
  cancelLabel?: string;
  danger?: boolean;
  busy?: boolean;
  onCancel: () => void;
  onConfirm: () => void;
}

export default function ConfirmModal({
  title,
  message,
  previewImageUrl,
  previewCaption,
  confirmLabel = "Megerősítés",
  cancelLabel = "Mégse",
  danger = true,
  busy = false,
  onCancel,
  onConfirm,
}: ConfirmModalProps) {
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !busy) onCancel();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [busy, onCancel]);

  return (
    <div
      className="modal-backdrop"
      style={{ zIndex: 80 }}
      onClick={() => {
        if (!busy) onCancel();
      }}
    >
      <div
        className="confirm-dialog"
        role="alertdialog"
        aria-modal="true"
        aria-labelledby="confirm-modal-title"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="confirm-body">
          <div className="confirm-head">
            <div className="confirm-icon-wrap">
              <Icon name={danger ? "delete" : "warning"} size={20} />
            </div>
            <div className="confirm-text">
              <h3 id="confirm-modal-title" className="confirm-title">
                {title}
              </h3>
              <p className="confirm-message">{message}</p>
            </div>
          </div>

          {previewImageUrl && (
            <div className="confirm-preview">
              <img
                className="confirm-preview-img"
                src={previewImageUrl}
                alt={previewCaption || title}
              />
              {previewCaption && (
                <span className="confirm-preview-caption">{previewCaption}</span>
              )}
            </div>
          )}
        </div>

        <div className="modal-footer">
          <button type="button" className="btn btn-ghost" disabled={busy} onClick={onCancel}>
            {cancelLabel}
          </button>
          <button
            type="button"
            className={`btn${danger ? " btn-danger-solid" : " btn-primary"}`}
            disabled={busy}
            onClick={onConfirm}
          >
            <Icon name={danger ? "delete" : "check"} size={16} />
            {busy ? "Folyamatban..." : confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
}
