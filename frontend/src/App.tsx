import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import BoxesView from "./components/BoxesView";
import CatalogView from "./components/CatalogView";
import ScanWorkspace from "./components/ScanWorkspace";
import type { AppTab, ScannerStatus } from "./types";

export default function App() {
  const [tab, setTab] = useState<AppTab>("scan");
  const [status, setStatus] = useState<ScannerStatus>({
    online: false,
    camera_open: false,
    calibrated: false,
    has_empty_mat_reference: false,
  });
  const [resetSignal, setResetSignal] = useState(0);
  const [catalogBoxFilter, setCatalogBoxFilter] = useState<string>("");

  const refreshStatus = useCallback(async () => {
    try {
      const next = await api.getScannerStatus();
      setStatus(next);
    } catch {
      setStatus({
        online: false,
        camera_open: false,
        calibrated: false,
        has_empty_mat_reference: false,
      });
    }
  }, []);

  useEffect(() => {
    void refreshStatus();
    const timer = window.setInterval(() => void refreshStatus(), 6000);
    return () => window.clearInterval(timer);
  }, [refreshStatus]);

  const openBoxInCatalog = useCallback((boxCode: string) => {
    setCatalogBoxFilter(boxCode);
    setTab("catalog");
  }, []);

  return (
    <div className="app-shell">
      <header className="topbar">
        <nav className="topbar-tabs" aria-label="Főmenü">
          <button
            type="button"
            className={`tab-btn${tab === "scan" ? " active" : ""}`}
            onClick={() => setTab("scan")}
          >
            Szkennelés
          </button>
          <button
            type="button"
            className={`tab-btn${tab === "catalog" ? " active" : ""}`}
            onClick={() => setTab("catalog")}
          >
            Katalógus
          </button>
          <button
            type="button"
            className={`tab-btn${tab === "boxes" ? " active" : ""}`}
            onClick={() => setTab("boxes")}
          >
            Dobozok
          </button>
        </nav>

        <div className="topbar-right">
          {tab === "scan" && (
            <button
              type="button"
              className="btn btn-sm btn-ghost"
              onClick={() => setResetSignal((n) => n + 1)}
            >
              Újrakalibrálás
            </button>
          )}
          <span className="status-pill" title={status.online ? "Kamera ügynök online" : "Kamera ügynök offline"}>
            <span className={`status-dot ${status.online ? "online" : "offline"}`} />
            {status.online
              ? status.camera_open
                ? "Kamera kész"
                : "Agent online"
              : "Kamera offline"}
          </span>
        </div>
      </header>

      {tab === "scan" && (
        <ScanWorkspace
          status={status}
          onRefreshStatus={refreshStatus}
          resetSignal={resetSignal}
        />
      )}
      {tab === "catalog" && (
        <CatalogView
          initialBoxFilter={catalogBoxFilter}
          onClearInitialBoxFilter={() => setCatalogBoxFilter("")}
        />
      )}
      {tab === "boxes" && <BoxesView onOpenBox={openBoxInCatalog} />}
    </div>
  );
}
