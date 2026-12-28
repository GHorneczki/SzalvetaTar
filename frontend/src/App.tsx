import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import BoxesView from "./components/BoxesView";
import CatalogView from "./components/CatalogView";
import Icon from "./components/Icon";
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
            <Icon name="photo_camera" size={18} />
            Szkennelés
          </button>
          <button
            type="button"
            className={`tab-btn${tab === "catalog" ? " active" : ""}`}
            onClick={() => setTab("catalog")}
          >
            <Icon name="image" size={18} />
            Katalógus
          </button>
          <button
            type="button"
            className={`tab-btn${tab === "boxes" ? " active" : ""}`}
            onClick={() => setTab("boxes")}
          >
            <Icon name="inventory_2" size={18} />
            Dobozok
          </button>
        </nav>

        <div className="topbar-right">
          {status.online && status.camera_open ? (
            <span className="status-badge ok" title="A kamera készen áll">
              <Icon name="videocam" size={15} />
              Kamera kész
            </span>
          ) : (
            <span className="status-badge" title="A kamera jelenleg nem elérhető">
              <Icon name="videocam_off" size={15} />
              Nem elérhető
            </span>
          )}
        </div>
      </header>

      <ScanWorkspace
        isActive={tab === "scan"}
        status={status}
        onRefreshStatus={refreshStatus}
      />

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
