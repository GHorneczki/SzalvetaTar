import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import BoxesView from "./components/BoxesView";
import CatalogView from "./components/CatalogView";
import Icon from "./components/Icon";
import ScanWorkspace from "./components/ScanWorkspace";
import type { AppTab, ScannerStatus } from "./types";

function parseInitialRoute(): {
  tab: AppTab;
  napkinId: number | null;
  boxCode: string;
} {
  try {
    const params = new URLSearchParams(window.location.search);
    const rawNapkin = params.get("napkin");
    const parsedNapkin = rawNapkin ? Number.parseInt(rawNapkin, 10) : NaN;
    const napkinId = Number.isFinite(parsedNapkin) && parsedNapkin > 0 ? parsedNapkin : null;
    const boxCode = params.get("box")?.trim() || "";
    const tabParam = params.get("tab");
    if (tabParam === "catalog" || napkinId !== null) {
      return { tab: "catalog", napkinId, boxCode: "" };
    }
    if (tabParam === "boxes" || boxCode) {
      return { tab: "boxes", napkinId: null, boxCode };
    }
  } catch {
    // ignore invalid query strings
  }
  return { tab: "scan", napkinId: null, boxCode: "" };
}

export default function App() {
  const [initialRoute] = useState(parseInitialRoute);
  const [tab, setTab] = useState<AppTab>(initialRoute.tab);
  const [status, setStatus] = useState<ScannerStatus>({
    online: false,
    camera_open: false,
    calibrated: false,
    has_empty_mat_reference: false,
  });
  const [catalogBoxFilter, setCatalogBoxFilter] = useState<string>("");
  const [initialNapkinId, setInitialNapkinId] = useState<number | null>(initialRoute.napkinId);
  const [initialSummaryBoxCode, setInitialSummaryBoxCode] = useState<string>(initialRoute.boxCode);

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
    if (tab !== "scan") return;
    void refreshStatus();
    const timer = window.setInterval(() => {
      if (!document.hidden) void refreshStatus();
    }, 6000);
    return () => window.clearInterval(timer);
  }, [tab, refreshStatus]);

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
            title="Szkennelés"
            aria-label="Szkennelés"
            onClick={() => setTab("scan")}
          >
            <Icon name="photo_camera" size={18} />
            <span className="tab-label">Szkennelés</span>
          </button>
          <button
            type="button"
            className={`tab-btn${tab === "catalog" ? " active" : ""}`}
            title="Katalógus"
            aria-label="Katalógus"
            onClick={() => setTab("catalog")}
          >
            <Icon name="image" size={18} />
            <span className="tab-label">Katalógus</span>
          </button>
          <button
            type="button"
            className={`tab-btn${tab === "boxes" ? " active" : ""}`}
            title="Dobozok"
            aria-label="Dobozok"
            onClick={() => setTab("boxes")}
          >
            <Icon name="inventory_2" size={18} />
            <span className="tab-label">Dobozok</span>
          </button>
        </nav>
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
          initialNapkinId={initialNapkinId}
          onClearInitialNapkinId={() => setInitialNapkinId(null)}
        />
      )}
      {tab === "boxes" && (
        <BoxesView
          onOpenBox={openBoxInCatalog}
          initialSummaryBoxCode={initialSummaryBoxCode}
          onClearInitialSummaryBoxCode={() => setInitialSummaryBoxCode("")}
        />
      )}
    </div>
  );
}
