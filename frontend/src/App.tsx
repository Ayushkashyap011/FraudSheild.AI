import { useEffect, useState } from "react";
import { api } from "./api/client";
import { Layout, type NavTab } from "./components/Layout";
import { BatchScoringPage } from "./pages/BatchScoringPage";
import { CaseQueuePage } from "./pages/CaseQueuePage";
import { LiveScoringPage } from "./pages/LiveScoringPage";
import { ModelLabPage } from "./pages/ModelLabPage";
import { OverviewPage } from "./pages/OverviewPage";
import type {
  CaseItem,
  HealthResponse,
  ModelInfoResponse,
  OverviewAnalyticsResponse,
} from "./types/fraud";

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>("overview");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [overview, setOverview] = useState<OverviewAnalyticsResponse | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [selectedCase, setSelectedCase] = useState<CaseItem | null>(null);

  const refreshTelemetry = async () => {
    try {
      const [h, o] = await Promise.all([api.getHealth(), api.getOverview()]);
      setHealth(h);
      setOverview(o);
    } catch {
      // ignore transient network errors on initial boot
    }
  };

  useEffect(() => {
    void refreshTelemetry();
    void api.getModelInfo().then(setModelInfo).catch(() => undefined);
  }, []);

  const handleInspectCase = (item: CaseItem) => {
    setSelectedCase(item);
    setActiveTab("cases");
  };

  return (
    <Layout
      activeTab={activeTab}
      onSelectTab={setActiveTab}
      health={health}
      openCaseCount={overview?.open_cases ?? 0}
    >
      {activeTab === "overview" && (
        <OverviewPage
          data={overview}
          onInspectCase={handleInspectCase}
          onNavigateCases={() => setActiveTab("cases")}
        />
      )}
      {activeTab === "simulator" && <LiveScoringPage onScored={() => void refreshTelemetry()} />}
      {activeTab === "cases" && (
        <CaseQueuePage
          selectedCase={selectedCase}
          onSelectCase={setSelectedCase}
          onReviewed={() => void refreshTelemetry()}
        />
      )}
      {activeTab === "batch" && <BatchScoringPage />}
      {activeTab === "model" && <ModelLabPage info={modelInfo} />}
    </Layout>
  );
}
