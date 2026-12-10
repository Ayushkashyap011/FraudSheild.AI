import type { ReactNode } from "react";
import {
  Activity,
  BarChart3,
  FileSpreadsheet,
  Inbox,
  LayoutDashboard,
  ShieldCheck,
} from "lucide-react";
import type { HealthResponse } from "../types/fraud";

export type NavTab = "overview" | "simulator" | "cases" | "batch" | "model";

const NAV_ITEMS: { id: NavTab; label: string; icon: typeof LayoutDashboard }[] = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "simulator", label: "Live Scoring", icon: Activity },
  { id: "cases", label: "Case Queue", icon: Inbox },
  { id: "batch", label: "Batch CSV", icon: FileSpreadsheet },
  { id: "model", label: "Model Lab", icon: BarChart3 },
];

export function Layout({
  activeTab,
  onSelectTab,
  health,
  openCaseCount,
  children,
}: {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  health: HealthResponse | null;
  openCaseCount: number;
  children: ReactNode;
}) {
  return (
    <div className="min-h-screen flex bg-slate-50 text-slate-900">
      {/* Sidebar */}
      <aside className="w-64 bg-slate-900 text-slate-100 flex flex-col shrink-0 border-r border-slate-800">
        <div className="px-5 py-5 border-b border-slate-800 flex items-center gap-3">
          <div className="w-9 h-9 rounded-lg bg-indigo-500 flex items-center justify-center text-white shadow-sm">
            <ShieldCheck className="w-5 h-5" />
          </div>
          <div>
            <div className="font-bold text-base tracking-tight text-white">FraudShield AI</div>
            <div className="text-[11px] text-slate-400 font-medium">Risk Operations Console</div>
          </div>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => onSelectTab(item.id)}
                className={`w-full flex items-center justify-between px-3 py-2.5 rounded-lg text-sm font-medium transition-colors ${
                  active
                    ? "bg-indigo-600 text-white shadow-sm"
                    : "text-slate-300 hover:bg-slate-800/80 hover:text-white"
                }`}
              >
                <span className="flex items-center gap-2.5">
                  <Icon className="w-4 h-4" />
                  {item.label}
                </span>
                {item.id === "cases" && openCaseCount > 0 && (
                  <span className="px-2 py-0.5 text-[11px] font-semibold rounded-full bg-rose-500/20 text-rose-300 tabular-nums">
                    {openCaseCount}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        <div className="p-4 border-t border-slate-800 text-xs space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-slate-400">Engine Status</span>
            <span className="inline-flex items-center gap-1.5 font-medium text-emerald-400">
              <span
                className={`w-2 h-2 rounded-full ${
                  health?.model_loaded ? "bg-emerald-400" : "bg-amber-400"
                }`}
              />
              {health?.model_loaded ? "Online" : "Loading"}
            </span>
          </div>
          <div className="text-[11px] text-slate-400 truncate">
            Model: <span className="text-slate-200 font-medium">{health?.model_name ?? "—"}</span>
          </div>
          <div className="text-[11px] text-slate-500">Dataset: Kaggle Sparkov (1.05M)</div>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="h-14 bg-white border-b border-slate-200 px-6 flex items-center justify-between shrink-0">
          <h1 className="text-sm font-semibold text-slate-800">
            {NAV_ITEMS.find((n) => n.id === activeTab)?.label}
          </h1>
          <div className="flex items-center gap-4 text-xs text-slate-500">
            <span>API v{health?.version ?? "2.0.0"}</span>
            <a
              href="http://127.0.0.1:8000/docs"
              target="_blank"
              rel="noreferrer"
              className="text-indigo-600 hover:text-indigo-700 font-medium"
            >
              OpenAPI Docs ↗
            </a>
          </div>
        </header>

        <main className="flex-1 p-6 max-w-7xl w-full mx-auto space-y-6">{children}</main>
      </div>
    </div>
  );
}
