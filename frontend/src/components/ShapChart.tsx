import { ArrowDownRight, ArrowUpRight } from "lucide-react";
import type { ShapDriver } from "../types/fraud";

export function ShapChart({ drivers }: { drivers: ShapDriver[] }) {
  if (!drivers.length) {
    return (
      <p className="text-sm text-slate-500 py-4">
        No local feature attribution drivers returned for this transaction.
      </p>
    );
  }

  const maxAbs = Math.max(...drivers.map((d) => Math.abs(d.shap_value)), 0.05);

  return (
    <div className="space-y-3">
      {drivers.map((driver) => {
        const isRisk = driver.impact === "increases_risk";
        const widthPct = Math.min(Math.max((Math.abs(driver.shap_value) / maxAbs) * 100, 6), 100);

        return (
          <div key={driver.feature} className="space-y-1">
            <div className="flex items-center justify-between text-xs">
              <div className="flex items-center gap-1.5 min-w-0">
                {isRisk ? (
                  <ArrowUpRight className="w-3.5 h-3.5 text-rose-600 shrink-0" />
                ) : (
                  <ArrowDownRight className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
                )}
                <span className="font-medium text-slate-800 truncate">{driver.label}</span>
                <span className="text-slate-400 font-mono text-[11px] shrink-0">
                  ({String(driver.value)})
                </span>
              </div>
              <span
                className={`font-mono text-[11px] font-semibold tabular-nums shrink-0 ${
                  isRisk ? "text-rose-600" : "text-emerald-600"
                }`}
              >
                {driver.shap_value >= 0 ? "+" : ""}
                {driver.shap_value.toFixed(3)}
              </span>
            </div>
            <div className="w-full h-2 bg-slate-100 rounded-full overflow-hidden">
              <div
                className={`h-full rounded-full transition-all duration-300 ${
                  isRisk ? "bg-rose-500" : "bg-emerald-500"
                }`}
                style={{ width: `${widthPct}%` }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}
