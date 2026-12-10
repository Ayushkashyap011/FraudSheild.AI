import { useMemo, useState } from "react";
import { Award, SlidersHorizontal } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ModelInfoResponse } from "../types/fraud";

export function ModelLabPage({ info }: { info: ModelInfoResponse | null }) {
  const [simThreshold, setSimThreshold] = useState<number>(0.9);

  const closestPoint = useMemo(() => {
    if (!info?.threshold_curve?.length) return null;
    return info.threshold_curve.reduce((best, cur) =>
      Math.abs(cur.threshold - simThreshold) < Math.abs(best.threshold - simThreshold) ? cur : best
    );
  }, [info, simThreshold]);

  if (!info) {
    return (
      <div className="bg-white rounded-xl border border-slate-200 p-8 text-center text-sm text-slate-500">
        Loading model evaluation metadata...
      </div>
    );
  }

  const cm = info.test_metrics.confusion_matrix;

  return (
    <div className="space-y-6">
      {/* Header Summary */}
      <div className="bg-white rounded-xl border border-slate-200/90 p-5 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-lg bg-indigo-50 text-indigo-600 flex items-center justify-center">
            <Award className="w-5 h-5" />
          </div>
          <div>
            <div className="text-sm font-bold text-slate-900">
              Active Production Model: {info.model_name}
            </div>
            <div className="text-xs text-slate-500">
              {info.dataset_source} · {info.dataset_stats.total_rows.toLocaleString()} txns (
              {info.dataset_stats.test_rows.toLocaleString()} strict out-of-time hold-out)
            </div>
          </div>
        </div>
        <div className="flex flex-wrap gap-3 text-xs">
          <div className="px-3 py-1.5 rounded-lg bg-slate-50 border border-slate-200">
            ROC-AUC: <span className="font-bold text-slate-900 tabular-nums">{info.test_metrics.roc_auc.toFixed(4)}</span>
          </div>
          <div className="px-3 py-1.5 rounded-lg bg-slate-50 border border-slate-200">
            PR-AUC: <span className="font-bold text-indigo-600 tabular-nums">{info.test_metrics.pr_auc.toFixed(4)}</span>
          </div>
          <div className="px-3 py-1.5 rounded-lg bg-slate-50 border border-slate-200">
            Hold-Out F1: <span className="font-bold text-emerald-600 tabular-nums">{info.test_metrics.f1.toFixed(4)}</span>
          </div>
        </div>
      </div>

      {/* Model Comparison & Confusion Matrix */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 bg-white rounded-xl border border-slate-200/90 overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-200">
            <h2 className="text-sm font-semibold text-slate-900">Candidate Model Benchmark</h2>
            <p className="text-xs text-slate-500">Chronological validation split comparison (no future leakage)</p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="bg-slate-50 text-xs font-semibold text-slate-500 uppercase">
                <tr>
                  <th className="px-4 py-3">Model</th>
                  <th className="px-4 py-3 text-right">PR-AUC</th>
                  <th className="px-4 py-3 text-right">ROC-AUC</th>
                  <th className="px-4 py-3 text-right">Precision</th>
                  <th className="px-4 py-3 text-right">Recall</th>
                  <th className="px-4 py-3 text-right">F1</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {info.comparison_table.map((row) => {
                  const winner = row.model === info.model_name;
                  return (
                    <tr key={row.model} className={winner ? "bg-indigo-50/50" : ""}>
                      <td className="px-4 py-3 font-medium text-slate-900">
                        {row.model}{" "}
                        {winner && (
                          <span className="ml-1.5 px-2 py-0.5 text-[10px] font-semibold rounded-full bg-indigo-600 text-white">
                            ACTIVE
                          </span>
                        )}
                      </td>
                      <td className="px-4 py-3 text-right font-mono text-xs font-semibold tabular-nums">
                        {row.pr_auc.toFixed(4)}
                      </td>
                      <td className="px-4 py-3 text-right font-mono text-xs tabular-nums">
                        {row.roc_auc.toFixed(4)}
                      </td>
                      <td className="px-4 py-3 text-right font-mono text-xs tabular-nums">
                        {(row.precision * 100).toFixed(1)}%
                      </td>
                      <td className="px-4 py-3 text-right font-mono text-xs tabular-nums">
                        {(row.recall * 100).toFixed(1)}%
                      </td>
                      <td className="px-4 py-3 text-right font-mono text-xs font-semibold tabular-nums">
                        {row.f1.toFixed(4)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        <div className="lg:col-span-5 bg-white rounded-xl border border-slate-200/90 p-5 space-y-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Out-of-Time Confusion Matrix</h2>
            <p className="text-xs text-slate-500">
              {info.dataset_stats.test_rows.toLocaleString()} unseen hold-out transactions @ threshold{" "}
              <span className="font-mono">{info.threshold}</span>
            </p>
          </div>
          <div className="grid grid-cols-2 gap-3 text-center">
            <div className="p-4 rounded-xl bg-emerald-50 border border-emerald-200">
              <div className="text-[11px] font-semibold text-emerald-700 uppercase">True Legit (TN)</div>
              <div className="text-2xl font-bold text-emerald-900 tabular-nums mt-1">
                {cm.tn.toLocaleString()}
              </div>
            </div>
            <div className="p-4 rounded-xl bg-amber-50 border border-amber-200">
              <div className="text-[11px] font-semibold text-amber-700 uppercase">False Alerts (FP)</div>
              <div className="text-2xl font-bold text-amber-900 tabular-nums mt-1">
                {cm.fp.toLocaleString()}
              </div>
            </div>
            <div className="p-4 rounded-xl bg-rose-50 border border-rose-200">
              <div className="text-[11px] font-semibold text-rose-700 uppercase">Missed Fraud (FN)</div>
              <div className="text-2xl font-bold text-rose-900 tabular-nums mt-1">
                {cm.fn.toLocaleString()}
              </div>
            </div>
            <div className="p-4 rounded-xl bg-indigo-50 border border-indigo-200">
              <div className="text-[11px] font-semibold text-indigo-700 uppercase">Fraud Caught (TP)</div>
              <div className="text-2xl font-bold text-indigo-900 tabular-nums mt-1">
                {cm.tp.toLocaleString()}
              </div>
            </div>
          </div>
          <div className="text-xs text-slate-500 text-center">
            False Positive Rate:{" "}
            <span className="font-mono font-semibold text-slate-800">
              {(info.test_metrics.false_positive_rate * 100).toFixed(3)}%
            </span>
          </div>
        </div>
      </div>

      {/* Threshold Trade-off & Global Feature Importance */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-xl border border-slate-200/90 p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">Operating Threshold Simulator</h2>
              <p className="text-xs text-slate-500">Explore Precision vs. Recall vs. F1 trade-off</p>
            </div>
            <SlidersHorizontal className="w-4 h-4 text-slate-400" />
          </div>

          <div className="bg-slate-50 rounded-lg p-3 border border-slate-200/70 space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-700">
                Simulated Threshold:{" "}
                <span className="font-mono font-bold text-indigo-600">{simThreshold.toFixed(2)}</span>
              </span>
              {closestPoint && (
                <span className="font-mono text-slate-600 tabular-nums">
                  P={(closestPoint.precision * 100).toFixed(1)}% · R=
                  {(closestPoint.recall * 100).toFixed(1)}% · F1={closestPoint.f1.toFixed(3)}
                </span>
              )}
            </div>
            <input
              type="range"
              min={0.05}
              max={0.95}
              step={0.025}
              value={simThreshold}
              onChange={(e) => setSimThreshold(Number(e.target.value))}
              className="w-full accent-indigo-600"
            />
          </div>

          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={info.threshold_curve}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis dataKey="threshold" tick={{ fontSize: 11, fill: "#64748b" }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: "#64748b" }} />
                <Tooltip
                  contentStyle={{ borderRadius: "8px", border: "1px solid #e2e8f0", fontSize: "12px" }}
                />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Line type="monotone" dataKey="precision" stroke="#4f46e5" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="recall" stroke="#10b981" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="f1" stroke="#f59e0b" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white rounded-xl border border-slate-200/90 p-5 space-y-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Global Feature Importance</h2>
            <p className="text-xs text-slate-500">Top predictive risk signals learned from Sparkov data</p>
          </div>
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={info.global_feature_importance.slice(0, 10)}
                layout="vertical"
                margin={{ left: 30 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis type="number" tick={{ fontSize: 11, fill: "#64748b" }} />
                <YAxis
                  dataKey="label"
                  type="category"
                  width={165}
                  tick={{ fontSize: 11, fill: "#334155" }}
                />
                <Tooltip
                  formatter={(v: number) => [`${(v * 100).toFixed(1)}%`, "Relative Weight"]}
                  contentStyle={{ borderRadius: "8px", border: "1px solid #e2e8f0", fontSize: "12px" }}
                />
                <Bar dataKey="importance" fill="#0f172a" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
