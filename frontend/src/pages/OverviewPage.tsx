import {
  Activity,
  AlertOctagon,
  CheckCircle2,
  Clock,
  DollarSign,
  ShieldAlert,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { DecisionBadge, ReviewStatusBadge } from "../components/RiskBadge";
import type { CaseItem, OverviewAnalyticsResponse } from "../types/fraud";

function KpiCard({
  title,
  value,
  subtext,
  icon: Icon,
  accent,
}: {
  title: string;
  value: string;
  subtext: string;
  icon: typeof Activity;
  accent: string;
}) {
  return (
    <div className="bg-white rounded-xl border border-slate-200/90 p-5 shadow-xs">
      <div className="flex items-start justify-between">
        <div>
          <p className="text-xs font-medium text-slate-500 uppercase tracking-wider">{title}</p>
          <p className="mt-2 text-2xl font-bold text-slate-900 tabular-nums">{value}</p>
          <p className="mt-1 text-xs text-slate-500">{subtext}</p>
        </div>
        <div className={`w-10 h-10 rounded-lg flex items-center justify-center ${accent}`}>
          <Icon className="w-5 h-5" />
        </div>
      </div>
    </div>
  );
}

export function OverviewPage({
  data,
  onInspectCase,
  onNavigateCases,
}: {
  data: OverviewAnalyticsResponse | null;
  onInspectCase: (item: CaseItem) => void;
  onNavigateCases: () => void;
}) {
  if (!data) {
    return (
      <div className="bg-white rounded-xl border border-slate-200 p-8 text-center text-sm text-slate-500">
        Loading telemetry from FraudShield API...
      </div>
    );
  }

  const blockRate = data.total_transactions
    ? ((data.blocked_count / data.total_transactions) * 100).toFixed(1)
    : "0.0";

  return (
    <div className="space-y-6">
      {/* KPI Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <KpiCard
          title="Transactions Scored"
          value={data.total_transactions.toLocaleString()}
          subtext={`${data.approved_count} approved · ${data.challenged_count} challenged`}
          icon={Activity}
          accent="bg-indigo-50 text-indigo-600"
        />
        <KpiCard
          title="Auto-Blocked Fraud"
          value={String(data.blocked_count)}
          subtext={`${blockRate}% block rate · ${data.open_cases} open queue`}
          icon={AlertOctagon}
          accent="bg-rose-50 text-rose-600"
        />
        <KpiCard
          title="Prevented Exposure"
          value={`$${data.prevented_fraud_usd.toLocaleString(undefined, {
            minimumFractionDigits: 2,
            maximumFractionDigits: 2,
          })}`}
          subtext={`Of $${data.total_volume_usd.toLocaleString()} total volume`}
          icon={DollarSign}
          accent="bg-emerald-50 text-emerald-600"
        />
        <KpiCard
          title="Scoring Latency (Avg)"
          value={`${data.avg_latency_ms.toFixed(1)} ms`}
          subtext={`${data.confirmed_fraud_cases} confirmed · ${data.false_positive_cases} false pos.`}
          icon={Clock}
          accent="bg-amber-50 text-amber-600"
        />
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-xl border border-slate-200/90 p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">Risk Score Distribution</h2>
              <p className="text-xs text-slate-500">Transaction count across probability bands</p>
            </div>
            <ShieldAlert className="w-4 h-4 text-slate-400" />
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.risk_histogram}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis dataKey="bucket" tick={{ fontSize: 12, fill: "#64748b" }} />
                <YAxis tick={{ fontSize: 12, fill: "#64748b" }} allowDecimals={false} />
                <Tooltip
                  contentStyle={{
                    borderRadius: "8px",
                    border: "1px solid #e2e8f0",
                    fontSize: "12px",
                  }}
                />
                <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                  {data.risk_histogram.map((entry, idx) => (
                    <Cell
                      key={entry.bucket}
                      fill={idx >= 3 ? "#e11d48" : idx >= 1 ? "#f59e0b" : "#10b981"}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white rounded-xl border border-slate-200/90 p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">Exposure by Merchant Category</h2>
              <p className="text-xs text-slate-500">Average fraud risk (%) across active categories</p>
            </div>
            <CheckCircle2 className="w-4 h-4 text-slate-400" />
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.category_metrics.slice(0, 7)} layout="vertical" margin={{ left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis type="number" unit="%" tick={{ fontSize: 11, fill: "#64748b" }} />
                <YAxis
                  dataKey="category"
                  type="category"
                  width={100}
                  tick={{ fontSize: 11, fill: "#334155" }}
                />
                <Tooltip
                  formatter={(value: number) => [`${value}%`, "Avg Risk"]}
                  contentStyle={{
                    borderRadius: "8px",
                    border: "1px solid #e2e8f0",
                    fontSize: "12px",
                  }}
                />
                <Bar dataKey="avg_risk_pct" fill="#4f46e5" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Recent Flagged Alerts Feed */}
      <div className="bg-white rounded-xl border border-slate-200/90 overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Recent High-Priority Alerts</h2>
            <p className="text-xs text-slate-500">
              Latest blocked and challenged transactions requiring analyst verification
            </p>
          </div>
          <button
            onClick={onNavigateCases}
            className="text-xs font-semibold text-indigo-600 hover:text-indigo-700"
          >
            Open Case Queue →
          </button>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="bg-slate-50 text-xs font-semibold text-slate-500 uppercase tracking-wider">
              <tr>
                <th className="px-5 py-3">Transaction ID</th>
                <th className="px-5 py-3">Merchant / Category</th>
                <th className="px-5 py-3 text-right">Amount</th>
                <th className="px-5 py-3 text-right">Risk Score</th>
                <th className="px-5 py-3">Verdict</th>
                <th className="px-5 py-3">Review Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {data.recent_alerts.map((item) => (
                <tr
                  key={item.id}
                  onClick={() => onInspectCase(item)}
                  className="hover:bg-slate-50/80 cursor-pointer transition-colors"
                >
                  <td className="px-5 py-3 font-mono text-xs text-slate-700">
                    {item.transaction_id.slice(0, 14)}
                  </td>
                  <td className="px-5 py-3">
                    <div className="font-medium text-slate-900">{item.merchant_name}</div>
                    <div className="text-xs text-slate-500">{item.category}</div>
                  </td>
                  <td className="px-5 py-3 text-right font-semibold tabular-nums text-slate-900">
                    ${item.amt.toFixed(2)}
                  </td>
                  <td className="px-5 py-3 text-right font-mono text-xs font-semibold tabular-nums text-slate-800">
                    {(item.fraud_probability * 100).toFixed(1)}%
                  </td>
                  <td className="px-5 py-3">
                    <DecisionBadge decision={item.decision} />
                  </td>
                  <td className="px-5 py-3">
                    <ReviewStatusBadge status={item.review.status} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
