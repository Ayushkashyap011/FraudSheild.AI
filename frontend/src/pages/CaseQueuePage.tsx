import { useEffect, useState } from "react";
import { Check, Search, ShieldAlert, X } from "lucide-react";
import { api } from "../api/client";
import { DecisionBadge, ReviewStatusBadge, RiskBandBadge } from "../components/RiskBadge";
import { ShapChart } from "../components/ShapChart";
import type { CaseItem, ReviewStatus } from "../types/fraud";

export function CaseQueuePage({
  selectedCase,
  onSelectCase,
  onReviewed,
}: {
  selectedCase: CaseItem | null;
  onSelectCase: (item: CaseItem | null) => void;
  onReviewed: () => void;
}) {
  const [cases, setCases] = useState<CaseItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [decisionFilter, setDecisionFilter] = useState("ALL");
  const [statusFilter, setStatusFilter] = useState("ALL");
  const [search, setSearch] = useState("");
  const [analystName, setAnalystName] = useState("Ayush Kashyap");
  const [notes, setNotes] = useState("");
  const [saving, setSaving] = useState(false);

  const loadCases = async () => {
    setLoading(true);
    try {
      const res = await api.listCases({
        decision: decisionFilter,
        status: statusFilter,
        search,
        limit: 100,
      });
      setCases(res.items);
      if (!selectedCase && res.items.length > 0) {
        onSelectCase(res.items[0]);
      }
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadCases();
  }, [decisionFilter, statusFilter]);

  useEffect(() => {
    if (selectedCase) {
      setNotes(selectedCase.review.notes || "");
    }
  }, [selectedCase?.id]);

  const handleDecision = async (status: ReviewStatus) => {
    if (!selectedCase) return;
    setSaving(true);
    try {
      const updated = await api.reviewCase(selectedCase.id, {
        status,
        analyst_name: analystName || "Risk Analyst",
        notes,
      });
      setCases((prev) => prev.map((c) => (c.id === updated.id ? updated : c)));
      onSelectCase(updated);
      onReviewed();
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="space-y-4">
      {/* Filter Toolbar */}
      <div className="bg-white rounded-xl border border-slate-200/90 p-4 flex flex-wrap items-center gap-3">
        <div className="relative flex-1 min-w-[220px]">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
          <input
            type="text"
            placeholder="Search transaction ID, merchant, or city..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") void loadCases();
            }}
            className="w-full pl-9 pr-3 py-1.5 text-sm border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-indigo-500"
          />
        </div>

        <select
          value={decisionFilter}
          onChange={(e) => setDecisionFilter(e.target.value)}
          className="px-3 py-1.5 text-sm border border-slate-300 rounded-lg bg-white"
        >
          <option value="ALL">All Decisions</option>
          <option value="BLOCK">BLOCK</option>
          <option value="CHALLENGE">CHALLENGE</option>
          <option value="APPROVE">APPROVE</option>
        </select>

        <select
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
          className="px-3 py-1.5 text-sm border border-slate-300 rounded-lg bg-white"
        >
          <option value="ALL">All Statuses</option>
          <option value="open">Open Review</option>
          <option value="confirmed_fraud">Confirmed Fraud</option>
          <option value="false_positive">False Positive</option>
          <option value="escalated">Escalated</option>
        </select>

        <button
          onClick={() => void loadCases()}
          className="px-3.5 py-1.5 rounded-lg bg-slate-900 text-white text-xs font-semibold hover:bg-slate-800"
        >
          Apply
        </button>
      </div>

      {/* Split Table + Case Inspector */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-7 bg-white rounded-xl border border-slate-200/90 overflow-hidden">
          <div className="overflow-x-auto max-h-[640px] overflow-y-auto">
            <table className="w-full text-left text-sm">
              <thead className="bg-slate-50 text-xs font-semibold text-slate-500 uppercase tracking-wider sticky top-0 border-b border-slate-200">
                <tr>
                  <th className="px-4 py-3">Merchant</th>
                  <th className="px-4 py-3 text-right">Amount</th>
                  <th className="px-4 py-3 text-right">Score</th>
                  <th className="px-4 py-3">Verdict</th>
                  <th className="px-4 py-3">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {loading ? (
                  <tr>
                    <td colSpan={5} className="px-4 py-8 text-center text-slate-500 text-xs">
                      Loading alert queue...
                    </td>
                  </tr>
                ) : cases.length === 0 ? (
                  <tr>
                    <td colSpan={5} className="px-4 py-8 text-center text-slate-500 text-xs">
                      No cases match current filters.
                    </td>
                  </tr>
                ) : (
                  cases.map((c) => {
                    const active = selectedCase?.id === c.id;
                    return (
                      <tr
                        key={c.id}
                        onClick={() => onSelectCase(c)}
                        className={`cursor-pointer transition-colors ${
                          active ? "bg-indigo-50/70" : "hover:bg-slate-50"
                        }`}
                      >
                        <td className="px-4 py-3">
                          <div className="font-medium text-slate-900 truncate max-w-[190px]">
                            {c.merchant_name}
                          </div>
                          <div className="text-[11px] text-slate-500 font-mono">
                            {c.category} · {c.city}, {c.state}
                          </div>
                        </td>
                        <td className="px-4 py-3 text-right font-semibold tabular-nums">
                          ${c.amt.toFixed(2)}
                        </td>
                        <td className="px-4 py-3 text-right font-mono text-xs font-semibold tabular-nums">
                          {(c.fraud_probability * 100).toFixed(1)}%
                        </td>
                        <td className="px-4 py-3">
                          <DecisionBadge decision={c.decision} />
                        </td>
                        <td className="px-4 py-3">
                          <ReviewStatusBadge status={c.review.status} />
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </div>

        {/* Case Inspector */}
        <div className="lg:col-span-5 bg-white rounded-xl border border-slate-200/90 p-5 space-y-5">
          {!selectedCase ? (
            <div className="py-12 text-center text-xs text-slate-500">
              Select a transaction from the queue to inspect risk signals and record disposition.
            </div>
          ) : (
            <>
              <div className="flex items-start justify-between border-b border-slate-100 pb-4">
                <div>
                  <span className="text-[11px] font-mono text-slate-400">
                    {selectedCase.transaction_id}
                  </span>
                  <h3 className="text-base font-bold text-slate-900 mt-0.5">
                    {selectedCase.merchant_name}
                  </h3>
                  <p className="text-xs text-slate-500">
                    {selectedCase.category} · {selectedCase.city}, {selectedCase.state}
                  </p>
                </div>
                <div className="flex flex-col items-end gap-1.5">
                  <DecisionBadge decision={selectedCase.decision} />
                  <RiskBandBadge band={selectedCase.risk_band} />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3 text-xs bg-slate-50 rounded-lg p-3 border border-slate-100">
                <div>
                  <span className="text-slate-500">Amount:</span>{" "}
                  <span className="font-semibold tabular-nums">${selectedCase.amt.toFixed(2)}</span>
                </div>
                <div>
                  <span className="text-slate-500">Probability:</span>{" "}
                  <span className="font-semibold tabular-nums">
                    {(selectedCase.fraud_probability * 100).toFixed(2)}%
                  </span>
                </div>
                <div>
                  <span className="text-slate-500">Geo Distance:</span>{" "}
                  <span className="font-semibold tabular-nums">
                    {selectedCase.geo_distance_km.toFixed(1)} km
                  </span>
                </div>
                <div>
                  <span className="text-slate-500">1h / 24h Vel:</span>{" "}
                  <span className="font-semibold tabular-nums">
                    {selectedCase.tx_count_1h} / {selectedCase.tx_count_24h}
                  </span>
                </div>
              </div>

              <div>
                <h4 className="text-xs font-semibold text-slate-500 uppercase tracking-wider mb-2">
                  SHAP Attribution
                </h4>
                <ShapChart drivers={selectedCase.shap_drivers} />
              </div>

              <div className="border-t border-slate-100 pt-4 space-y-3">
                <div className="flex items-center justify-between">
                  <h4 className="text-xs font-semibold text-slate-500 uppercase tracking-wider">
                    Analyst Disposition
                  </h4>
                  <ReviewStatusBadge status={selectedCase.review.status} />
                </div>

                <input
                  type="text"
                  value={analystName}
                  onChange={(e) => setAnalystName(e.target.value)}
                  placeholder="Analyst Name"
                  className="w-full px-3 py-1.5 text-xs border border-slate-300 rounded-lg"
                />

                <textarea
                  rows={2}
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                  placeholder="Investigation notes (e.g., cardholder confirmed unauthorized spend)..."
                  className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg"
                />

                <div className="grid grid-cols-3 gap-2">
                  <button
                    disabled={saving}
                    onClick={() => void handleDecision("confirmed_fraud")}
                    className="inline-flex items-center justify-center gap-1 px-2.5 py-2 rounded-lg bg-rose-600 hover:bg-rose-700 text-white text-xs font-semibold disabled:opacity-50"
                  >
                    <ShieldAlert className="w-3.5 h-3.5" />
                    Confirm Fraud
                  </button>
                  <button
                    disabled={saving}
                    onClick={() => void handleDecision("false_positive")}
                    className="inline-flex items-center justify-center gap-1 px-2.5 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white text-xs font-semibold disabled:opacity-50"
                  >
                    <Check className="w-3.5 h-3.5" />
                    False Positive
                  </button>
                  <button
                    disabled={saving}
                    onClick={() => void handleDecision("escalated")}
                    className="inline-flex items-center justify-center gap-1 px-2.5 py-2 rounded-lg bg-slate-700 hover:bg-slate-800 text-white text-xs font-semibold disabled:opacity-50"
                  >
                    <X className="w-3.5 h-3.5" />
                    Escalate
                  </button>
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
