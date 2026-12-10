import { useState } from "react";
import { Download, FileSpreadsheet, Loader2, Upload } from "lucide-react";
import { api } from "../api/client";
import { DecisionBadge, RiskBandBadge } from "../components/RiskBadge";
import type { BatchScoreResponse } from "../types/fraud";

export function BatchScoringPage() {
  const [file, setFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<BatchScoreResponse | null>(null);

  const handleRunBatch = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.scoreBatchCsv(file);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Batch scoring failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleDownloadCsv = () => {
    if (!result) return;
    const blob = new Blob([result.csv_download], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `scored_${result.filename}`;
    link.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      {/* Upload Card */}
      <div className="bg-white rounded-xl border border-slate-200/90 p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Batch Transaction CSV Scoring</h2>
            <p className="text-xs text-slate-500">
              Upload up to 10,000 transactions (requires at least <code className="font-mono">amt</code> and{" "}
              <code className="font-mono">category</code>) for vectorized scoring.
            </p>
          </div>
          <a
            href={api.sampleBatchUrl()}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-300 text-xs font-semibold text-slate-700 hover:bg-slate-50"
          >
            <Download className="w-3.5 h-3.5" />
            Download Kaggle Sample CSV (100 rows)
          </a>
        </div>

        <div className="border-2 border-dashed border-slate-300 rounded-xl p-8 text-center bg-slate-50/50 space-y-3">
          <FileSpreadsheet className="w-9 h-9 text-indigo-500 mx-auto" />
          <div>
            <label className="cursor-pointer inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-white border border-slate-300 text-xs font-semibold text-slate-700 hover:bg-slate-50 shadow-xs">
              <Upload className="w-3.5 h-3.5" />
              {file ? file.name : "Choose CSV File"}
              <input
                type="file"
                accept=".csv"
                className="hidden"
                onChange={(e) => {
                  const chosen = e.target.files?.[0] ?? null;
                  setFile(chosen);
                }}
              />
            </label>
          </div>
          {file && (
            <div className="pt-2">
              <button
                onClick={() => void handleRunBatch()}
                disabled={loading}
                className="inline-flex items-center gap-2 px-5 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-700 text-white text-xs font-semibold disabled:opacity-50"
              >
                {loading && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                Run Batch Scoring
              </button>
            </div>
          )}
        </div>

        {error && (
          <div className="p-3 rounded-lg bg-rose-50 border border-rose-200 text-xs text-rose-700">
            {error}
          </div>
        )}
      </div>

      {/* Results */}
      {result && (
        <div className="space-y-4">
          <div className="grid grid-cols-2 lg:grid-cols-5 gap-4">
            <div className="bg-white rounded-xl border border-slate-200/90 p-4">
              <div className="text-xs text-slate-500">Rows Scored</div>
              <div className="text-xl font-bold text-slate-900 tabular-nums mt-1">
                {result.total_rows.toLocaleString()}
              </div>
            </div>
            <div className="bg-white rounded-xl border border-slate-200/90 p-4">
              <div className="text-xs text-slate-500">Blocked</div>
              <div className="text-xl font-bold text-rose-600 tabular-nums mt-1">
                {result.blocked_count}
              </div>
            </div>
            <div className="bg-white rounded-xl border border-slate-200/90 p-4">
              <div className="text-xs text-slate-500">Challenged</div>
              <div className="text-xl font-bold text-amber-600 tabular-nums mt-1">
                {result.challenged_count}
              </div>
            </div>
            <div className="bg-white rounded-xl border border-slate-200/90 p-4">
              <div className="text-xs text-slate-500">Approved</div>
              <div className="text-xl font-bold text-emerald-600 tabular-nums mt-1">
                {result.approved_count}
              </div>
            </div>
            <div className="bg-white rounded-xl border border-slate-200/90 p-4">
              <div className="text-xs text-slate-500">Flagged Exposure</div>
              <div className="text-xl font-bold text-slate-900 tabular-nums mt-1">
                ${result.flagged_exposure_usd.toLocaleString()}
              </div>
            </div>
          </div>

          <div className="bg-white rounded-xl border border-slate-200/90 overflow-hidden">
            <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Scored Transactions (Sorted by Highest Risk)
                </h3>
                <p className="text-xs text-slate-500">Showing top 200 rows from {result.filename}</p>
              </div>
              <button
                onClick={handleDownloadCsv}
                className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold"
              >
                <Download className="w-3.5 h-3.5" />
                Export Scored CSV
              </button>
            </div>

            <div className="overflow-x-auto max-h-[480px] overflow-y-auto">
              <table className="w-full text-left text-sm">
                <thead className="bg-slate-50 text-xs font-semibold text-slate-500 uppercase sticky top-0 border-b border-slate-200">
                  <tr>
                    <th className="px-4 py-3">Transaction ID</th>
                    <th className="px-4 py-3">Merchant</th>
                    <th className="px-4 py-3">Category</th>
                    <th className="px-4 py-3 text-right">Amount</th>
                    <th className="px-4 py-3 text-right">Fraud Prob</th>
                    <th className="px-4 py-3">Band</th>
                    <th className="px-4 py-3">Decision</th>
                    <th className="px-4 py-3">Primary Signal</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {result.results.map((r) => (
                    <tr key={r.transaction_id} className="hover:bg-slate-50">
                      <td className="px-4 py-2.5 font-mono text-xs text-slate-600">
                        {r.transaction_id.slice(0, 14)}
                      </td>
                      <td className="px-4 py-2.5 font-medium text-slate-900">{r.merchant_name}</td>
                      <td className="px-4 py-2.5 text-xs text-slate-600">{r.category}</td>
                      <td className="px-4 py-2.5 text-right font-semibold tabular-nums">
                        ${r.amt.toFixed(2)}
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono text-xs font-semibold tabular-nums">
                        {(r.fraud_probability * 100).toFixed(2)}%
                      </td>
                      <td className="px-4 py-2.5">
                        <RiskBandBadge band={r.risk_band} />
                      </td>
                      <td className="px-4 py-2.5">
                        <DecisionBadge decision={r.decision} />
                      </td>
                      <td className="px-4 py-2.5 text-xs text-slate-500 max-w-xs truncate">
                        {r.top_driver}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
