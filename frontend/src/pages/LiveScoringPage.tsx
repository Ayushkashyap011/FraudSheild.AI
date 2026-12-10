import { useState } from "react";
import { Loader2, Play, ShieldAlert, Sparkles } from "lucide-react";
import { api } from "../api/client";
import { DecisionBadge, RiskBandBadge } from "../components/RiskBadge";
import { ScoreGauge } from "../components/ScoreGauge";
import { ShapChart } from "../components/ShapChart";
import type { TransactionScoreRequest, TransactionScoreResponse } from "../types/fraud";

const CATEGORIES = [
  "shopping_net",
  "misc_net",
  "grocery_pos",
  "gas_transport",
  "entertainment",
  "food_dining",
  "health_fitness",
  "home",
  "kids_pets",
  "misc_pos",
  "personal_care",
  "shopping_pos",
  "grocery_net",
  "travel",
];

const PRESETS: { label: string; tone: string; payload: TransactionScoreRequest }[] = [
  {
    label: "High-Risk Midnight Online",
    tone: "border-rose-200 bg-rose-50/60 text-rose-700 hover:bg-rose-100/70",
    payload: {
      merchant_name: "Kunde-Kertzmann Electronics",
      category: "shopping_net",
      amt: 1084.5,
      trans_hour: 2,
      day_of_week: 6,
      geo_distance_km: 104.2,
      city: "Chicago",
      state: "IL",
      city_pop: 2700000,
      cardholder_age: 34,
      gender: "M",
      tx_count_1h: 4,
      tx_count_24h: 8,
      time_since_last_tx_min: 3.5,
      amt_to_card_avg_ratio: 11.4,
      persist: true,
    },
  },
  {
    label: "Medium-Risk Travel Spike",
    tone: "border-amber-200 bg-amber-50/60 text-amber-700 hover:bg-amber-100/70",
    payload: {
      merchant_name: "Skyline Air Charters",
      category: "travel",
      amt: 485.0,
      trans_hour: 23,
      day_of_week: 4,
      geo_distance_km: 88.0,
      city: "Austin",
      state: "TX",
      city_pop: 960000,
      cardholder_age: 42,
      gender: "F",
      tx_count_1h: 2,
      tx_count_24h: 4,
      time_since_last_tx_min: 22.0,
      amt_to_card_avg_ratio: 3.8,
      persist: true,
    },
  },
  {
    label: "Routine Local Grocery",
    tone: "border-emerald-200 bg-emerald-50/60 text-emerald-700 hover:bg-emerald-100/70",
    payload: {
      merchant_name: "Whole Foods Market #412",
      category: "grocery_pos",
      amt: 64.25,
      trans_hour: 15,
      day_of_week: 2,
      geo_distance_km: 3.8,
      city: "Seattle",
      state: "WA",
      city_pop: 740000,
      cardholder_age: 39,
      gender: "F",
      tx_count_1h: 0,
      tx_count_24h: 1,
      time_since_last_tx_min: 480.0,
      amt_to_card_avg_ratio: 0.95,
      persist: true,
    },
  },
];

export function LiveScoringPage({ onScored }: { onScored: () => void }) {
  const [form, setForm] = useState<TransactionScoreRequest>(PRESETS[0].payload);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<TransactionScoreResponse | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const res = await api.scoreTransaction(form);
      setResult(res);
      onScored();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to score transaction.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Presets bar */}
      <div className="bg-white rounded-xl border border-slate-200/90 p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-xs font-medium text-slate-600">
          <Sparkles className="w-4 h-4 text-indigo-500" />
          Load realistic scenario preset:
        </div>
        <div className="flex flex-wrap gap-2">
          {PRESETS.map((preset) => (
            <button
              key={preset.label}
              type="button"
              onClick={() => setForm(preset.payload)}
              className={`px-3 py-1.5 rounded-lg border text-xs font-semibold transition-colors ${preset.tone}`}
            >
              {preset.label}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Form */}
        <form
          onSubmit={handleSubmit}
          className="lg:col-span-7 bg-white rounded-xl border border-slate-200/90 p-6 space-y-5"
        >
          <div className="border-b border-slate-100 pb-3">
            <h2 className="text-base font-semibold text-slate-900">Transaction Authorization Payload</h2>
            <p className="text-xs text-slate-500">
              Submit transaction context to compute real-time XGBoost probability, policy action, and SHAP drivers.
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">Merchant Name</label>
              <input
                type="text"
                value={form.merchant_name}
                onChange={(e) => setForm({ ...form, merchant_name: e.target.value })}
                className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-indigo-500"
                required
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">Merchant Category</label>
              <select
                value={form.category}
                onChange={(e) => setForm({ ...form, category: e.target.value })}
                className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg bg-white focus:outline-none focus:ring-2 focus:ring-indigo-500"
              >
                {CATEGORIES.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Transaction Amount (USD)
              </label>
              <input
                type="number"
                step="0.01"
                min="0.01"
                value={form.amt}
                onChange={(e) => setForm({ ...form, amt: Number(e.target.value) })}
                className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg tabular-nums focus:outline-none focus:ring-2 focus:ring-indigo-500"
                required
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Amount vs. Cardholder Avg (x)
              </label>
              <input
                type="number"
                step="0.1"
                min="0.1"
                value={form.amt_to_card_avg_ratio ?? 1}
                onChange={(e) => setForm({ ...form, amt_to_card_avg_ratio: Number(e.target.value) })}
                className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg tabular-nums focus:outline-none focus:ring-2 focus:ring-indigo-500"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Authorization Hour (0–23): <span className="font-mono">{form.trans_hour}:00</span>
              </label>
              <input
                type="range"
                min={0}
                max={23}
                value={form.trans_hour}
                onChange={(e) => setForm({ ...form, trans_hour: Number(e.target.value) })}
                className="w-full accent-indigo-600"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">Day of Week</label>
              <select
                value={form.day_of_week}
                onChange={(e) => setForm({ ...form, day_of_week: Number(e.target.value) })}
                className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg bg-white focus:outline-none focus:ring-2 focus:ring-indigo-500"
              >
                {["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"].map(
                  (d, idx) => (
                    <option key={d} value={idx}>
                      {d}
                    </option>
                  )
                )}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Cardholder–Merchant Distance (km)
              </label>
              <input
                type="number"
                step="0.5"
                min="0"
                value={form.geo_distance_km}
                onChange={(e) => setForm({ ...form, geo_distance_km: Number(e.target.value) })}
                className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg tabular-nums focus:outline-none focus:ring-2 focus:ring-indigo-500"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Minutes Since Previous Tx
              </label>
              <input
                type="number"
                step="0.5"
                min="0"
                value={form.time_since_last_tx_min}
                onChange={(e) => setForm({ ...form, time_since_last_tx_min: Number(e.target.value) })}
                className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg tabular-nums focus:outline-none focus:ring-2 focus:ring-indigo-500"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                1-Hour Velocity (Prior Txns)
              </label>
              <input
                type="number"
                min="0"
                value={form.tx_count_1h}
                onChange={(e) => setForm({ ...form, tx_count_1h: Number(e.target.value) })}
                className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg tabular-nums focus:outline-none focus:ring-2 focus:ring-indigo-500"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                24-Hour Velocity (Prior Txns)
              </label>
              <input
                type="number"
                min="0"
                value={form.tx_count_24h}
                onChange={(e) => setForm({ ...form, tx_count_24h: Number(e.target.value) })}
                className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg tabular-nums focus:outline-none focus:ring-2 focus:ring-indigo-500"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">Cardholder Age</label>
              <input
                type="number"
                min="18"
                max="100"
                value={form.cardholder_age}
                onChange={(e) => setForm({ ...form, cardholder_age: Number(e.target.value) })}
                className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg tabular-nums focus:outline-none focus:ring-2 focus:ring-indigo-500"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">Gender</label>
              <select
                value={form.gender}
                onChange={(e) => setForm({ ...form, gender: e.target.value as "M" | "F" })}
                className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg bg-white focus:outline-none focus:ring-2 focus:ring-indigo-500"
              >
                <option value="M">M</option>
                <option value="F">F</option>
              </select>
            </div>
          </div>

          <div className="flex items-center justify-between pt-2 border-t border-slate-100">
            <label className="inline-flex items-center gap-2 text-xs text-slate-600">
              <input
                type="checkbox"
                checked={form.persist}
                onChange={(e) => setForm({ ...form, persist: e.target.checked })}
                className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
              />
              Persist scored event to Case Queue
            </label>

            <button
              type="submit"
              disabled={loading}
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-indigo-600 hover:bg-indigo-700 disabled:opacity-60 text-white text-sm font-semibold shadow-xs transition-colors"
            >
              {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
              Score Transaction
            </button>
          </div>

          {error && (
            <div className="p-3 rounded-lg bg-rose-50 border border-rose-200 text-xs text-rose-700">
              {error}
            </div>
          )}
        </form>

        {/* Result Panel */}
        <div className="lg:col-span-5 space-y-5">
          <div className="bg-white rounded-xl border border-slate-200/90 p-6">
            {!result ? (
              <div className="py-16 text-center space-y-2">
                <ShieldAlert className="w-8 h-8 text-slate-300 mx-auto" />
                <p className="text-sm font-medium text-slate-700">Ready for Real-Time Scoring</p>
                <p className="text-xs text-slate-500 max-w-xs mx-auto">
                  Adjust any transaction parameters on the left or pick a scenario preset to inspect live SHAP attributions.
                </p>
              </div>
            ) : (
              <div className="space-y-5">
                <div className="flex items-center justify-between">
                  <div>
                    <div className="text-xs font-mono text-slate-400">{result.transaction_id}</div>
                    <div className="text-sm font-semibold text-slate-900 mt-0.5">
                      {result.merchant_name}
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <RiskBandBadge band={result.risk_band} />
                    <DecisionBadge decision={result.decision} />
                  </div>
                </div>

                <ScoreGauge probability={result.fraud_probability} decision={result.decision} />

                <div className="grid grid-cols-3 gap-2 text-center bg-slate-50 rounded-lg p-3 border border-slate-100">
                  <div>
                    <div className="text-[11px] text-slate-500">Amount</div>
                    <div className="text-xs font-semibold text-slate-900 tabular-nums">
                      ${result.amt.toFixed(2)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-slate-500">Threshold</div>
                    <div className="text-xs font-semibold text-slate-900 tabular-nums">
                      {(result.threshold_used * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-slate-500">Latency</div>
                    <div className="text-xs font-semibold text-slate-900 tabular-nums">
                      {result.latency_ms.toFixed(1)} ms
                    </div>
                  </div>
                </div>

                <div>
                  <h3 className="text-xs font-semibold text-slate-500 uppercase tracking-wider mb-2">
                    Policy Engine Signals
                  </h3>
                  <ul className="space-y-1.5">
                    {result.policy_reasons.map((reason) => (
                      <li
                        key={reason}
                        className="text-xs text-slate-700 bg-slate-50 border border-slate-200/70 rounded-md px-3 py-1.5"
                      >
                        {reason}
                      </li>
                    ))}
                  </ul>
                </div>

                <div>
                  <h3 className="text-xs font-semibold text-slate-500 uppercase tracking-wider mb-3">
                    SHAP Feature Attributions
                  </h3>
                  <ShapChart drivers={result.shap_drivers} />
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
