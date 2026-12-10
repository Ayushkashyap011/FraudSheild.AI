import type { Decision, ReviewStatus, RiskBand } from "../types/fraud";

export function DecisionBadge({ decision }: { decision: Decision | string }) {
  const styles: Record<string, string> = {
    BLOCK: "bg-rose-50 text-rose-700 border-rose-200",
    CHALLENGE: "bg-amber-50 text-amber-700 border-amber-200",
    APPROVE: "bg-emerald-50 text-emerald-700 border-emerald-200",
  };
  return (
    <span
      className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold border ${
        styles[decision] ?? "bg-slate-100 text-slate-700 border-slate-200"
      }`}
    >
      {decision}
    </span>
  );
}

export function RiskBandBadge({ band }: { band: RiskBand | string }) {
  const styles: Record<string, string> = {
    Critical: "bg-rose-600 text-white",
    High: "bg-rose-100 text-rose-800",
    Medium: "bg-amber-100 text-amber-800",
    Low: "bg-emerald-100 text-emerald-800",
  };
  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 rounded text-xs font-medium ${
        styles[band] ?? "bg-slate-100 text-slate-700"
      }`}
    >
      {band}
    </span>
  );
}

export function ReviewStatusBadge({ status }: { status: ReviewStatus | string }) {
  const map: Record<string, { label: string; cls: string }> = {
    open: { label: "Open Review", cls: "bg-slate-100 text-slate-700 border-slate-200" },
    confirmed_fraud: { label: "Confirmed Fraud", cls: "bg-rose-50 text-rose-700 border-rose-200" },
    false_positive: { label: "False Positive", cls: "bg-emerald-50 text-emerald-700 border-emerald-200" },
    escalated: { label: "Escalated", cls: "bg-indigo-50 text-indigo-700 border-indigo-200" },
  };
  const item = map[status] ?? { label: status, cls: "bg-slate-100 text-slate-700 border-slate-200" };
  return (
    <span className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium border ${item.cls}`}>
      {item.label}
    </span>
  );
}
