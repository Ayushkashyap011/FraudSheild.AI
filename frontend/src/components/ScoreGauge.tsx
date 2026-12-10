export function ScoreGauge({
  probability,
  decision,
}: {
  probability: number;
  decision: string;
}) {
  const pct = Math.min(Math.max(probability * 100, 0), 100);
  const strokeColor =
    decision === "BLOCK"
      ? "#e11d48"
      : decision === "CHALLENGE"
      ? "#d97706"
      : "#059669";

  const radius = 64;
  const circumference = Math.PI * radius;
  const offset = circumference - (pct / 100) * circumference;

  return (
    <div className="flex flex-col items-center justify-center py-2">
      <svg width="180" height="106" viewBox="0 0 180 106" className="overflow-visible">
        <path
          d="M 26 90 A 64 64 0 0 1 154 90"
          fill="none"
          stroke="#e2e8f0"
          strokeWidth="14"
          strokeLinecap="round"
        />
        <path
          d="M 26 90 A 64 64 0 0 1 154 90"
          fill="none"
          stroke={strokeColor}
          strokeWidth="14"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={offset}
          style={{ transition: "stroke-dashoffset 400ms ease, stroke 300ms ease" }}
        />
        <text
          x="90"
          y="76"
          textAnchor="middle"
          className="fill-slate-900 font-bold text-2xl tabular-nums"
        >
          {pct.toFixed(1)}%
        </text>
        <text
          x="90"
          y="96"
          textAnchor="middle"
          className="fill-slate-500 text-[11px] font-medium uppercase tracking-wider"
        >
          Fraud Probability
        </text>
      </svg>
    </div>
  );
}
