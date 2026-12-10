import type {
  BatchScoreResponse,
  CaseItem,
  CaseListResponse,
  HealthResponse,
  ModelInfoResponse,
  OverviewAnalyticsResponse,
  ReviewStatus,
  TransactionScoreRequest,
  TransactionScoreResponse,
} from "../types/fraud";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "/api/v1";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, init);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const errBody = await res.json();
      detail = errBody.detail || detail;
    } catch {
      // ignore json parse failure
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getHealth: () => request<HealthResponse>("/health"),

  getOverview: () => request<OverviewAnalyticsResponse>("/analytics/overview"),

  getModelInfo: () => request<ModelInfoResponse>("/model/info"),

  scoreTransaction: (payload: TransactionScoreRequest) =>
    request<TransactionScoreResponse>("/score", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  scoreBatchCsv: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<BatchScoreResponse>("/score/batch", {
      method: "POST",
      body: form,
    });
  },

  sampleBatchUrl: () => `${API_BASE}/score/batch/sample`,

  listCases: (params?: {
    decision?: string;
    status?: string;
    category?: string;
    search?: string;
    limit?: number;
  }) => {
    const qs = new URLSearchParams();
    if (params?.decision && params.decision !== "ALL") qs.set("decision", params.decision);
    if (params?.status && params.status !== "ALL") qs.set("status", params.status);
    if (params?.category && params.category !== "ALL") qs.set("category", params.category);
    if (params?.search) qs.set("search", params.search);
    if (params?.limit) qs.set("limit", String(params.limit));
    const query = qs.toString();
    return request<CaseListResponse>(`/cases${query ? `?${query}` : ""}`);
  },

  reviewCase: (
    caseId: number,
    payload: { status: ReviewStatus; analyst_name: string; notes: string }
  ) =>
    request<CaseItem>(`/cases/${caseId}/review`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
};
