export type Decision = "APPROVE" | "CHALLENGE" | "BLOCK";
export type RiskBand = "Low" | "Medium" | "High" | "Critical";
export type ReviewStatus = "open" | "confirmed_fraud" | "false_positive" | "escalated";

export interface ShapDriver {
  feature: string;
  label: string;
  value: string | number;
  shap_value: number;
  impact: "increases_risk" | "decreases_risk";
}

export interface TransactionScoreRequest {
  transaction_id?: string;
  merchant_name: string;
  category: string;
  amt: number;
  trans_hour: number;
  day_of_week: number;
  geo_distance_km: number;
  city: string;
  state: string;
  city_pop: number;
  cardholder_age: number;
  gender: "M" | "F";
  tx_count_1h: number;
  tx_count_24h: number;
  time_since_last_tx_min: number;
  amt_to_card_avg_ratio?: number;
  persist: boolean;
}

export interface TransactionScoreResponse {
  id: number | null;
  transaction_id: string;
  merchant_name: string;
  category: string;
  amt: number;
  fraud_probability: number;
  risk_band: RiskBand;
  decision: Decision;
  policy_reasons: string[];
  shap_drivers: ShapDriver[];
  engineered_features: Record<string, string | number>;
  threshold_used: number;
  latency_ms: number;
  created_at: string;
}

export interface AnalystReview {
  status: ReviewStatus;
  analyst_name: string;
  notes: string;
  reviewed_at: string | null;
}

export interface CaseItem {
  id: number;
  transaction_id: string;
  merchant_name: string;
  category: string;
  amt: number;
  trans_hour: number;
  day_of_week: number;
  geo_distance_km: number;
  city: string;
  state: string;
  tx_count_1h: number;
  tx_count_24h: number;
  time_since_last_tx_min: number;
  amt_to_card_avg_ratio: number;
  fraud_probability: number;
  risk_band: RiskBand;
  decision: Decision;
  policy_reasons: string[];
  shap_drivers: ShapDriver[];
  source: string;
  created_at: string;
  review: AnalystReview;
}

export interface CaseListResponse {
  total: number;
  items: CaseItem[];
}

export interface BatchRowResult {
  transaction_id: string;
  merchant_name: string;
  category: string;
  amt: number;
  fraud_probability: number;
  risk_band: RiskBand;
  decision: Decision;
  top_driver: string;
}

export interface BatchScoreResponse {
  filename: string;
  total_rows: number;
  blocked_count: number;
  challenged_count: number;
  approved_count: number;
  avg_fraud_probability: number;
  total_exposure_usd: number;
  flagged_exposure_usd: number;
  results: BatchRowResult[];
  csv_download: string;
}

export interface CategoryMetric {
  category: string;
  total: number;
  flagged: number;
  avg_risk_pct: number;
  total_amount: number;
}

export interface OverviewAnalyticsResponse {
  total_transactions: number;
  blocked_count: number;
  challenged_count: number;
  approved_count: number;
  open_cases: number;
  confirmed_fraud_cases: number;
  false_positive_cases: number;
  total_volume_usd: number;
  prevented_fraud_usd: number;
  avg_latency_ms: number;
  decision_breakdown: { decision: string; count: number }[];
  category_metrics: CategoryMetric[];
  risk_histogram: { bucket: string; count: number }[];
  recent_alerts: CaseItem[];
}

export interface ModelComparisonRow {
  model: string;
  roc_auc: number;
  pr_auc: number;
  precision: number;
  recall: number;
  f1: number;
  tuned_threshold: number;
}

export interface ThresholdCurvePoint {
  threshold: number;
  precision: number;
  recall: number;
  f1: number;
  flagged_rate: number;
}

export interface ModelInfoResponse {
  model_name: string;
  trained_at: string;
  dataset_source: string;
  threshold: number;
  review_threshold: number;
  block_threshold: number;
  dataset_stats: {
    train_rows: number;
    test_rows: number;
    total_rows: number;
    train_fraud_rate_pct: number;
    test_fraud_rate_pct: number;
    categories: string[];
  };
  test_metrics: {
    roc_auc: number;
    pr_auc: number;
    precision: number;
    recall: number;
    f1: number;
    false_positive_rate: number;
    confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
  };
  comparison_table: ModelComparisonRow[];
  global_feature_importance: { feature: string; label: string; importance: number }[];
  threshold_curve: ThresholdCurvePoint[];
}

export interface HealthResponse {
  status: string;
  version: string;
  model_loaded: boolean;
  model_name: string | null;
  database_ok: boolean;
}
