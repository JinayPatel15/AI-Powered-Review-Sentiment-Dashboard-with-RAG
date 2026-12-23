export interface HealthResponse {
  status: string;
  database: string;
  review_count: number;
  model_id: string;
  embedding_model_id: string;
}

export interface IndexStatus {
  exists: boolean;
  is_stale: boolean;
  reason: "not_built" | "model_changed" | "dataset_changed" | null;
  model_id: string | null;
  expected_model_id: string;
  review_count: number;
  current_review_count: number;
  chunk_count: number;
  built_at: string | null;
}

export interface AskEvidence {
  review_id: string;
  chunk_id: string;
  product_id: string;
  rating: number | null;
  sentiment_label: string | null;
  excerpt: string;
  distance: number;
}

export interface AskResponse {
  question: string;
  status: "ok" | "insufficient_evidence" | "no_api_key" | "generation_failed" | "no_evidence";
  answer: string | null;
  sufficient_evidence: boolean;
  cited_review_ids: string[];
  invalid_cited_ids: string[];
  warnings: string[];
  error: string | null;
  model: string;
  evidence: AskEvidence[];
}

export interface ImportReport {
  total_rows: number;
  accepted: number;
  rejected: number;
  replaced: boolean;
  inserted_in_db: number;
  total_in_db: number;
  rejected_breakdown: Record<string, number>;
}

export interface AnalysisJobStatus {
  status: "idle" | "running" | "completed" | "failed";
  model_id: string | null;
  total_reviews: number;
  total: number;
  processed: number;
  skipped: number;
  error: string | null;
  started_at: string | null;
  finished_at: string | null;
}

export interface ProductBreakdown {
  product_id: string;
  review_count: number;
  analyzed_count: number;
  average_rating: number | null;
  positive_count: number;
  neutral_count: number;
  negative_count: number;
  positive_pct: number;
}

export interface AnalyticsResponse {
  total_reviews: number;
  analyzed_reviews: number;
  unanalyzed_reviews: number;
  average_rating: number | null;
  sentiment_counts: {
    positive: number;
    neutral: number;
    negative: number;
  };
  sentiment_percentages: {
    positive: number;
    neutral: number;
    negative: number;
  };
  rating_distribution: Array<{ rating: number; count: number }>;
  product_breakdown: ProductBreakdown[];
  products: string[];
}

export interface ReviewItem {
  review_id: string;
  product_id: string;
  review_text: string;
  rating: number;
  review_date: string | null;
  sentiment_label: string | null;
  sentiment_confidence: number | null;
  sentiment_model_id: string | null;
  analyzed_at: string | null;
}

export interface ReviewsPageResponse {
  items: ReviewItem[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface ReviewFilters {
  product_id: string;
  rating: string;
  sentiment: string;
}

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.replace(/\/$/, "") || "http://localhost:8000";

async function parseJson<T>(res: Response): Promise<T> {
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data?.detail || `Request failed (HTTP ${res.status})`);
  }
  return data as T;
}

function buildFilterParams(filters: ReviewFilters): URLSearchParams {
  const params = new URLSearchParams();
  if (filters.product_id) params.set("product_id", filters.product_id);
  if (filters.rating) params.set("rating", filters.rating);
  if (filters.sentiment) params.set("sentiment", filters.sentiment);
  return params;
}

export async function fetchHealth(): Promise<HealthResponse> {
  return parseJson<HealthResponse>(await fetch(`${API_BASE_URL}/api/health`));
}

export async function importCsv(file: File, replace: boolean): Promise<ImportReport> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("replace", String(replace));
  return parseJson<ImportReport>(
    await fetch(`${API_BASE_URL}/api/reviews/import`, { method: "POST", body: formData }),
  );
}

export async function startAnalysisJob(): Promise<AnalysisJobStatus> {
  return parseJson<AnalysisJobStatus>(
    await fetch(`${API_BASE_URL}/api/analysis/start`, { method: "POST" }),
  );
}

export async function fetchAnalysisStatus(): Promise<AnalysisJobStatus> {
  return parseJson<AnalysisJobStatus>(await fetch(`${API_BASE_URL}/api/analysis/status`));
}

export async function fetchAnalytics(filters: ReviewFilters): Promise<AnalyticsResponse> {
  const qs = buildFilterParams(filters).toString();
  return parseJson<AnalyticsResponse>(
    await fetch(`${API_BASE_URL}/api/analytics${qs ? `?${qs}` : ""}`),
  );
}

export async function fetchReviews(
  filters: ReviewFilters,
  page: number,
  pageSize = 15,
): Promise<ReviewsPageResponse> {
  const params = buildFilterParams(filters);
  params.set("page", String(page));
  params.set("page_size", String(pageSize));
  return parseJson<ReviewsPageResponse>(
    await fetch(`${API_BASE_URL}/api/reviews?${params.toString()}`),
  );
}

export async function fetchIndexStatus(): Promise<IndexStatus> {
  return parseJson<IndexStatus>(await fetch(`${API_BASE_URL}/api/index/status`));
}

export async function buildIndex(): Promise<IndexStatus> {
  return parseJson<IndexStatus>(
    await fetch(`${API_BASE_URL}/api/index/build`, { method: "POST" }),
  );
}

export async function askReviews(question: string, k = 3): Promise<AskResponse> {
  return parseJson<AskResponse>(
    await fetch(`${API_BASE_URL}/api/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, k }),
    }),
  );
}
