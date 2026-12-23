import { FormEvent, useCallback, useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  AnalysisJobStatus,
  AnalyticsResponse,
  AskResponse,
  askReviews,
  buildIndex,
  fetchAnalysisStatus,
  fetchAnalytics,
  fetchHealth,
  fetchIndexStatus,
  fetchReviews,
  HealthResponse,
  importCsv,
  ImportReport,
  IndexStatus,
  ReviewFilters,
  ReviewsPageResponse,
  startAnalysisJob,
} from "./api";

const SENTIMENT_COLORS: Record<string, string> = {
  positive: "#16a34a",
  neutral: "#f59e0b",
  negative: "#dc2626",
};

const EMPTY_FILTERS: ReviewFilters = {
  product_id: "",
  rating: "",
  sentiment: "",
};

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [file, setFile] = useState<File | null>(null);
  const [replace, setReplace] = useState(false);
  const [importing, setImporting] = useState(false);
  const [importReport, setImportReport] = useState<ImportReport | null>(null);
  const [importError, setImportError] = useState<string | null>(null);

  const [job, setJob] = useState<AnalysisJobStatus | null>(null);
  const [jobError, setJobError] = useState<string | null>(null);

  const [indexStatus, setIndexStatus] = useState<IndexStatus | null>(null);
  const [buildingIndex, setBuildingIndex] = useState(false);
  const [indexError, setIndexError] = useState<string | null>(null);

  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [askResult, setAskResult] = useState<AskResponse | null>(null);
  const [askError, setAskError] = useState<string | null>(null);

  const [filters, setFilters] = useState<ReviewFilters>(EMPTY_FILTERS);
  const [page, setPage] = useState(1);

  const [analytics, setAnalytics] = useState<AnalyticsResponse | null>(null);
  const [reviewsPage, setReviewsPage] = useState<ReviewsPageResponse | null>(null);
  const [dataError, setDataError] = useState<string | null>(null);
  const [loadingData, setLoadingData] = useState(false);

  const refreshHealth = useCallback(async () => {
    try {
      setHealthError(null);
      setHealth(await fetchHealth());
    } catch (err) {
      setHealth(null);
      setHealthError(err instanceof Error ? err.message : "API unavailable");
    }
  }, []);

  const refreshData = useCallback(async (activeFilters: ReviewFilters, activePage: number) => {
    setLoadingData(true);
    setDataError(null);
    try {
      const [analyticsRes, reviewsRes] = await Promise.all([
        fetchAnalytics(activeFilters),
        fetchReviews(activeFilters, activePage),
      ]);
      setAnalytics(analyticsRes);
      setReviewsPage(reviewsRes);
    } catch (err) {
      setDataError(err instanceof Error ? err.message : "Failed to load dashboard data");
    } finally {
      setLoadingData(false);
    }
  }, []);

  const refreshIndexStatus = useCallback(async () => {
    try {
      setIndexStatus(await fetchIndexStatus());
    } catch {
      setIndexStatus(null);
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
    void refreshIndexStatus();
    void fetchAnalysisStatus()
      .then(setJob)
      .catch(() => {});
  }, [refreshHealth, refreshIndexStatus]);

  useEffect(() => {
    void refreshData(filters, page);
  }, [filters, page, refreshData]);

  // Poll analysis job while running and refresh dashboard when it finishes.
  useEffect(() => {
    if (job?.status !== "running") return;
    const timer = window.setInterval(() => {
      void fetchAnalysisStatus()
        .then((next) => {
          setJob(next);
          if (next.status !== "running") {
            void refreshHealth();
            void refreshData(filters, page);
          }
        })
        .catch((err) => {
          setJobError(err instanceof Error ? err.message : "Failed to poll job status");
        });
    }, 1000);
    return () => window.clearInterval(timer);
  }, [job?.status, filters, page, refreshData, refreshHealth]);

  const handleImport = async (event: FormEvent) => {
    event.preventDefault();
    if (!file) {
      setImportError("Please select a CSV file.");
      return;
    }
    setImporting(true);
    setImportError(null);
    setImportReport(null);
    try {
      const report = await importCsv(file, replace);
      setImportReport(report);
      setPage(1);
      await Promise.all([refreshHealth(), refreshIndexStatus(), refreshData(filters, 1)]);
    } catch (err) {
      setImportError(err instanceof Error ? err.message : "Import failed");
    } finally {
      setImporting(false);
    }
  };

  const handleAnalyze = async () => {
    setJobError(null);
    try {
      const started = await startAnalysisJob();
      setJob(started);
    } catch (err) {
      setJobError(err instanceof Error ? err.message : "Failed to start analysis");
    }
  };

  const handleBuildIndex = async () => {
    setBuildingIndex(true);
    setIndexError(null);
    try {
      const status = await buildIndex();
      setIndexStatus(status);
    } catch (err) {
      setIndexError(err instanceof Error ? err.message : "Failed to build index");
    } finally {
      setBuildingIndex(false);
    }
  };

  const handleAsk = async (event: FormEvent) => {
    event.preventDefault();
    const cleaned = question.trim();
    if (!cleaned) {
      setAskError("Please enter a question.");
      return;
    }
    setAsking(true);
    setAskError(null);
    setAskResult(null);
    try {
      const res = await askReviews(cleaned, 3);
      setAskResult(res);
    } catch (err) {
      setAskError(err instanceof Error ? err.message : "Failed to answer question");
    } finally {
      setAsking(false);
    }
  };

  const updateFilter = (key: keyof ReviewFilters, value: string) => {
    setFilters((prev) => ({ ...prev, [key]: value }));
    setPage(1);
  };

  const sentimentDonutData = analytics
    ? [
        { name: "Positive", key: "positive", value: analytics.sentiment_counts.positive },
        { name: "Neutral", key: "neutral", value: analytics.sentiment_counts.neutral },
        { name: "Negative", key: "negative", value: analytics.sentiment_counts.negative },
      ].filter((item) => item.value > 0)
    : [];

  const progressPct =
    job && job.total > 0 ? Math.min(100, Math.round((job.processed / job.total) * 100)) : 0;

  return (
    <main className="app-shell">
      <header className="header-bar">
        <h1>Local Review Analytics</h1>
        <span className={`status-pill ${health ? "ok" : healthError ? "err" : ""}`}>
          {health
            ? `API ok · ${health.review_count} reviews`
            : healthError
              ? `API error: ${healthError}`
              : "Checking API..."}
        </span>
      </header>

      <section className="controls-grid">
        <div className="card">
          <h2>Import Reviews CSV</h2>
          <form className="inline-form" onSubmit={handleImport}>
            <input
              type="file"
              accept=".csv,text/csv"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            />
            <label className="row-wrap" style={{ fontSize: "0.9rem" }}>
              <input
                type="checkbox"
                checked={replace}
                onChange={(e) => setReplace(e.target.checked)}
              />
              Replace existing dataset in one transaction
            </label>
            <button type="submit" disabled={importing || job?.status === "running"} style={{ width: "fit-content" }}>
              {importing ? "Importing..." : "Upload & Import"}
            </button>
          </form>
          {importError && <p className="error-text">{importError}</p>}
          {importReport && (
            <p className="muted" style={{ marginTop: "0.6rem" }}>
              Imported: <strong>{importReport.accepted}</strong> accepted,{" "}
              <strong>{importReport.rejected}</strong> rejected ({importReport.total_in_db} total in DB).
            </p>
          )}
        </div>

        <div className="card">
          <h2>Sentiment Analysis</h2>
          <p className="muted" style={{ marginBottom: "0.65rem" }}>
            Model: <code>{health?.model_id ?? "cardiffnlp/twitter-roberta-base-sentiment-latest"}</code>
          </p>
          <div className="row-wrap">
            <button
              type="button"
              onClick={handleAnalyze}
              disabled={job?.status === "running" || (health?.review_count ?? 0) === 0}
            >
              {job?.status === "running" ? "Analyzing..." : "Analyze Reviews"}
            </button>
            {job && job.status !== "idle" && (
              <span className={`badge ${job.status === "failed" ? "negative" : job.status === "completed" ? "positive" : "neutral"}`}>
                {job.status}
              </span>
            )}
          </div>
          {jobError && <p className="error-text">{jobError}</p>}
          {job && job.status !== "idle" && (
            <div style={{ marginTop: "0.65rem" }}>
              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{ width: `${job.status === "completed" ? 100 : progressPct}%` }}
                />
              </div>
              <p className="muted">
                Processed <strong>{job.processed}</strong> / <strong>{job.total}</strong> · Skipped{" "}
                <strong>{job.skipped}</strong> unchanged
              </p>
              {job.status === "failed" && job.error && (
                <p className="error-text">Error: {job.error}</p>
              )}
            </div>
          )}
        </div>

        <div className="card">
          <h2>Search Index (RAG)</h2>
          <p className="muted" style={{ marginBottom: "0.65rem" }}>
            Embedding: <code>{health?.embedding_model_id ?? "sentence-transformers/all-MiniLM-L6-v2"}</code>
          </p>
          <div className="row-wrap">
            <button
              type="button"
              onClick={handleBuildIndex}
              disabled={buildingIndex || job?.status === "running"}
            >
              {buildingIndex
                ? "Building..."
                : indexStatus?.exists
                  ? "Rebuild Index"
                  : "Build Index"}
            </button>
            {indexStatus && (
              <span
                className={`badge ${
                  indexStatus.is_stale ? "neutral" : "positive"
                }`}
              >
                {indexStatus.is_stale ? indexStatus.reason ?? "stale" : "ready"}
              </span>
            )}
          </div>
          {indexError && <p className="error-text">{indexError}</p>}
          {indexStatus && (
            <p className="muted" style={{ marginTop: "0.6rem" }}>
              Indexed: <strong>{indexStatus.review_count}</strong> / {indexStatus.current_review_count} reviews ·{" "}
              <strong>{indexStatus.chunk_count}</strong> chunks
            </p>
          )}
        </div>
      </section>

      <section className="card">
        <h2>Ask Reviews</h2>
        <form className="row-wrap" onSubmit={handleAsk}>
          <input
            type="text"
            className="ask-input"
            placeholder="e.g. What do shoppers say about fit or fabric quality?"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
          />
          <button
            type="submit"
            disabled={asking || !indexStatus?.exists || indexStatus?.is_stale}
          >
            {asking ? "Asking..." : "Ask"}
          </button>
        </form>
        {indexStatus && (!indexStatus.exists || indexStatus.is_stale) && (
          <p className="muted" style={{ marginTop: "0.5rem" }}>
            Build or rebuild the search index to enable grounded Q&amp;A.
          </p>
        )}
        {askError && <p className="error-text">{askError}</p>}

        {askResult && (
          <div className="answer-box">
            <div className="row-wrap" style={{ marginBottom: "0.45rem" }}>
              <span
                className={`badge ${
                  askResult.status === "ok"
                    ? "positive"
                    : askResult.status === "generation_failed"
                      ? "negative"
                      : "neutral"
                }`}
              >
                {askResult.status}
              </span>
              <span className="muted">Model: {askResult.model}</span>
              {askResult.cited_review_ids.length > 0 && (
                <span className="muted">
                  Cited: {askResult.cited_review_ids.join(", ")}
                </span>
              )}
            </div>

            {askResult.answer && <p style={{ margin: "0.35rem 0" }}>{askResult.answer}</p>}
            {askResult.error && <p className="error-text">Error: {askResult.error}</p>}
            {askResult.warnings.map((warn, idx) => (
              <p key={idx} className="muted" style={{ color: "#92400e", marginTop: "0.25rem" }}>
                Warning: {warn}
              </p>
            ))}

            {askResult.evidence.length > 0 && (
              <div className="source-grid">
                {askResult.evidence.map((src) => {
                  const isCited = askResult.cited_review_ids.includes(src.review_id);
                  return (
                    <article
                      key={src.chunk_id}
                      className={`source-card ${isCited ? "cited" : ""}`}
                    >
                      <div className="row-wrap" style={{ justifyContent: "space-between", marginBottom: "0.35rem" }}>
                        <code>{src.review_id}</code>
                        <span className="muted">dist {src.distance.toFixed(3)}</span>
                      </div>
                      <p className="muted" style={{ marginBottom: "0.35rem" }}>
                        Product {src.product_id}
                        {src.rating !== null ? ` · ${src.rating}/5` : ""}
                        {src.sentiment_label ? ` · ${src.sentiment_label}` : ""}
                      </p>
                      <p style={{ margin: 0 }}>{src.excerpt}</p>
                    </article>
                  );
                })}
              </div>
            )}
          </div>
        )}
      </section>

      <section className="card">
        <div className="row-wrap" style={{ justifyContent: "space-between" }}>
          <h2 style={{ margin: 0 }}>Filters</h2>
          <div className="row-wrap">
            <select
              aria-label="Filter by product"
              value={filters.product_id}
              onChange={(e) => updateFilter("product_id", e.target.value)}
            >
              <option value="">All products</option>
              {(analytics?.products ?? []).map((pid) => (
                <option key={pid} value={pid}>
                  Product {pid}
                </option>
              ))}
            </select>

            <select
              aria-label="Filter by rating"
              value={filters.rating}
              onChange={(e) => updateFilter("rating", e.target.value)}
            >
              <option value="">All ratings</option>
              {[5, 4, 3, 2, 1].map((r) => (
                <option key={r} value={String(r)}>
                  {r} star{r > 1 ? "s" : ""}
                </option>
              ))}
            </select>

            <select
              aria-label="Filter by sentiment"
              value={filters.sentiment}
              onChange={(e) => updateFilter("sentiment", e.target.value)}
            >
              <option value="">All sentiments</option>
              <option value="positive">Positive</option>
              <option value="neutral">Neutral</option>
              <option value="negative">Negative</option>
              <option value="unanalyzed">Unanalyzed</option>
            </select>

            <button
              type="button"
              className="secondary"
              onClick={() => {
                setFilters(EMPTY_FILTERS);
                setPage(1);
              }}
            >
              Reset
            </button>
          </div>
        </div>
        {dataError && <p className="error-text">{dataError}</p>}
      </section>

      <section className="kpi-grid">
        <div className="card">
          <div className="kpi-label">Total Reviews</div>
          <div className="kpi-value">{analytics ? analytics.total_reviews : "—"}</div>
        </div>
        <div className="card">
          <div className="kpi-label">Analyzed Reviews</div>
          <div className="kpi-value">{analytics ? analytics.analyzed_reviews : "—"}</div>
        </div>
        <div className="card">
          <div className="kpi-label">Average Rating</div>
          <div className="kpi-value">
            {analytics?.average_rating !== null && analytics?.average_rating !== undefined
              ? `${analytics.average_rating.toFixed(2)} / 5`
              : "—"}
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">Positive % (of analyzed)</div>
          <div className="kpi-value">
            {analytics && analytics.analyzed_reviews > 0
              ? `${analytics.sentiment_percentages.positive.toFixed(1)}%`
              : "—"}
          </div>
        </div>
      </section>

      <section className="charts-grid">
        <div className="card">
          <h2>Sentiment Distribution</h2>
          {sentimentDonutData.length === 0 ? (
            <div className="empty-state">No analyzed reviews yet.</div>
          ) : (
            <div className="chart-box">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={sentimentDonutData}
                    dataKey="value"
                    nameKey="name"
                    innerRadius={55}
                    outerRadius={88}
                    paddingAngle={2}
                  >
                    {sentimentDonutData.map((entry) => (
                      <Cell key={entry.key} fill={SENTIMENT_COLORS[entry.key]} />
                    ))}
                  </Pie>
                  <Tooltip
                    formatter={(value: number, name: string) => {
                      const pct =
                        analytics && analytics.analyzed_reviews > 0
                          ? ((value / analytics.analyzed_reviews) * 100).toFixed(1)
                          : "0.0";
                      return [`${value} (${pct}%)`, name];
                    }}
                  />
                  <Legend />
                </PieChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="card">
          <h2>Rating Distribution</h2>
          {!analytics || analytics.total_reviews === 0 ? (
            <div className="empty-state">Import reviews to see ratings.</div>
          ) : (
            <div className="chart-box">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={analytics.rating_distribution}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="rating" />
                  <YAxis allowDecimals={false} />
                  <Tooltip />
                  <Bar dataKey="count" name="Reviews" fill="#2563eb" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="card">
          <h2>Product Breakdown (Top 15)</h2>
          {!analytics || analytics.product_breakdown.length === 0 ? (
            <div className="empty-state">No matching products.</div>
          ) : (
            <div className="chart-box">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={analytics.product_breakdown}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="product_id" />
                  <YAxis allowDecimals={false} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="positive_count" name="Positive" stackId="a" fill="#16a34a" />
                  <Bar dataKey="neutral_count" name="Neutral" stackId="a" fill="#f59e0b" />
                  <Bar dataKey="negative_count" name="Negative" stackId="a" fill="#dc2626" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </section>

      <section className="card">
        <h2>Reviews</h2>
        {loadingData && !reviewsPage ? (
          <div className="empty-state">Loading reviews...</div>
        ) : !reviewsPage || reviewsPage.items.length === 0 ? (
          <div className="empty-state">No reviews match the current view.</div>
        ) : (
          <>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Product</th>
                    <th>Rating</th>
                    <th>Sentiment</th>
                    <th>Confidence</th>
                    <th>Review</th>
                    <th>Date</th>
                  </tr>
                </thead>
                <tbody>
                  {reviewsPage.items.map((item) => (
                    <tr key={item.review_id}>
                      <td>{item.product_id}</td>
                      <td>{item.rating} / 5</td>
                      <td>
                        {item.sentiment_label ? (
                          <span className={`badge ${item.sentiment_label}`}>
                            {item.sentiment_label}
                          </span>
                        ) : (
                          <span className="badge">unanalyzed</span>
                        )}
                      </td>
                      <td>
                        {item.sentiment_confidence !== null
                          ? `${(item.sentiment_confidence * 100).toFixed(1)}%`
                          : "—"}
                      </td>
                      <td style={{ minWidth: 240 }}>{item.review_text}</td>
                      <td>{item.review_date ?? "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="pagination">
              <span className="muted">
                Page {reviewsPage.page} of {reviewsPage.total_pages} ({reviewsPage.total} reviews)
              </span>
              <div className="row-wrap">
                <button
                  type="button"
                  className="secondary"
                  disabled={reviewsPage.page <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                >
                  Previous
                </button>
                <button
                  type="button"
                  className="secondary"
                  disabled={reviewsPage.page >= reviewsPage.total_pages}
                  onClick={() => setPage((p) => p + 1)}
                >
                  Next
                </button>
              </div>
            </div>
          </>
        )}
      </section>
    </main>
  );
}
