// All backend API calls live here so components stay simple and easy to test.
// Set VITE_USE_MOCK=true in frontend/.env.local to preview with sample data.

export const USE_MOCK = import.meta.env.VITE_USE_MOCK === "true";

// Empty base uses the Vite /api proxy -> http://127.0.0.1:8000 in dev.
const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

// Fresh in-memory session ID per application load so old SQLite/Chroma datasets
// never appear in a new session, while saved session folders stay intact on disk.
function generateSessionId() {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID().replace(/-/g, "");
  }
  return `sess_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
}

let activeSessionId = generateSessionId();

export function resetDatasetSession() {
  activeSessionId = generateSessionId();
  return activeSessionId;
}

export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

function formatErrorMessage(status, fallback) {
  if (status === 429) {
    return "Too many questions, wait a moment.";
  }
  if (status === 502 || status === 503 || status === 504) {
    return "The backend service is temporarily unavailable. Please retry.";
  }
  return fallback || `Request failed (HTTP ${status})`;
}

async function requestJson(path, options = {}) {
  const headers = {
    ...(options.headers || {}),
    "X-Session-Id": activeSessionId,
  };
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, { ...options, headers });
  } catch {
    throw new ApiError("Cannot reach the API server. Make sure the backend is running.", 0);
  }

  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    const detail = payload?.detail || payload?.message || "";
    throw new ApiError(formatErrorMessage(response.status, detail), response.status);
  }
  return payload;
}

// Rewrites backend review ID citations like [rev_abc123] into positional [1], [2] badges.
function normalizeCitations(answerText, evidenceList) {
  if (!answerText) return "";
  let normalized = answerText;
  evidenceList.forEach((item, index) => {
    const num = index + 1;
    const escaped = String(item.review_id).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    normalized = normalized.replace(new RegExp(`\\[${escaped}\\]`, "g"), `[${num}]`);
  });
  return normalized;
}

// -----------------------------
// Mock dataset for screenshot/demo mode (VITE_USE_MOCK=true)
// -----------------------------
const MOCK_DELAY = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

const MOCK_PRODUCTS = [
  { ProductId: "1077", positive: 142, neutral: 24, negative: 14, total: 180, pct_positive: 78.9 },
  { ProductId: "1095", positive: 112, neutral: 32, negative: 16, total: 160, pct_positive: 70.0 },
  { ProductId: "1080", positive: 84, neutral: 36, negative: 22, total: 142, pct_positive: 59.2 },
  { ProductId: "862", positive: 64, neutral: 28, negative: 28, total: 120, pct_positive: 53.3 },
  { ProductId: "1022", positive: 48, neutral: 26, negative: 41, total: 115, pct_positive: 41.7 },
];

const MOCK_TRENDS = [
  { period: "2024Q1", positive: 72, neutral: 24, negative: 18 },
  { period: "2024Q2", positive: 91, neutral: 29, negative: 21 },
  { period: "2024Q3", positive: 86, neutral: 31, negative: 27 },
  { period: "2024Q4", positive: 109, neutral: 34, negative: 24 },
  { period: "2025Q1", positive: 92, neutral: 28, negative: 31 },
];

const MOCK_SOURCES = [
  {
    id: "rev_9377950f909f1a72",
    text: "Great fit and soft fabric! Wore it all day to work and received multiple compliments. Stitching held up perfectly after two gentle washes.",
    meta: { product: "1077", sentiment: "positive", year: "2025", rating: 5, distance: 0.24 },
  },
  {
    id: "rev_b33d3fd0b6e0137f",
    text: "Nice color, slightly thin material so you may want a layering tank underneath. Overall comfortable and arrives neatly folded.",
    meta: { product: "1080", sentiment: "neutral", year: "2024", rating: 4, distance: 0.39 },
  },
  {
    id: "rev_448ac70d60f8c1d7",
    text: "Shipping took longer than expected and the sizing ran half a size small across the shoulders. Soft texture, though.",
    meta: { product: "1022", sentiment: "negative", year: "2025", rating: 2, distance: 0.44 },
  },
];

// -----------------------------
// Public API functions
// -----------------------------

export async function getHealth() {
  if (USE_MOCK) {
    await MOCK_DELAY(150);
    return {
      status: "ok",
      database: "ok",
      review_count: 717,
      model_id: "cardiffnlp/twitter-roberta-base-sentiment-latest",
      embedding_model_id: "sentence-transformers/all-MiniLM-L6-v2",
    };
  }
  return requestJson("/api/health");
}

// Adapts GET /api/analytics -> { total, analyzed, counts, percentages, products }
export async function getStats(product = "") {
  if (USE_MOCK) {
    await MOCK_DELAY(280);
    const list = product
      ? MOCK_PRODUCTS.filter((p) => p.ProductId === product)
      : MOCK_PRODUCTS;
    const positive = list.reduce((s, p) => s + p.positive, 0);
    const neutral = list.reduce((s, p) => s + p.neutral, 0);
    const negative = list.reduce((s, p) => s + p.negative, 0);
    const total = positive + neutral + negative;
    return {
      total,
      analyzed: total,
      averageRating: product === "1022" ? 3.1 : 4.2,
      counts: { positive, neutral, negative },
      percentages: {
        positive: total ? Number(((positive / total) * 100).toFixed(1)) : 0,
        neutral: total ? Number(((neutral / total) * 100).toFixed(1)) : 0,
        negative: total ? Number(((negative / total) * 100).toFixed(1)) : 0,
      },
      productList: MOCK_PRODUCTS.map((p) => p.ProductId),
    };
  }

  const query = product ? `?product_id=${encodeURIComponent(product)}` : "";
  const data = await requestJson(`/api/analytics${query}`);
  return {
    total: data.total_reviews,
    analyzed: data.analyzed_reviews,
    averageRating: data.average_rating,
    counts: data.sentiment_counts,
    percentages: data.sentiment_percentages,
    productList: data.products || [],
  };
}

// Fetches sentiment trends over time from GET /api/trends.
export async function getTrends(product = "") {
  if (USE_MOCK) {
    await MOCK_DELAY(320);
    if (!product) return MOCK_TRENDS;
    const factor = product === "1077" ? 0.35 : product === "1022" ? 0.22 : 0.28;
    return MOCK_TRENDS.map((row) => ({
      period: row.period,
      positive: Math.max(2, Math.round(row.positive * factor)),
      neutral: Math.max(1, Math.round(row.neutral * factor)),
      negative: Math.max(1, Math.round(row.negative * factor)),
    }));
  }
  const query = product ? `?product_id=${encodeURIComponent(product)}` : "";
  return requestJson(`/api/trends${query}`);
}

// Adapts GET /api/analytics product_breakdown -> [{ ProductId, positive, neutral, negative, total, pct_positive }]
export async function getProducts() {
  if (USE_MOCK) {
    await MOCK_DELAY(300);
    return MOCK_PRODUCTS;
  }

  const data = await requestJson("/api/analytics");
  return (data.product_breakdown || [])
    .map((p) => ({
      ProductId: String(p.product_id),
      positive: p.positive_count,
      neutral: p.neutral_count,
      negative: p.negative_count,
      total: p.review_count,
      pct_positive: p.positive_pct,
    }))
    .sort((a, b) => b.pct_positive - a.pct_positive || b.total - a.total);
}

// Adapts POST /api/ask ({ question, k: 3 }) -> { answer, sources, status, warnings, error }
export async function askReviews(question, product = "") {
  if (USE_MOCK) {
    await MOCK_DELAY(950);
    const sources = product
      ? MOCK_SOURCES.filter((s) => s.meta.product === product)
      : MOCK_SOURCES;
    const picked = sources.length > 0 ? sources : MOCK_SOURCES.slice(0, 2);
    return {
      status: "ok",
      answer:
        `Customers praise the soft fabric and comfortable fit [1]. ` +
        `Some reviewers note the material is slightly thin and recommend layering [2]. ` +
        (picked[2]
          ? `A smaller group mentions slower shipping and sizing running slightly small [3].`
          : ""),
      sources: picked.map((s, i) => ({ ...s, number: i + 1 })),
      warnings: [],
      error: null,
      model: "mock-mode",
    };
  }

  // Note: the existing backend /api/ask searches across all indexed reviews globally.
  const data = await requestJson("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, k: 3 }),
  });

  const evidence = Array.isArray(data.evidence) ? data.evidence : [];
  const sources = evidence.map((ev, index) => ({
    number: index + 1,
    id: ev.review_id,
    text: ev.excerpt,
    meta: {
      product: ev.product_id,
      sentiment: ev.sentiment_label || "unanalyzed",
      rating: ev.rating,
      year: null,
      distance: ev.distance,
    },
  }));

  return {
    status: data.status,
    answer: normalizeCitations(data.answer, evidence),
    sources,
    warnings: data.warnings || [],
    error: data.error || null,
    model: data.model || "",
  };
}

// Existing workflow controls (CSV upload, sentiment analysis job, Chroma index build)
export async function importReviewsCsv(file, replace = false) {
  if (USE_MOCK) {
    await MOCK_DELAY(600);
    return { total_rows: 12, accepted: 10, rejected: 2, total_in_db: 727 };
  }
  const formData = new FormData();
  formData.append("file", file);
  formData.append("replace", String(replace));
  return requestJson("/api/reviews/import", { method: "POST", body: formData });
}

export async function startAnalysis() {
  if (USE_MOCK) {
    await MOCK_DELAY(250);
    return { status: "completed", total: 10, processed: 10, skipped: 717, error: null };
  }
  return requestJson("/api/analysis/start", { method: "POST" });
}

export async function getAnalysisStatus() {
  if (USE_MOCK) {
    return { status: "idle", total: 0, processed: 0, skipped: 0, error: null };
  }
  return requestJson("/api/analysis/status");
}

export async function getIndexStatus() {
  if (USE_MOCK) {
    return {
      exists: true,
      is_stale: false,
      reason: null,
      review_count: 717,
      current_review_count: 717,
      chunk_count: 842,
    };
  }
  return requestJson("/api/index/status");
}

export async function buildSearchIndex() {
  if (USE_MOCK) {
    await MOCK_DELAY(700);
    return {
      exists: true,
      is_stale: false,
      reason: null,
      review_count: 717,
      current_review_count: 717,
      chunk_count: 842,
    };
  }
  return requestJson("/api/index/build", { method: "POST" });
}
