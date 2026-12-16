// Read-only client for the research API. Responses are cached by URL for the session: the
// artifacts are frozen, so a response never changes while the server runs.
import { ApiError } from "./errors.js";

const cache = new Map();

function url(path, params) {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params || {})) {
    if (v === null || v === undefined || v === "") continue;
    (Array.isArray(v) ? v : [v]).forEach((x) => q.append(k, x));
  }
  const s = q.toString();
  return s ? `${path}?${s}` : path;
}

/** GET a JSON endpoint. Rejects with ApiError (status 0 when the server is unreachable). */
export function get(path, params, { signal } = {}) {
  const key = url(path, params);
  if (!cache.has(key)) {
    const p = fetch(key, { headers: { Accept: "application/json" } })
      .then(async (r) => {
        let body = null;
        try { body = await r.json(); } catch { /* non-JSON error page */ }
        if (!r.ok) throw new ApiError(r.status, body && body.detail ? body.detail : r.statusText, key);
        return body;
      })
      .catch((e) => {
        cache.delete(key); // never cache a failure
        throw e instanceof ApiError ? e : new ApiError(0, e.message, key);
      });
    cache.set(key, p);
  }
  const p = cache.get(key);
  if (!signal) return p;
  return new Promise((resolve, reject) => {
    if (signal.aborted) return reject(new DOMException("aborted", "AbortError"));
    signal.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")), { once: true });
    p.then(resolve, reject);
  });
}

/** Every page of a paginated endpoint (limit 10,000 per page). */
export async function getAll(path, params, opts) {
  const first = await get(path, { ...params, limit: 10000, offset: 0 }, opts);
  const items = [...first.items];
  let next = first.next_offset;
  while (next !== null && next !== undefined) {
    const page = await get(path, { ...params, limit: 10000, offset: next }, opts);
    items.push(...page.items);
    next = page.next_offset;
  }
  return { ...first, items, returned: items.length };
}

export const endpoints = {
  health: (period) => get("/health", { period }),
  experiments: (period) => get("/experiments", { period }),
  assets: (period) => get("/assets", { period }),
  models: (period) => get("/models", { period }),
  findings: (period, o) => get("/findings", { period }, o),
  provenance: (period, o) => get("/provenance", { period }, o),
  integrity: (period, o) => get("/provenance/integrity", { period }, o),
  metrics: (period, view, asset, o, role) => get("/models/metrics", { period, view, asset, role }, o),
  coverage: (period, view, o) => get("/models/coverage", { period, view }, o),
  backtestSummary: (period, view, o) => get("/backtest/summary", { period, view }, o),
  sensitivity: (period, view, o) => get("/backtest/sensitivity", { period, view }, o),
  backtestReturns: (period, view, series, o) => getAll("/backtest/returns", { period, view, series }, o),
  varCoverage: (period, view, method, o, role) => get("/risk/var/coverage", { period, view, method, role }, o),
  varCuts: (period, view, asset, method, o, role) => get("/risk/var/cuts", { period, view, asset, method, role }, o),
  varSeries: (period, view, asset, model, method, o) =>
    getAll(`/risk/var/${encodeURIComponent(asset)}`, { period, view, model: method === "hs" ? null : model, method }, o),
  forecasts: (period, experiment, asset, model, o) =>
    getAll(`/forecasts/${encodeURIComponent(asset)}`, { period, experiment, model }, o),
};
