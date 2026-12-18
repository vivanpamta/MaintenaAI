import { fetchJson } from "./client";

export function getAnalyticsSummary({ signal } = {}) {
  return fetchJson("/api/analytics/summary", { signal });
}

export function getPredictionTrends(days = 14, { signal } = {}) {
  const params = new URLSearchParams({ days: String(days) });
  return fetchJson(`/api/analytics/trends?${params.toString()}`, { signal });
}

export function getMachineAnalytics({ signal } = {}) {
  return fetchJson("/api/analytics/machines", { signal });
}

export function getLatestPredictions(limit = 5, { signal } = {}) {
  const params = new URLSearchParams({ page: "1", page_size: String(limit) });
  return fetchJson(`/api/predictions?${params.toString()}`, { signal });
}
