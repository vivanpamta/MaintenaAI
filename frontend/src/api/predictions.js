import { fetchJson } from "./client";

export function getPredictionsList({
  machineId = null,
  predictedLabel = null,
  page = 1,
  pageSize = 20,
  signal,
} = {}) {
  const params = new URLSearchParams({
    page: String(page),
    page_size: String(pageSize),
  });
  if (machineId !== null && machineId !== "") {
    params.set("machine_id", String(machineId));
  }
  if (predictedLabel !== null && predictedLabel !== "") {
    params.set("predicted_label", String(predictedLabel));
  }
  return fetchJson(`/api/predictions?${params.toString()}`, { signal });
}

export function getPredictionDetail(predictionId, { signal } = {}) {
  return fetchJson(`/api/predictions/${predictionId}`, { signal });
}
