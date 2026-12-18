import { fetchJson } from "./client";

export function getMachines({ signal } = {}) {
  return fetchJson("/api/machines", { signal });
}

export function getReferenceMetadata({ signal } = {}) {
  return fetchJson("/api/reference", { signal });
}

export function submitPrediction(payload, { signal } = {}) {
  return fetchJson("/api/predict", {
    method: "POST",
    signal,
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
  });
}
