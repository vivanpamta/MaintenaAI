import { fetchJson } from "./client";

export function getMachinesList({ machineType = null, signal } = {}) {
  const params = new URLSearchParams();
  if (machineType) {
    params.set("machine_type", machineType);
  }
  const query = params.toString();
  return fetchJson(query ? `/api/machines?${query}` : "/api/machines", { signal });
}

export function getMachineDetail(machineId, { signal } = {}) {
  return fetchJson(`/api/machines/${machineId}`, { signal });
}
