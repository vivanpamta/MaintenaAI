import { apiUrl } from "./config";

export class ApiError extends Error {
  constructor(message, status, detail = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

function extractErrorMessage(payload, status) {
  if (!payload) {
    return `Request failed with status ${status}`;
  }
  if (typeof payload.detail === "string") {
    return payload.detail;
  }
  if (Array.isArray(payload.detail) && payload.detail.length > 0) {
    return payload.detail
      .map((err) => {
        const field = Array.isArray(err.loc) ? err.loc[err.loc.length - 1] : null;
        return field && field !== "body" ? `${field}: ${err.msg}` : err.msg || JSON.stringify(err);
      })
      .join("; ");
  }
  return `Request failed with status ${status}`;
}

/**
 * Perform a JSON request against the configured backend API.
 */
export async function fetchJson(path, { signal, headers, ...options } = {}) {
  const response = await fetch(apiUrl(path), {
    ...options,
    signal,
    headers: {
      Accept: "application/json",
      ...headers,
    },
  });

  const text = await response.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = null;
    }
  }

  if (!response.ok) {
    throw new ApiError(extractErrorMessage(data, response.status), response.status, data?.detail);
  }

  return data;
}
