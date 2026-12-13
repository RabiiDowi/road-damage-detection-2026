// Thin wrapper around the FastAPI backend.
// VITE_API_URL empty -> same origin (Vite dev proxy forwards /api, /media, /health to the backend).
const BASE = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");

export const mediaUrl = (path) => (path ? (path.startsWith("http") ? path : `${BASE}${path}`) : null);

async function request(path, options = {}) {
  let res;
  try {
    res = await fetch(`${BASE}${path}`, options);
  } catch {
    throw new Error("Cannot reach the backend. Is it running on port 8000?");
  }
  if (res.status === 204) return null;
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const detail = body?.detail;
    const msg = Array.isArray(detail) ? detail.map((d) => d.msg).join("; ") : detail;
    throw new Error(msg || `Request failed (${res.status})`);
  }
  return body;
}

export const api = {
  health: () => request("/health"),
  model: () => request("/api/model"),
  performance: () => request("/api/performance"),
  statistics: () => request("/api/statistics"),
  reports: (params = {}) => {
    const q = new URLSearchParams(Object.entries(params).filter(([, v]) => v !== undefined && v !== "" && v !== null));
    return request(`/api/reports${q.toString() ? `?${q}` : ""}`);
  },
  report: (id) => request(`/api/reports/${id}`),
  deleteReport: (id) => request(`/api/reports/${id}`, { method: "DELETE" }),
  detect: (file, latitude, longitude) => {
    const form = new FormData();
    form.append("image", file);
    if (latitude !== "" && latitude != null) form.append("latitude", latitude);
    if (longitude !== "" && longitude != null) form.append("longitude", longitude);
    return request("/api/detect", { method: "POST", body: form });
  },
};
