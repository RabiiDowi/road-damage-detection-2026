export const prettyClass = (name) =>
  name ? name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase()) : "No damage";

export const pct = (v) => (v == null ? "–" : `${Math.round(v * 100)}%`);

export const formatDate = (iso) =>
  iso ? new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }) : "";

export const SEVERITY_COLORS = { High: "#dc2626", Medium: "#f59e0b", Low: "#16a34a", None: "#64748b" };

export const CLASS_COLORS = {
  pothole: "#dc2626",
  alligator_crack: "#ea580c",
  longitudinal_crack: "#2563eb",
  transverse_crack: "#9333ea",
  crack: "#2563eb",
};

export const fmtCoord = (v) => (v == null ? "–" : Number(v).toFixed(5));
