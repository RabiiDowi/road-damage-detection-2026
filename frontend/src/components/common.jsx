import { useEffect, useState } from "react";
import { api } from "../api/client";
import { SEVERITY_COLORS } from "../utils";

export function SeverityBadge({ level }) {
  const label = level || "None";
  return (
    <span className={`badge sev-${label.toLowerCase()}`} title={`Severity: ${label}`}>
      {level || "No damage"}
    </span>
  );
}

export function PriorityBadge({ priority }) {
  if (!priority) return null;
  return <span className={`badge prio-${priority}`}>{priority}</span>;
}

export function Spinner({ label }) {
  return (
    <div className="spinner-wrap" role="status">
      <div className="spinner" />
      {label && <span>{label}</span>}
    </div>
  );
}

export function ErrorBox({ error, onRetry }) {
  if (!error) return null;
  return (
    <div className="alert alert-error">
      <strong>Error:</strong> {error}
      {onRetry && (
        <button className="btn btn-small" onClick={onRetry}>
          Retry
        </button>
      )}
    </div>
  );
}

export function Disclaimer({ text }) {
  return (
    <p className="disclaimer">
      ⚠️ {text || "Severity and maintenance suggestions come from a rule-based prototype. They are not a professional engineering diagnosis."}
    </p>
  );
}

/** Banner shown when the backend is down or the model is missing (never fakes results). */
export function ModelStatusBanner() {
  const [health, setHealth] = useState(null);
  const [err, setErr] = useState(null);
  useEffect(() => {
    api.health().then(setHealth).catch((e) => setErr(e.message));
  }, []);
  if (err) return <div className="alert alert-error">{err}</div>;
  if (health && !health.model_loaded)
    return (
      <div className="alert alert-warn">
        <strong>Model not loaded.</strong> Analysis is disabled until a trained model is available.
        <br />
        <small>{health.model_error}</small>
      </div>
    );
  return null;
}

export function Bar({ label, value, max, color }) {
  const w = max ? Math.max(2, (value / max) * 100) : 0;
  return (
    <div className="bar-row">
      <span className="bar-label">{label}</span>
      <div className="bar-track">
        <div className="bar-fill" style={{ width: `${w}%`, background: color }} />
      </div>
      <span className="bar-value">{value}</span>
    </div>
  );
}

export const severityColor = (s) => SEVERITY_COLORS[s || "None"];
