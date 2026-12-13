import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, mediaUrl } from "../api/client";
import { Bar, ErrorBox, ModelStatusBanner, SeverityBadge, Spinner } from "../components/common";
import { CLASS_COLORS, SEVERITY_COLORS, formatDate, pct, prettyClass } from "../utils";

function Stat({ label, value, sub }) {
  return (
    <div className="stat">
      <div className="stat-value">{value}</div>
      <div className="stat-label">{label}</div>
      {sub && <div className="muted small">{sub}</div>}
    </div>
  );
}

export default function DashboardPage() {
  const [stats, setStats] = useState(null);
  const [recent, setRecent] = useState([]);
  const [model, setModel] = useState(null);
  const [error, setError] = useState(null);

  const load = () => {
    setError(null);
    Promise.all([api.statistics(), api.reports({ limit: 6 }), api.model()])
      .then(([s, r, m]) => {
        setStats(s);
        setRecent(r.items);
        setModel(m);
      })
      .catch((e) => setError(e.message));
  };
  useEffect(load, []);

  if (error) return <div className="page"><ErrorBox error={error} onRetry={load} /></div>;
  if (!stats) return <Spinner label="Loading dashboard…" />;

  const classMax = Math.max(1, ...Object.values(stats.detections_by_class));
  const sevMax = Math.max(1, ...Object.values(stats.severity_distribution));

  return (
    <div className="page">
      <div className="hero">
        <div>
          <h1>Road damage overview</h1>
          <p className="muted">
            Explainable detection of potholes and cracks with severity estimation, maintenance suggestions and mapping.
          </p>
        </div>
        <Link to="/analyze" className="btn btn-primary">
          + Analyze new image
        </Link>
      </div>
      <ModelStatusBanner />

      <div className="stats">
        <Stat label="Reports" value={stats.total_reports} sub={`${stats.reports_with_damage} with damage`} />
        <Stat label="Detections" value={stats.total_detections} sub={`avg. confidence ${pct(stats.average_confidence)}`} />
        <Stat label="High severity" value={stats.severity_distribution.High} sub="detections" />
        <Stat label="Mapped reports" value={stats.reports_with_location} sub="with coordinates" />
      </div>

      <div className="two-col">
        <section className="card">
          <h3>Detections by damage type</h3>
          {Object.keys(stats.detections_by_class).length === 0 && <p className="muted">No detections yet.</p>}
          {Object.entries(stats.detections_by_class)
            .sort((a, b) => b[1] - a[1])
            .map(([k, v]) => (
              <Bar key={k} label={prettyClass(k)} value={v} max={classMax} color={CLASS_COLORS[k] || "#64748b"} />
            ))}
        </section>
        <section className="card">
          <h3>Severity distribution (detections)</h3>
          {["High", "Medium", "Low"].map((k) => (
            <Bar key={k} label={k} value={stats.severity_distribution[k] || 0} max={sevMax} color={SEVERITY_COLORS[k]} />
          ))}
          {stats.needs_verification > 0 && (
            <p className="muted small">{stats.needs_verification} low-confidence detection(s) flagged for manual verification.</p>
          )}
        </section>
      </div>

      <section className="card">
        <div className="card-head">
          <h3>Recent reports</h3>
          <Link to="/history" className="btn btn-link">View all →</Link>
        </div>
        {recent.length === 0 ? (
          <p className="muted">No reports yet. <Link to="/analyze">Analyze your first image</Link>.</p>
        ) : (
          <div className="thumb-grid">
            {recent.map((r) => (
              <Link key={r.id} to={`/reports/${r.id}`} className="thumb">
                <img src={mediaUrl(r.annotated_image_url)} alt={r.original_filename} loading="lazy" />
                <div className="thumb-body">
                  <strong>{prettyClass(r.primary_damage_type)}</strong>
                  <SeverityBadge level={r.overall_severity} />
                  <div className="muted small">{formatDate(r.created_at)}</div>
                </div>
              </Link>
            ))}
          </div>
        )}
      </section>

      {model?.loaded && (
        <section className="card small">
          <div className="card-head">
            <h3>Deployed model</h3>
            <Link to="/performance" className="btn btn-link">Measured performance →</Link>
          </div>
          <p className="muted">
            <strong>{model.name}</strong> ({model.size_mb} MB) · classes: {model.classes.map(prettyClass).join(", ")} ·
            input {model.imgsz}px · device {model.device} · explanations: HiResCAM ({model.explanation_method}) ·{" "}
            {model.class_thresholds
              ? `confidence threshold ${[...new Set(Object.values(model.class_thresholds))].join(" / ")} (per class, fitted on validation)`
              : `confidence threshold ${model.conf_threshold}`}
          </p>
          <p className="muted small">
            {model.calibrated ? (
              <>✅ Calibration <code>{model.calibration_file}</code> verified against the weights' SHA-256 <code>{model.sha256?.slice(0, 12)}…</code>; displayed confidences are calibrated.</>
            ) : (
              <>Raw confidence scores (no calibration file for these weights).</>
            )}
          </p>
        </section>
      )}
    </div>
  );
}
