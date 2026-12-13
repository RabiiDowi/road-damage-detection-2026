import { useState } from "react";
import { mediaUrl } from "../api/client";
import { formatDate, fmtCoord, pct, prettyClass } from "../utils";
import { Disclaimer, PriorityBadge, SeverityBadge } from "./common";

const METHOD_LABEL = {
  gradcam: "HiResCAM (per-detection, gradient-based; validated by a deletion test)",
  eigencam: "EigenCAM (class-agnostic overview)",
};

function ImageCompare({ report, selected, onSelect }) {
  const [mode, setMode] = useState("side");
  const det = report.detections.find((d) => d.id === selected);
  const explanation = det?.explanation_image_url || report.explanation_image_url;
  const panels = [
    { key: "original", title: "1 · Original", src: report.image_url },
    { key: "detection", title: "2 · Detection", src: report.annotated_image_url },
    {
      key: "explanation",
      title: det ? `3 · Explanation (#${det.index_in_image} ${prettyClass(det.damage_type)})` : "3 · Explanation",
      src: explanation,
    },
  ];
  const shown = mode === "side" ? panels : panels.filter((p) => p.key === mode);

  return (
    <section className="card">
      <div className="card-head">
        <h3>Visual comparison</h3>
        <div className="seg">
          {[["side", "Side by side"], ["original", "Original"], ["detection", "Detection"], ["explanation", "Explanation"]].map(
            ([k, l]) => (
              <button key={k} className={mode === k ? "active" : ""} onClick={() => setMode(k)}>
                {l}
              </button>
            )
          )}
        </div>
      </div>
      {report.detections.length > 1 && (
        <div className="chips">
          <span className="muted">Explain:</span>
          <button className={`chip ${selected == null ? "active" : ""}`} onClick={() => onSelect(null)}>
            All detections
          </button>
          {report.detections.map((d) => (
            <button key={d.id} className={`chip ${selected === d.id ? "active" : ""}`} onClick={() => onSelect(d.id)}>
              #{d.index_in_image} {prettyClass(d.damage_type)}
            </button>
          ))}
        </div>
      )}
      <div className={`compare compare-${shown.length}`}>
        {shown.map((p) => (
          <figure key={p.key}>
            <figcaption>{p.title}</figcaption>
            {p.src ? (
              <a href={mediaUrl(p.src)} target="_blank" rel="noreferrer">
                <img src={mediaUrl(p.src)} alt={p.title} />
              </a>
            ) : (
              <div className="placeholder">Not available</div>
            )}
          </figure>
        ))}
      </div>
      <p className="muted small">
        Explanation method: <strong>{METHOD_LABEL[report.explanation_method] || report.explanation_method || "–"}</strong>.
        Warm colours mark image regions whose features most increased the model's score for the detection. This shows
        where the model's evidence is concentrated, not proof of causal reasoning.
      </p>
    </section>
  );
}

function ConfMeter({ value }) {
  const v = Math.max(0, Math.min(1, value || 0));
  const color = v >= 0.7 ? "#16a34a" : v >= 0.5 ? "#f59e0b" : "#dc2626";
  return (
    <span className="conf-meter">
      <span className="conf-track"><span className="conf-fill" style={{ width: `${v * 100}%`, background: color }} /></span>
      <strong>{pct(v)}</strong>
    </span>
  );
}

function DetectionCard({ d, selected, onSelect }) {
  return (
    <div className={`det-card ${selected ? "selected" : ""}`} onClick={() => onSelect(selected ? null : d.id)}>
      <div className="det-head">
        <span className="det-idx">#{d.index_in_image}</span>
        <strong>{prettyClass(d.damage_type)}</strong>
        <SeverityBadge level={d.severity} />
        {d.needs_verification && (
          <span className="badge badge-verify" title="Calibrated confidence below 50%: this detection is more likely wrong than right, so check it on site">
            ⚠ verify manually
          </span>
        )}
      </div>
      <dl className="kv">
        <dt title="Calibrated confidence: estimated probability that this detection is a real defect of this type (IoU ≥ 0.5), from a per-class calibration fitted on validation data only. It is not a measure of severity.">Confidence (calibrated)</dt>
        <dd>
          <ConfMeter value={d.confidence} />
        </dd>
        <dt title="Raw YOLO11s score before calibration. Raw scores of this detector under-state how often detections are correct.">Raw score</dt>
        <dd className="mono">{d.raw_confidence != null ? d.raw_confidence.toFixed(3) : "not stored (older report)"}</dd>
        <dt>Bounding box</dt>
        <dd className="mono">
          {[d.bounding_box.x1, d.bounding_box.y1, d.bounding_box.x2, d.bounding_box.y2].map((v) => Math.round(v)).join(", ")}
        </dd>
        <dt title="Severity is estimated from the apparent size of the damage in the image, not from a physical measurement">Severity basis (apparent size)</dt>
        <dd className="small">{d.severity_explanation}</dd>
        {d.xai_energy_in_box != null && (
          <>
            <dt>Heatmap in box</dt>
            <dd>{pct(d.xai_energy_in_box)}</dd>
          </>
        )}
      </dl>
      <div className="rec">
        <div className="rec-label">
          {d.recommendation_label} <PriorityBadge priority={d.priority} />
        </div>
        <div>{d.recommendation}</div>
      </div>
    </div>
  );
}

export default function ReportView({ report }) {
  const [selected, setSelected] = useState(null);
  const top = report.detections[0];
  return (
    <div className="report">
      <section className={`card summary ${report.overall_severity ? `border-${report.overall_severity.toLowerCase()}` : ""}`}>
        {top ? (
          <div className="summary-grid">
            <div>
              <div className="label">Damage detected</div>
              <div className="value">{prettyClass(top.damage_type)}</div>
            </div>
            <div>
              <div className="label" title="Calibrated: estimated probability that the detection is correct">Confidence (calibrated)</div>
              <div className="value">{pct(top.confidence)}</div>
              {top.raw_confidence != null && <div className="muted small">raw score {top.raw_confidence.toFixed(2)}</div>}
            </div>
            <div>
              <div className="label">Severity</div>
              <div className="value">
                <SeverityBadge level={top.severity} />
              </div>
            </div>
            <div className="span-2">
              <div className="label">Suggested maintenance action</div>
              <div className="value-sm">{top.recommendation}</div>
            </div>
          </div>
        ) : (
          <div>
            <div className="value">No road damage detected</div>
            <p className="muted">
              No detection above the confidence threshold. The model can miss small, distant or low-contrast defects,
              so this is not proof that the road is undamaged.
            </p>
          </div>
        )}
        <div className="meta">
          <span>
            {report.num_detections} detection{report.num_detections === 1 ? "" : "s"} · overall <SeverityBadge level={report.overall_severity} />{" "}
            <PriorityBadge priority={report.overall_priority} />
          </span>
          <span>📍 {report.latitude != null ? `${fmtCoord(report.latitude)}, ${fmtCoord(report.longitude)}` : "no location"}</span>
          <span>🕒 {formatDate(report.created_at)}</span>
          {report.detections.some((d) => d.needs_verification) && (
            <span>⚠ {report.detections.filter((d) => d.needs_verification).length} detection(s) need manual verification</span>
          )}
          <span>
            ⚙️ {report.model_name} · {Math.round(report.inference_ms)} ms detection · {Math.round(report.explanation_ms)} ms XAI
          </span>
        </div>
      </section>

      <ImageCompare report={report} selected={selected} onSelect={setSelected} />

      {report.detections.length > 0 && (
        <section className="card">
          <h3>Detections ({report.detections.length})</h3>
          <p className="muted small">Click a detection to show its own explanation heatmap.</p>
          <div className="det-grid">
            {report.detections.map((d) => (
              <DetectionCard key={d.id} d={d} selected={selected === d.id} onSelect={setSelected} />
            ))}
          </div>
        </section>
      )}
      <Disclaimer text={report.disclaimer} />
    </div>
  );
}
