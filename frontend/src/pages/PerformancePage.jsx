import { useEffect, useState } from "react";
import { api } from "../api/client";
import { ErrorBox, Spinner } from "../components/common";
import { CLASS_COLORS, prettyClass } from "../utils";

// Every number on this page comes from /api/performance, which serves the evaluation artefacts written by
// ml/finalize/*.py, and only when they were produced for the exact weights the backend has loaded (SHA-256).

const f3 = (v) => (v == null ? "–" : v.toFixed(3));
const p1 = (v) => (v == null ? "–" : `${(v * 100).toFixed(1)}%`);
const n0 = (v) => (v == null ? "–" : v.toLocaleString());
const XAI_LABEL = { gradcam: "HiResCAM", random_matched: "Random (matched)", eigencam: "EigenCAM", random_global: "Random (global)" };
const label = (c) => (c === "overall" ? "Overall" : prettyClass(c));

function Kpi({ value, title, sub }) {
  return (
    <div className="kpi">
      <div className="kpi-value">{value}</div>
      <div className="kpi-label">{title}</div>
      {sub && <div className="muted small">{sub}</div>}
    </div>
  );
}

function ClassCell({ c }) {
  return (
    <td>
      {c !== "overall" && <span className="class-dot" style={{ background: CLASS_COLORS[c] }} />}
      {label(c)}
    </td>
  );
}

function DetectionTable({ block }) {
  return (
    <div className="table-wrap">
      <table className="table wrap-head">
        <thead>
          <tr>
            <th>Damage type</th>
            <th className="num">GT</th>
            <th className="num">TP</th>
            <th className="num">FP</th>
            <th className="num">FN</th>
            <th className="num">Precision</th>
            <th className="num">Recall</th>
            <th className="num">F1 [95% CI]</th>
            <th className="num">AP50</th>
            <th className="num">AP50:95</th>
          </tr>
        </thead>
        <tbody>
          {block.rows.map((r) => (
            <tr key={r.class} className={r.class === "overall" ? "total" : ""}>
              <ClassCell c={r.class} />
              <td className="num">{n0(r.n_gt)}</td>
              <td className="num">{n0(r.tp)}</td>
              <td className="num">{n0(r.fp)}</td>
              <td className="num">{n0(r.fn)}</td>
              <td className="num">{f3(r.P)}</td>
              <td className="num">{f3(r.R)}</td>
              <td className="num">
                {f3(r.F1)} <span className="muted small">[{f3(block.f1_ci[r.class][0])}, {f3(block.f1_ci[r.class][1])}]</span>
              </td>
              <td className="num">{f3(r.AP50)}</td>
              <td className="num">{f3(r.AP50_95)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ConfidenceTable({ block }) {
  return (
    <div className="table-wrap">
      <table className="table wrap-head">
        <thead>
          <tr>
            <th>Damage type</th>
            <th className="num">Detections</th>
            <th className="num">Raw mean / median</th>
            <th className="num">Calibrated mean / median</th>
            <th className="num">Calibrated, correct dets.</th>
            <th className="num">Observed precision</th>
            <th className="num">ECE raw → calibrated</th>
          </tr>
        </thead>
        <tbody>
          {block.rows.map((r) => (
            <tr key={r.class} className={r.class === "overall" ? "total" : ""}>
              <ClassCell c={r.class} />
              <td className="num">{n0(r.tp + r.fp)}</td>
              <td className="num">{f3(r.raw_mean)} / {f3(r.raw_median)}</td>
              <td className="num">{f3(r.cal_mean)} / {f3(r.cal_median)}</td>
              <td className="num">{f3(r.cal_mean_tp)}</td>
              <td className="num">{f3(r.P)}</td>
              <td className="num">{f3(r.ECE_raw)} → <strong>{f3(r.ECE_cal)}</strong></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Reliability diagram drawn from the measured bins (no chart library). */
function Reliability({ bins, title }) {
  if (!bins) return null;
  const W = 300, H = 300, P = 36;
  const x = (v) => P + v * (W - P - 10);
  const y = (v) => H - P - v * (H - P - 10);
  const line = (b) => b.map((d, i) => `${i ? "L" : "M"}${x(d.mean_conf)},${y(d.precision)}`).join(" ");
  const series = [["raw", "#94a3b8", "raw confidence"], ["calibrated", "#2563eb", "calibrated confidence"]];
  return (
    <figure style={{ margin: 0 }}>
      <figcaption className="small"><strong>{title}</strong></figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} className="rel-chart" role="img" aria-label={`Reliability diagram: ${title}`}>
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line x1={x(0)} x2={x(1)} y1={y(t)} y2={y(t)} stroke="#eef2f7" />
            <text x={P - 6} y={y(t) + 4} fontSize="10" textAnchor="end" fill="#6b7280">{t}</text>
            <text x={x(t)} y={H - P + 14} fontSize="10" textAnchor="middle" fill="#6b7280">{t}</text>
          </g>
        ))}
        <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} stroke="#111827" strokeDasharray="4 4" />
        {series.map(([k, col]) => (
          <g key={k}>
            <path d={line(bins[k])} fill="none" stroke={col} strokeWidth="2.5" />
            {bins[k].map((d, i) => (
              <circle key={i} cx={x(d.mean_conf)} cy={y(d.precision)} r="3.5" fill={col}>
                <title>{`${k}: mean confidence ${d.mean_conf.toFixed(2)}, ${(d.precision * 100).toFixed(0)}% correct (n=${d.n})`}</title>
              </circle>
            ))}
          </g>
        ))}
        <text x={(W + P) / 2} y={H - 4} fontSize="10.5" textAnchor="middle" fill="#374151">confidence</text>
        <text x={10} y={H / 2} fontSize="10.5" textAnchor="middle" fill="#374151" transform={`rotate(-90 10 ${H / 2})`}>fraction correct</text>
      </svg>
      <div className="small muted">
        {series.map(([k, col, l]) => (
          <span key={k} style={{ marginRight: 12 }}><span className="class-dot" style={{ background: col }} />{l}</span>
        ))}
        <span>- - perfect calibration</span>
      </div>
    </figure>
  );
}

export default function PerformancePage() {
  const [d, setD] = useState(null);
  const [error, setError] = useState(null);
  const load = () => {
    setError(null);
    api.performance().then(setD).catch((e) => setError(e.message));
  };
  useEffect(load, []);

  if (error) return <div className="page page-wide"><ErrorBox error={error} onRetry={load} /></div>;
  if (!d) return <Spinner label="Loading measured performance…" />;
  if (!d.available)
    return (
      <div className="page page-wide">
        <h1>Model performance</h1>
        <div className="alert alert-warn">{d.reason}</div>
      </div>
    );

  const o = d.pooled.rows.find((r) => r.class === "overall");
  const lat = d.latency?.models && Object.entries(d.latency.models);
  const fin = lat?.find(([k]) => k.startsWith("final"))?.[1];
  const ops = d.thresholds.operating_points;
  const sev = d.severity_check;
  const xai = d.xai;

  return (
    <div className="page page-wide">
      <h1>Model performance</h1>
      <p className="muted">
        Measured results of the deployed model on held-out data. Nothing on this page is typed in by hand: the backend serves
        the evaluation files only if they were produced for the exact weights it has loaded.
      </p>

      <section className="card">
        <div className="card-head">
          <h3>Deployed model</h3>
          <span className="verified">{d.model.calibration_verified ? "✅ weights + calibration fingerprint verified" : "calibration not loaded"}</span>
        </div>
        <dl className="kv" style={{ gridTemplateColumns: "170px 1fr" }}>
          <dt>Weights</dt><dd><code>{d.model.file}</code> ({d.model.size_mb} MB) · YOLO11s, 640 px</dd>
          <dt>Training run</dt><dd><code>{d.model.run}</code> · Czech + India + Japan + US (RDD2022)</dd>
          <dt>SHA-256</dt><dd className="mono" style={{ wordBreak: "break-all" }}>{d.model.sha256}</dd>
          <dt>Calibration</dt><dd><code>{d.model.calibration_file}</code> · {d.calibration.method.replace(/_/g, " ")} · fitted on {d.protocol.fitted_on}</dd>
          <dt>Test protocol</dt><dd>{d.protocol.pooled_test}; {d.protocol.matching}</dd>
        </dl>
      </section>

      <div className="kpis">
        <Kpi value={f3(o.P)} title="Precision" sub="at the deployed threshold" />
        <Kpi value={f3(o.R)} title="Recall" />
        <Kpi value={f3(o.F1)} title="F1" sub={`95% CI ${f3(d.pooled.f1_ci.overall[0])}–${f3(d.pooled.f1_ci.overall[1])}`} />
        <Kpi value={f3(o.AP50)} title="mAP50" sub={`mAP50:95 ${f3(o.AP50_95)}`} />
        <Kpi value={`${f3(o.ECE_raw)} → ${f3(o.ECE_cal)}`} title="Calibration error (ECE)" sub="raw → calibrated" />
        {fin && <Kpi value={`${Math.round(fin.inference_mps.mean_ms)} ms`} title="Inference" sub={`${Math.round(fin.api_request_end_to_end.mean_ms)} ms full request incl. HiResCAM`} />}
      </div>

      <section className="card">
        <h3>Detection performance per damage type: pooled Czech + India + Japan + US test ({n0(d.pooled.n_images)} images)</h3>
        <p className="muted small">
          Counts over all pooled detections and ground-truth boxes (not an average of countries). TP = same class and IoU ≥ 0.5.
          Calibration does not change any number in this table.
        </p>
        <DetectionTable block={d.pooled} />
      </section>

      <section className="card">
        <h3>Confidence: raw vs calibrated (same detections)</h3>
        <p className="muted small">
          The raw YOLO score under-states how often a detection is correct. The calibrated confidence shown in the app is a
          per-class Platt map fitted on validation only. It changes the displayed number, not which damage is detected.
        </p>
        <ConfidenceTable block={d.pooled} />
        {d.calibration.reliability && (
          <div className="grid-2" style={{ marginTop: "1rem" }}>
            <Reliability bins={d.calibration.reliability.pooled_CI_Japan_US} title="Pooled in-domain test" />
            <Reliability bins={d.calibration.reliability.unseen_China_MotorBike} title="China MotorBike (unseen country)" />
          </div>
        )}
      </section>

      <section className="card">
        <h3>Threshold optimisation (fitted on validation, evaluated on the pooled test)</h3>
        <div className="note">
          Per-class F1-optimal thresholds did not beat the default in cross-validation on validation (out-of-fold F1{" "}
          {f3(d.thresholds.cv_f1["default_0.25"])} default vs {f3(d.thresholds.cv_f1.per_class)} per-class), so 0.25 is kept for
          every class. The precision-targeted point is shown only as a trade-off and is not deployed.
        </div>
        <div className="table-wrap">
          <table className="table wrap-head">
            <thead>
              <tr><th>Operating point</th><th>Thresholds (long / trans / allig / pothole)</th><th className="num">TP</th><th className="num">FP</th><th className="num">FN</th><th className="num">Precision</th><th className="num">Recall</th><th className="num">F1</th></tr>
            </thead>
            <tbody>
              {[["default_0.25", "Default 0.25 (deployed)"], ["val_optimised_per_class", "Validation-optimised per class"], ["precision_0.70_target", "Precision ≥ 0.70 target (not deployed)"]].map(([k, l]) => (
                <tr key={k} className={k === "default_0.25" ? "total" : ""}>
                  <td>{l}</td>
                  <td className="mono">{Object.values(ops[k].thresholds).map((t) => t.toFixed(2)).join(" / ")}</td>
                  <td className="num">{n0(ops[k].tp)}</td><td className="num">{n0(ops[k].fp)}</td><td className="num">{n0(ops[k].fn)}</td>
                  <td className="num">{f3(ops[k].P)}</td><td className="num">{f3(ops[k].R)}</td><td className="num">{f3(ops[k].F1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="card">
        <h3>Unseen-country generalisation: China MotorBike ({n0(d.unseen.n_images)} images)</h3>
        <p className="muted small">{d.protocol.unseen_test}. Recall drops strongly out of domain, and pothole detections there are mostly false positives.</p>
        <DetectionTable block={d.unseen} />
        <h3 style={{ marginTop: "1rem" }}>Confidence on the unseen country</h3>
        <ConfidenceTable block={d.unseen} />
      </section>

      {lat && (
        <section className="card">
          <h3>Speed and size ({d.latency.machine})</h3>
          <div className="table-wrap">
            <table className="table wrap-head">
              <thead><tr><th>Measure (mean ms per image)</th>{lat.map(([k]) => <th key={k} className="num">{k}</th>)}</tr></thead>
              <tbody>
                {[["file_mb", "File size (MB)"], ["parameters_M", "Parameters (M)"], ["GFLOPs_640", "GFLOPs at 640 px"]].map(([k, l]) => (
                  <tr key={k}><td>{l}</td>{lat.map(([m, v]) => <td key={m} className="num">{v[k]}</td>)}</tr>
                ))}
                {[["inference_mps", "Model inference (Apple GPU / MPS)"], ["inference_cpu", "Model inference (CPU only)"], ["pipeline_without_xai_mps", "Detection + severity + recommendation"], ["pipeline_with_xai_mps", "…plus HiResCAM explanations"], ["api_request_end_to_end", "Full app request (upload → saved report)"]].map(([k, l]) => (
                  <tr key={k}><td>{l}</td>{lat.map(([m, v]) => <td key={m} className="num">{Math.round(v[k].mean_ms)}</td>)}</tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {sev && (
        <section className="card">
          <h3>Severity, recommendation and verification checks (pooled test)</h3>
          <ul className="small">
            <li>{n0(sev.detections)} detections on {n0(sev.images)} images: every one received a severity level and a class-specific maintenance rule ({sev.fallback_recommendations} fallbacks).</li>
            <li>For correct detections, the severity from the predicted box equals the severity from the true box in {p1(sev.severity_agreement_pred_vs_gt_box.overall.exact)} of cases and is within one level in {p1(sev.severity_agreement_pred_vs_gt_box.overall.within_one_level)}.</li>
            <li>"Verify manually" (calibrated confidence &lt; {sev.verification_threshold_calibrated}) flags {p1(sev.flag.flagged.share)} of detections. Their observed precision is {f3(sev.flag.flagged.observed_precision)}, against {f3(sev.flag.unflagged.observed_precision)} for the rest.</li>
          </ul>
        </section>
      )}

      {xai?.means && (
        <section className="card">
          <h3>Explanation faithfulness: HiResCAM deletion test</h3>
          <p className="muted small">
            For {xai.detections} detections on {xai.images} held-out images, the pixels each heatmap ranks highest are greyed out and
            the model is re-run. A faithful explanation should lower the detection's own score more than removing other pixels.
            Values are the mean relative drop of the detection's score (region score) with a {xai.ci}.
            "Random (matched)" removes the same number of pixels inside the box as HiResCAM, so it controls for "pixels in the box".
          </p>
          <div className="table-wrap">
            <table className="table wrap-head">
              <thead>
                <tr><th>Pixels removed</th>{["gradcam", "random_matched", "eigencam", "random_global"].map((m) => <th key={m} className="num">{XAI_LABEL[m]}</th>)}<th className="num">HiResCAM − matched random [95% CI], p</th></tr>
              </thead>
              <tbody>
                {xai.fractions.map((f) => {
                  const pr = xai.paired_gradcam_minus_control?.[`vs_random_matched@${f}`]?.region_score_rel_drop;
                  return (
                    <tr key={f}>
                      <td>{(f * 100).toFixed(0)}% of image</td>
                      {["gradcam", "random_matched", "eigencam", "random_global"].map((m) => {
                        const v = xai.means[`${m}@${f}`]?.region_score_rel_drop;
                        return <td key={m} className="num">{v ? `${p1(v.mean)}` : "–"}</td>;
                      })}
                      <td className="num">{pr ? `${(pr.mean_diff * 100).toFixed(1)} pp [${(pr.ci95[0] * 100).toFixed(1)}, ${(pr.ci95[1] * 100).toFixed(1)}], p=${pr.wilcoxon_p.toExponential(1)}` : "–"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="muted small">Share of each heatmap's mass inside its own box: {p1(xai.heatmap_mass_in_box_mean)}. This tests faithfulness to the model, not whether the model is right.</p>
        </section>
      )}
    </div>
  );
}
