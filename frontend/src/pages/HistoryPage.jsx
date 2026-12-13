import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, mediaUrl } from "../api/client";
import { ErrorBox, PriorityBadge, SeverityBadge, Spinner } from "../components/common";
import { fmtCoord, formatDate, pct, prettyClass } from "../utils";

const PAGE = 20;

export default function HistoryPage() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [severity, setSeverity] = useState("");
  const [damageType, setDamageType] = useState("");
  const [page, setPage] = useState(0);
  const [loc, setLoc] = useState("");

  const load = () => {
    setError(null);
    api
      .reports({ limit: PAGE, offset: page * PAGE, severity, damage_type: damageType, has_location: loc })
      .then(setData)
      .catch((e) => setError(e.message));
  };
  useEffect(load, [severity, damageType, page, loc]);

  const remove = async (id) => {
    if (!window.confirm(`Delete report #${id}? Its images are deleted too. This cannot be undone.`)) return;
    try {
      await api.deleteReport(id);
      load();
    } catch (e) {
      setError(e.message);
    }
  };

  const pages = data ? Math.max(1, Math.ceil(data.total / PAGE)) : 1;

  return (
    <div className="page">
      <h1>Detection history</h1>
      <div className="filters">
        <select value={severity} onChange={(e) => { setPage(0); setSeverity(e.target.value); }}>
          <option value="">All severities</option>
          <option>High</option>
          <option>Medium</option>
          <option>Low</option>
        </select>
        <select value={damageType} onChange={(e) => { setPage(0); setDamageType(e.target.value); }}>
          <option value="">All damage types</option>
          {["pothole", "alligator_crack", "longitudinal_crack", "transverse_crack"].map((c) => (
            <option key={c} value={c}>{prettyClass(c)}</option>
          ))}
        </select>
        <select value={loc} onChange={(e) => { setPage(0); setLoc(e.target.value); }}>
          <option value="">With or without location</option>
          <option value="true">With GPS location</option>
          <option value="false">Without location</option>
        </select>
        {(severity || damageType || loc) && (
          <button className="btn btn-link btn-small" onClick={() => { setPage(0); setSeverity(""); setDamageType(""); setLoc(""); }}>
            Clear filters
          </button>
        )}
        {data && <span className="muted small">{data.total} report(s)</span>}
      </div>
      <ErrorBox error={error} onRetry={load} />
      {!data && !error && <Spinner />}
      {data && data.items.length === 0 && (
        <p className="muted">No reports match. <Link to="/analyze">Analyze an image</Link>.</p>
      )}
      {data && data.items.length > 0 && (
        <div className="table-wrap card">
          <table className="table">
            <thead>
              <tr>
                <th></th>
                <th>#</th>
                <th>Damage</th>
                <th>Detections</th>
                <th title="Highest calibrated confidence in the report">Confidence</th>
                <th>Severity</th>
                <th>Location</th>
                <th>Date</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {data.items.map((r) => (
                <tr key={r.id}>
                  <td>
                    <Link to={`/reports/${r.id}`}>
                      <img className="row-thumb" src={mediaUrl(r.annotated_image_url)} alt="" />
                    </Link>
                  </td>
                  <td><Link to={`/reports/${r.id}`}>{r.id}</Link></td>
                  <td>{prettyClass(r.primary_damage_type)}</td>
                  <td>{r.num_detections}</td>
                  <td>{pct(r.max_confidence)}</td>
                  <td><SeverityBadge level={r.overall_severity} /> <PriorityBadge priority={r.overall_priority} /></td>
                  <td className="small">{r.latitude != null ? `${fmtCoord(r.latitude)}, ${fmtCoord(r.longitude)}` : "–"}</td>
                  <td className="small">{formatDate(r.created_at)}</td>
                  <td><button className="btn btn-danger btn-small" onClick={() => remove(r.id)}>Delete</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {pages > 1 && (
        <div className="pager">
          <button className="btn btn-small" disabled={page === 0} onClick={() => setPage(page - 1)}>← Prev</button>
          <span className="small">Page {page + 1} / {pages}</span>
          <button className="btn btn-small" disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>Next →</button>
        </div>
      )}
    </div>
  );
}
