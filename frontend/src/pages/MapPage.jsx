import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { CircleMarker, MapContainer, Popup, TileLayer, useMap } from "react-leaflet";
import { api, mediaUrl } from "../api/client";
import { ErrorBox, SeverityBadge, Spinner } from "../components/common";
import { SEVERITY_COLORS, formatDate, pct, prettyClass } from "../utils";

function FitBounds({ points }) {
  const map = useMap();
  useEffect(() => {
    if (points.length === 1) map.setView(points[0], 15);
    else if (points.length > 1) map.fitBounds(points, { padding: [40, 40], maxZoom: 16 });
  }, [points, map]);
  return null;
}

export default function MapPage() {
  const [reports, setReports] = useState(null);
  const [error, setError] = useState(null);
  const [filter, setFilter] = useState("");

  useEffect(() => {
    api
      .reports({ has_location: true, limit: 500 })
      .then((r) => setReports(r.items))
      .catch((e) => setError(e.message));
  }, []);

  const shown = useMemo(
    () => (reports || []).filter((r) => !filter || (r.overall_severity || "None") === filter),
    [reports, filter]
  );
  const points = useMemo(() => shown.map((r) => [r.latitude, r.longitude]), [shown]);

  return (
    <div className="page page-wide">
      <div className="card-head">
        <h1>Damage map</h1>
        <div className="seg">
          {[["", "All"], ["High", "High"], ["Medium", "Medium"], ["Low", "Low"], ["None", "No damage"]].map(([k, l]) => (
            <button key={k} className={filter === k ? "active" : ""} onClick={() => setFilter(k)}>
              {l}
            </button>
          ))}
        </div>
      </div>
      <ErrorBox error={error} />
      {!reports && !error && <Spinner label="Loading reports…" />}
      {reports && (
        <>
          <p className="muted small">
            {shown.length} report{shown.length === 1 ? "" : "s"} with coordinates. Marker colour = worst severity in the image.
            {reports.length === 0 && " Add latitude/longitude when analyzing an image to see it here."}
          </p>
          <div className="map-wrap">
            <MapContainer center={[30, 10]} zoom={2} scrollWheelZoom className="map">
              <TileLayer
                attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
                url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
              />
              <FitBounds points={points} />
              {shown.map((r) => {
                const color = SEVERITY_COLORS[r.overall_severity || "None"];
                return (
                  <CircleMarker
                    key={r.id}
                    center={[r.latitude, r.longitude]}
                    radius={r.overall_severity === "High" ? 11 : 9}
                    pathOptions={{ color: "#fff", weight: 2, fillColor: color, fillOpacity: 0.9 }}
                  >
                    <Popup>
                      <div className="popup">
                        <img src={mediaUrl(r.annotated_image_url)} alt="" />
                        <strong>{prettyClass(r.primary_damage_type)}</strong>
                        <div>
                          Severity: <SeverityBadge level={r.overall_severity} />
                        </div>
                        <div>Confidence: {pct(r.max_confidence)}</div>
                        <div>Detections: {r.num_detections}</div>
                        <div className="muted">{formatDate(r.created_at)}</div>
                        <Link to={`/reports/${r.id}`}>Open report #{r.id} →</Link>
                      </div>
                    </Popup>
                  </CircleMarker>
                );
              })}
            </MapContainer>
            <div className="legend">
              {["High", "Medium", "Low", "None"].map((k) => (
                <span key={k}>
                  <i style={{ background: SEVERITY_COLORS[k] }} /> {k === "None" ? "No damage" : k}
                </span>
              ))}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
