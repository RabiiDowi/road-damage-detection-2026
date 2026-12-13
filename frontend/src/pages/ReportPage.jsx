import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { MapContainer, CircleMarker, TileLayer } from "react-leaflet";
import { api } from "../api/client";
import ReportView from "../components/ReportView";
import { ErrorBox, Spinner } from "../components/common";
import { SEVERITY_COLORS } from "../utils";

export default function ReportPage() {
  const { id } = useParams();
  const navigate = useNavigate();
  const [report, setReport] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    setReport(null);
    api.report(id).then(setReport).catch((e) => setError(e.message));
  }, [id]);

  const remove = async () => {
    if (!window.confirm(`Delete report #${id}? Its images are deleted too. This cannot be undone.`)) return;
    try {
      await api.deleteReport(id);
      navigate("/history");
    } catch (e) {
      setError(e.message);
    }
  };

  return (
    <div className="page">
      <div className="card-head">
        <h1>Report #{id}</h1>
        <div className="actions">
          <Link to="/history" className="btn btn-link">← History</Link>
          <button className="btn btn-small" onClick={() => window.print()}>Print</button>
          {report && <button className="btn btn-danger btn-small" onClick={remove}>Delete</button>}
        </div>
      </div>
      <ErrorBox error={error} />
      {!report && !error && <Spinner />}
      {report && (
        <>
          {report.original_filename && <p className="muted small">File: {report.original_filename}</p>}
          <ReportView report={report} />
          {report.latitude != null && (
            <section className="card">
              <h3>Location</h3>
              <MapContainer center={[report.latitude, report.longitude]} zoom={16} className="map map-small">
                <TileLayer
                  attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
                  url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
                />
                <CircleMarker
                  center={[report.latitude, report.longitude]}
                  radius={11}
                  pathOptions={{ color: "#fff", weight: 2, fillOpacity: 0.9,
                    fillColor: SEVERITY_COLORS[report.overall_severity || "None"] }}
                />
              </MapContainer>
            </section>
          )}
        </>
      )}
    </div>
  );
}
