import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import ReportView from "../components/ReportView";
import { ErrorBox, ModelStatusBanner, Spinner } from "../components/common";

const MAX_MB = 15;

export default function AnalyzePage() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [lat, setLat] = useState("");
  const [lon, setLon] = useState("");
  const [busy, setBusy] = useState(false);
  const [locating, setLocating] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const [drag, setDrag] = useState(false);
  const inputRef = useRef();
  const cameraRef = useRef();

  useEffect(() => () => preview && URL.revokeObjectURL(preview), [preview]);

  const pick = (f) => {
    setError(null);
    setResult(null);
    if (!f) return;
    if (inputRef.current) inputRef.current.value = "";   // allow choosing the same file again
    if (cameraRef.current) cameraRef.current.value = "";
    if (!f.type.startsWith("image/")) return setError("Please choose an image file (JPEG, PNG, WEBP or BMP).");
    if (f.size > MAX_MB * 1e6) return setError(`File is larger than ${MAX_MB} MB.`);
    setFile(f);
    setPreview(URL.createObjectURL(f));
  };

  const useLocation = () => {
    if (!navigator.geolocation) return setError("Geolocation is not supported by this browser.");
    setLocating(true);
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        setLat(pos.coords.latitude.toFixed(6));
        setLon(pos.coords.longitude.toFixed(6));
        setLocating(false);
      },
      (err) => {
        setError(`Could not get location: ${err.message}`);
        setLocating(false);
      },
      { enableHighAccuracy: true, timeout: 10000 }
    );
  };

  const coordError = (() => {
    if ((lat === "") !== (lon === "")) return "Enter both latitude and longitude, or neither.";
    if (lat !== "" && (isNaN(+lat) || +lat < -90 || +lat > 90)) return "Latitude must be between -90 and 90.";
    if (lon !== "" && (isNaN(+lon) || +lon < -180 || +lon > 180)) return "Longitude must be between -180 and 180.";
    return null;
  })();

  const analyze = async () => {
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      setResult(await api.detect(file, lat, lon));
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const reset = () => {
    setFile(null);
    setPreview(null);
    setResult(null);
    setError(null);
  };

  return (
    <div className="page">
      <h1>Analyze a road image</h1>
      <p className="muted">
        Upload a road photo (ideally a forward-facing dash-cam view). The model detects potholes and cracks, estimates
        severity, explains each detection with a heatmap and suggests a maintenance action.
      </p>
      <ModelStatusBanner />

      <div className="analyze-grid">
        <section className="card">
          <h3>1 · Image</h3>
          <div
            className={`dropzone ${drag ? "drag" : ""}`}
            onClick={() => inputRef.current.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setDrag(true);
            }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDrag(false);
              pick(e.dataTransfer.files[0]);
            }}
          >
            {preview ? (
              <img src={preview} alt="preview" className="preview" />
            ) : (
              <div>
                <div className="drop-icon">📷</div>
                <strong>Click to choose</strong> or drag an image here
                <div className="muted small">JPEG, PNG, WEBP or BMP · max {MAX_MB} MB</div>
              </div>
            )}
            <input ref={inputRef} type="file" accept="image/*" hidden onChange={(e) => pick(e.target.files[0])} />
          </div>
          <div className="upload-actions">
            <button className="btn" onClick={() => inputRef.current.click()}>🖼️ Choose file</button>
            <button className="btn" onClick={() => cameraRef.current.click()} title="On a phone or tablet this opens the camera">
              📸 Take photo
            </button>
            {/* capture="environment" opens the rear camera on mobile devices; desktops fall back to a file picker */}
            <input ref={cameraRef} type="file" accept="image/*" capture="environment" hidden onChange={(e) => pick(e.target.files[0])} />
          </div>
          {file && (
            <div className="file-row">
              <span className="small">{file.name}</span>
              <button className="btn btn-link" onClick={reset}>
                Remove
              </button>
            </div>
          )}
        </section>

        <section className="card">
          <h3>2 · Location (optional)</h3>
          <div className="form-row">
            <label>
              Latitude
              <input type="number" step="any" placeholder="e.g. 50.0755" value={lat} onChange={(e) => setLat(e.target.value)} />
            </label>
            <label>
              Longitude
              <input type="number" step="any" placeholder="e.g. 14.4378" value={lon} onChange={(e) => setLon(e.target.value)} />
            </label>
          </div>
          <button className="btn btn-secondary" onClick={useLocation} disabled={locating}>
            {locating ? "Locating…" : "📍 Use Current Location"}
          </button>
          {coordError && <div className="field-error">{coordError}</div>}
          <p className="muted small">Reports with coordinates appear on the map.</p>

          <button className="btn btn-primary btn-block" disabled={!file || busy || !!coordError} onClick={analyze}>
            {busy ? "Analyzing…" : "Analyze Road"}
          </button>
        </section>
      </div>

      {busy && <Spinner label="Running YOLO11s detection, calibration, severity rules and HiResCAM explanations…" />}
      <ErrorBox error={error} />
      {result && (
        <>
          <div className="result-head">
            <h2>Result</h2>
            <Link to={`/reports/${result.id}`} className="btn btn-link">
              Open saved report #{result.id} →
            </Link>
          </div>
          <ReportView report={result} />
        </>
      )}
    </div>
  );
}
