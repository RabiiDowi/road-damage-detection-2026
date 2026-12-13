import React from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter, NavLink, Route, Routes } from "react-router-dom";
import "leaflet/dist/leaflet.css";
import "./styles.css";
import DashboardPage from "./pages/DashboardPage";
import AnalyzePage from "./pages/AnalyzePage";
import MapPage from "./pages/MapPage";
import HistoryPage from "./pages/HistoryPage";
import ReportPage from "./pages/ReportPage";
import PerformancePage from "./pages/PerformancePage";

function Layout({ children }) {
  return (
    <>
      <header className="nav">
        <NavLink to="/" className="brand">
          <img src="/favicon.svg" alt="" /> RoadScan <span>AI</span>
        </NavLink>
        <nav>
          <NavLink to="/" end>Dashboard</NavLink>
          <NavLink to="/analyze">Analyze</NavLink>
          <NavLink to="/map">Map</NavLink>
          <NavLink to="/history">History</NavLink>
          <NavLink to="/performance">Model</NavLink>
        </nav>
      </header>
      <main>{children}</main>
      <footer className="footer">
        Explainable road damage detection · calibrated YOLO11s + HiResCAM · RDD2022 (CC BY 4.0) · Map data © OpenStreetMap contributors ·
        University prototype, not a substitute for professional inspection
      </footer>
    </>
  );
}

function NotFound() {
  return (
    <div className="page">
      <h1>Page not found</h1>
      <NavLink to="/">Back to dashboard</NavLink>
    </div>
  );
}

ReactDOM.createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <BrowserRouter>
      <Layout>
        <Routes>
          <Route path="/" element={<DashboardPage />} />
          <Route path="/analyze" element={<AnalyzePage />} />
          <Route path="/map" element={<MapPage />} />
          <Route path="/history" element={<HistoryPage />} />
          <Route path="/reports/:id" element={<ReportPage />} />
          <Route path="/performance" element={<PerformancePage />} />
          <Route path="*" element={<NotFound />} />
        </Routes>
      </Layout>
    </BrowserRouter>
  </React.StrictMode>
);
