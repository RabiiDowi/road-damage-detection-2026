import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development, API calls go to the FastAPI backend through this proxy, so no CORS setup is needed.
// Set VITE_API_URL to call a backend on another host directly instead.
const backend = process.env.BACKEND_URL || "http://localhost:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { "/api": backend, "/media": backend, "/health": backend },
  },
});
