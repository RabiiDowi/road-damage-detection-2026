# System architecture

## Overview

```mermaid
flowchart LR
    subgraph Client["React + Vite frontend"]
        U[Upload / Analyze page] -->|multipart image + lat/lon| API
        M[Map page<br/>Leaflet + OSM] -->|GET /api/reports| API
        H[History / Report pages] -->|GET/DELETE /api/reports/id| API
        D[Dashboard] -->|GET /api/statistics| API
    end

    subgraph Server["FastAPI backend"]
        API[REST API<br/>validation, errors, logging] --> SVC[AnalysisService]
        SVC --> STORE[(File storage<br/>uploads / annotated / explanations)]
        SVC --> DB[(SQLite<br/>reports + detections)]
    end

    subgraph Core["roaddamage core library (ml/roaddamage)"]
        SVC --> P[RoadDamageAnalyzer]
        P --> DET[YOLO11 detector]
        P --> XAI[Detection Grad-CAM / EigenCAM]
        P --> SEV[Severity rules<br/>severity.yaml]
        P --> REC[Maintenance rules<br/>recommendations.yaml]
    end

    subgraph Offline["Offline ML pipeline (ml/*.py)"]
        DL[download_dataset] --> PREP[prepare_dataset] --> VER[verify_dataset]
        VER --> TR[train] --> EV[evaluate / compare_models / evaluate_explainability]
        TR -->|best.pt| W[(models/*.pt)]
    end
    W --> DET
```

## Analysis pipeline (one image)

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI /api/detect
    participant P as RoadDamageAnalyzer
    participant DB as SQLite
    C->>A: POST image (+ optional latitude, longitude)
    A->>A: validate type, size, decode, coordinates
    A->>P: analyze(image)
    P->>P: YOLO11 inference → boxes, classes, confidences
    P->>P: severity per detection (size metric vs calibrated thresholds, cluster escalation)
    P->>P: suggested maintenance action (type × severity lookup)
    P->>P: Grad-CAM per detection → heatmaps
    P-->>A: AnalysisResult (+ annotated & explanation images)
    A->>A: save original / annotated / explanation / per-detection heatmaps
    A->>DB: INSERT report + N detections
    A-->>C: JSON report with image URLs
```

## Design principles

* **One core library, two consumers.** `ml/roaddamage` holds all AI logic (detector wrapper,
  explainability, severity, recommendations, drawing). The command-line scripts and the FastAPI
  service both import it, so the demo uses exactly the code that was evaluated.
* **Configuration over code.** Model path, thresholds, severity rules and recommendation text
  live in YAML (`ml/configs`) or environment variables (`.env`).
* **No fake predictions.** If the weights file is missing, `/health` reports
  `model_loaded: false` and `/api/detect` returns HTTP 503 with an explanation. Nothing is mocked
  in the normal path. (Tests that need a model are skipped when no weights are present.)

## Database schema

One uploaded image can contain several defects, so the data is normalised into two tables:

```mermaid
erDiagram
    REPORTS ||--o{ DETECTIONS : contains
    REPORTS {
        int id PK
        string original_filename
        string image_path
        string annotated_image_path
        string explanation_image_path
        float latitude "nullable"
        float longitude "nullable"
        int image_width
        int image_height
        int num_detections
        string overall_severity "nullable when no damage"
        string overall_priority
        string model_name
        string explanation_method
        float inference_ms
        datetime created_at
    }
    DETECTIONS {
        int id PK
        int report_id FK
        int index_in_image
        string damage_type
        float confidence
        float bbox_x1
        float bbox_y1
        float bbox_x2
        float bbox_y2
        float area_ratio
        string severity
        string severity_explanation
        bool needs_verification
        string recommendation
        string priority
        string explanation_image_path
        float xai_energy_in_box
    }
```

* `reports` holds one row per analysed image: location, file paths and aggregate fields used by
  the map and history views without joins.
* `detections` holds one row per bounding box, with `ON DELETE CASCADE`. Bounding boxes are four
  float columns rather than a JSON string, so they can be queried.
* Aggregates (`num_detections`, `overall_severity`) are denormalised onto `reports` for fast list
  and map queries. They are written once, in the same transaction as the detections.
