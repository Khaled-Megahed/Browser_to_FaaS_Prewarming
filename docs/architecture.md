# System Architecture

To maintain strict scientific transparency, the architecture is organized into **three separate layers**: two implemented layers (live Shadow Mode telemetry collection and offline Python ML/simulation evaluation) and one conceptual future deployment layer.

```mermaid
flowchart LR
    subgraph L1["1. Implemented — Browser Shadow Mode Collection"]
        SPA["Al-Warraq Bookstore SPA<br/>(8 local JS handlers in api.js)"]
        LOG["Shadow Mode Logger<br/>(40 Hz active / 2 Hz idle)<br/>DOM geom, hover, scroll, app state, kinematics"]
        SRV["Node.js HTTP Collector<br/>(tools/serve.js -> NDJSON)"]
        SPA --> LOG --> SRV
    end

    subgraph L2["2. Implemented — Offline Python Evaluation & Simulator"]
        EXP["Boundary-Clean Audit & Labeling<br/>(t <= t_end, 5000 ms horizon, 99 features)"]
        LOPO["22-Fold Nested LOPO + Ablations<br/>(3-fold GroupKFold, 4 ML families + DOM-Hover)"]
        SIM["Trace-Driven FaaS Simulator<br/>(1800-2500 ms L_cold, 256 MB, maxWarm=2, 15-90 s KA)"]
        EXP --> LOPO --> SIM
    end

    subgraph L3["3. Conceptual — Proposed Future Live FaaS Deployment (Not Implemented)"]
        WASM["In-Browser Lightweight ML<br/>(Web Worker / WASM)"]
        CTRL["FaaS Control Plane<br/>(Knative / OpenWhisk)"]
        WASM -. "Prewarm hints over RTT (future)" .-> CTRL
    end

    SRV -- "Exported CSV traces" --> EXP
    L1 -. "Proposed runtime path" .- L3
```

---

## Layer 1 — Implemented Browser Shadow Mode Collection

- **Bookstore Testbed (`application/source/public/`):** Eight logical storefront workflows (`fn-home`, `fn-catalog`, `fn-search`, `fn-book`, `fn-reviews`, `fn-cart`, `fn-checkout`, `fn-invoice`) execute **locally in the browser** using `public/js/api.js`, static catalog data (`data.js`), and `localStorage` (`store.js`).
- **Shadow Mode Telemetry (`config.js`, `logger.js`, `lib/hover.js`, `lib/predictor.js`):** With `mode = 'shadow'` and `liveBase = ''`, `setInterval` samples interaction frames every `25 ms` (40 Hz active) and `500 ms` (2 Hz idle). No live HTTP prewarm requests are sent.
- **Node.js Collector (`tools/serve.js`):** Serves static SPA assets and stores chunked NDJSON telemetry payloads (`/api/*`). It does not execute serverless containers.

## Layer 2 — Implemented Offline Python Evaluation and Trace-Driven Simulation

- **Export & Boundary-Clean Audit (`tools/export.js` + Python pipeline):** Converts raw NDJSON traces to CSVs, removes `209` post-session events ($t > t_{\text{end}}$), reclassifies `37` post-session labels as right-censored (`label_valid = 0`), excludes `6,492` study task-overlay rows (`is_task_ui = 1`), and yields `74,226` clean training-eligible samples and `691` deduplicated invocations.
- **Feature Engineering (`ml/source/ml/features.py`):** Extracts `99` viewport-normalized features across 5 summary groups (9 atomic ablation blocks) using `declared_device` ($t = 0$) to avoid post-hoc leakage.
- **Nested LOPO & Baselines (`ml/scripts/` & `ml/source/ml/baselines.py`):** Runs 22-fold participant-held-out outer CV with 3-fold `GroupKFold` inner selection (`LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `MLP`), alongside `DOM-Hover-Only`, `Rule Baseline`, `Server-Side Markov`, `Page-Level ASIP`, and `Oracle`.
- **Trace-Driven Simulator (`ml/source/ml/simulator.py`):** Replays `691` requests against `real-warm` and `prewarm-slot` sets (`maxWarm = 2`, uniform `256 MB` tier, `1800–2500 ms` configured cold starts, `15–90 s` / `300 s` keep-alive, `0–100 ms` simulated RTT).

## Layer 3 — Proposed Future Live FaaS Deployment (Conceptual Only)

- **Not Built / Not Evaluated:** In a future production system, a lightweight model (e.g., JS or WebAssembly in a Web Worker) would emit rate-limited prewarm hints over the network to a FaaS control plane (such as Knative or OpenWhisk) that initializes idle runtime pods without executing side-effecting handlers.
- The files under `application/source/functions/` (`server.js`, `Dockerfile`, `deploy-knative.sh`) are an **undeployed prototype container stub** and were never used in the user study or experimental evaluation.
