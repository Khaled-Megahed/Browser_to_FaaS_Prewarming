# Implementation Boundaries

This document explicitly distinguishes what was **actually implemented and executed**, what was **simulated offline**, and what was **not implemented** (proposed future work).

| Component | Status | Exact Details |
|---|---|---|
| Bookstore SPA (*Al-Warraq*, 80 books) | **Implemented** | Browser SPA running in `application/source/public/` |
| Eight logical FaaS handlers (`fn-home` .. `fn-invoice`) | **Implemented (Browser-Local)** | Executed locally in JS (`api.js`, `data.js`, `store.js`), not on cloud FaaS containers |
| Shadow Mode telemetry collection | **Implemented** | `mode: 'shadow'` in `config.js`; `setInterval` at `25 ms` / `500 ms`; `syncScrollHover` in `hover.js` |
| Node.js HTTP collector & exporter | **Implemented** | `tools/serve.js` stores NDJSON chunks; `tools/export.js` generates CSVs; 53/53 unit tests pass |
| Boundary-clean audit & 99-feature extractor | **Implemented (Offline Python)** | `ml/source/ml/features.py` + `ml/scripts/` (`74,226` eligible samples, `691` requests) |
| 22-fold Nested LOPO + 242-fold ablations | **Implemented (Offline Python)** | `scikit-learn==1.6.1`, 4 candidate models, `RandomForest` selected 22/22 |
| Prewarm dispatch, cold starts, warm pools, RTT | **Simulated (Offline Python)** | `ml/source/ml/simulator.py` (`1800–2500 ms` configured cold starts, `256 MB`, `maxWarm=2`, `15–300 s` KA, `0–100 ms` RTT) |
| Configured memory-time (`MB·s`) | **Simulated (Offline Accounting)** | Linear product of configured `256 MB` tier × holding/unused seconds — **not physical RSS or cloud billing** |
| Live browser-to-FaaS prewarm HTTP calls | **Not Implemented** | Zero live prewarm requests were ever sent (`liveBase: ''`) |
| Live in-browser Random Forest / WASM inference | **Not Implemented** | All ML training and inference ran offline in Python |
| Live Knative / OpenWhisk cluster deployment | **Not Implemented** | `application/source/functions/` (`server.js`, `deploy-knative.sh`) is an **undeployed container stub only** |
| Real-user exposure to cold-start delays | **Not Implemented** | Because handlers ran locally in Shadow Mode, participants experienced local JS execution rather than `1.8–2.5 s` cloud stalls |
