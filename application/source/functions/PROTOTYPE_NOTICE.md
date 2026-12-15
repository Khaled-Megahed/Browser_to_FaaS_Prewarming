# Prototype Notice — Undeployed Knative Container Stub (`functions/`)

**Important:** The files in this `functions/` directory (`server.js`, `Dockerfile`, `deploy-knative.sh`, `package.json`) are **prototype container/deployment scripts only**.

- `server.js` implements a single toy Node.js HTTP stub simulating synthetic initialization latency via a synchronous `while (Date.now() < end)` busy-wait controlled by `INIT_MS` and `FN`.
- `deploy-knative.sh` targets a local `kind` cluster (`dev.local/bookstore-fn:1`) with `kn service apply`, which was **never executed or used** in the user study or evaluation.
- In the actual live user study (`Shadow Mode`), all eight logical bookstore functions executed **locally in the participant's browser** using JavaScript, `public/js/data.js`, and `localStorage` (`public/js/api.js`), while `tools/serve.js` served static assets and persisted telemetry chunks (`events`, `samples`, `target_map`).
- Cold-start latencies, keep-alive durations, memory-time accounting, and Knative/OpenWhisk profile parameters reported in the paper were produced by **offline trace-driven simulation** (`ml/simulator.py`), NOT by deployed containers on Knative or OpenWhisk.
