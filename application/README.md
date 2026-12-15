# Bookstore Testbed & Shadow Mode Telemetry Collector (`application/`)

## 1. Application Overview

The testbed is an interactive eight-function Arabic/English e-commerce bookstore web application (*Al-Warraq*, 80 catalog items) designed to collect realistic browser-side interaction and application-context telemetry during end-to-end browsing, search, review inspection, cart, checkout, and order confirmation workflows.

All application files reside under [`source/`](source/):

- `source/public/`: Client-side Single-Page Application (`index.html`, `css/style.css`, `covers/` with 80 book cover assets, `js/api.js`, `js/config.js`, `js/data.js`, `js/logger.js`, `js/main.js`, `js/sink.js`, `js/store.js`, `js/covers-manifest.js`, and `js/lib/{code,gate,hover,predictor,queue,tasks,wheel}.js`).
- `source/tools/`: Node.js HTTP telemetry collector (`serve.js`), dataset exporter (`export.js`), platform-profile rule exporter (`export_profile_rules.js`), session auditor (`audit_sessions.js`), rule evaluator (`eval_rule_baseline.js`), shared preprocessing/labeling library (`lib.js`), and cover asset utility (`fetch_covers.js`).
- `source/tests/`: Automated unit test suite (`unit.test.js`, 53 tests) and optional browser E2E test script (`e2e.mjs`).
- `source/data/exclude_sessions.json`: Exclusion manifest (`RLBB7CHB` researcher test run) used by `tools/export.js` and `tests/unit.test.js`.
- `source/functions/`: **Undeployed container stub only** (`server.js`, `Dockerfile`, `deploy-knative.sh`, `package.json`, `PROTOTYPE_NOTICE.md`). Never deployed or invoked in the study.

## 2. Logical Function-to-Route Mapping & Configured Simulator Parameters

| Logical Function | Primary Route / Context | Configured Cold Start (`config.js`) |
|---|---|---:|
| `fn-home` | Landing page (`/`) and home navigation | 1800 ms |
| `fn-catalog` | Catalog listing (`/books`) | 2000 ms |
| `fn-search` | Search query and results (`/search`) | 2400 ms |
| `fn-book` | Book detail view (`/book/:id`) | 1900 ms |
| `fn-reviews` | Customer reviews tab (`/book/:id/reviews`) | 1900 ms |
| `fn-cart` | Shopping cart view (`/cart`) | 1800 ms |
| `fn-checkout` | Checkout workflow (`/checkout`) | 2100 ms |
| `fn-invoice` | Order confirmation and receipt (`/order/:id`) | 2500 ms |

## 3. Requirements

- **Node.js:** `v22.20.0` (verified; uses built-in `node:http`, `node:fs`, `node:path`, `node:crypto`, `node:zlib`, `node:test`, `node:assert/strict` for `serve.js`, `export.js`, and `tests/unit.test.js`).
- **Package Manifest (`source/package.json`):**
  - `dependencies`: `firebase-admin` (`^12.7.0`, optional; not required for `npm run serve` or `npm test`)
  - `devDependencies`: `puppeteer-core` (`^23.11.1`, optional; only for `tests/e2e.mjs`)

## 4. Installation and Running Locally

All commands below use scripts verified in [`source/package.json`](source/package.json):

```bash
cd application/source
```

1. **Optional dependency installation** (only needed for optional `tests/e2e.mjs` or Firebase utilities; local server and all 53 unit tests run with Node.js built-ins alone):
   ```bash
   npm install
   ```
2. **Start the local Shadow Mode application and telemetry collector:**
   ```bash
   npm run serve
   ```
   This executes `node tools/serve.js` (serves `public/` and accepts NDJSON telemetry chunks via `/api/*`).
3. **Export raw NDJSON sessions to CSVs** (if you collect local test sessions under `data/`):
   ```bash
   npm run export
   ```
   This executes `node tools/export.js`.

## 5. Running the Automated Tests

```bash
cd application/source
npm test
```

`npm test` runs `node --test tests/unit.test.js`. Verified outcome on the curated repository: **53/53 tests pass (0 failures, 0 skipped)**.

## 6. Shadow Mode Behavior

In `source/public/js/config.js`:

- `mode: 'shadow'` and `liveBase: ''`: No live prewarm HTTP requests are ever dispatched to an external FaaS cluster.
- All eight logical storefront handlers execute **locally in the browser** via `public/js/api.js`, static catalog data (`public/js/data.js`), and `localStorage` (`public/js/store.js`).
- `public/js/logger.js` runs a `setInterval` sampler at `sampleMs = 25` (40 Hz active target) and `idleSampleMs = 500` (2 Hz idle target), tracking pointer kinematics, scroll velocity/depth, native DOM hover (`mouseover` / `mouseleave` / `syncScrollHover` in `lib/hover.js`), top-5 nearest DOM targets, active route template, and form/cart/search state, while `lib/predictor.js` evaluates the deterministic kinematic Rule Baseline in Shadow Mode.
- `tools/serve.js` acts solely as a static file server and NDJSON telemetry ingestion endpoint—not a FaaS runtime.

## 7. Actual Implementation Boundaries

- **Implemented:** Browser SPA, 8 local logical handlers, DOM target mapping, Shadow Mode logging, deterministic JS Rule Baseline, Node.js collector, CSV export/audit tools, and 53 unit tests.
- **Not Implemented in Live Browser:** No live Random Forest inference in the browser, no live browser-to-FaaS prewarm HTTP dispatch, and no live Knative or OpenWhisk cluster execution (`functions/` is an undeployed stub).
