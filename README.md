# Browser-Side Interaction and Context Signals for Proactive FaaS Prewarming: A Trace-Driven Evaluation

**Author:** Khaled Mohamed Taha — Department of Computer Science, Mansoura University, Egypt  
**Category:** Research Paper / Machine Learning / Serverless Computing (AI-2 Projects 2026)  
**Repository:** https://github.com/Khaled-Megahed/Browser_to_FaaS_Prewarming

> **Scientific & Implementation Scope Notice:** This project evaluates proactive Function-as-a-Service (FaaS) prewarming using **Shadow Mode** browser telemetry collected from an eight-function bookstore web application (handlers ran locally in JavaScript) paired with **offline Python ML training** and an **offline trace-driven simulator**. **No live browser-to-FaaS prewarm HTTP requests were dispatched, no live in-browser Random Forest inference was executed, and no live Knative or OpenWhisk cluster deployment was performed.** All latency savings and configured memory-time (`MB·s`) figures are offline simulation results rather than live cloud measurements or physical RAM/billing.

---

## 1. Research Overview

This repository contains the manuscript, presentation deck, updated research proposal, bookstore testbed source code, offline ML & trace-driven simulator codebase, and aggregate experimental outputs investigating whether **browser-observable interaction and application-context signals** can predict upcoming logical FaaS function invocations within a strict **5,000 ms** horizon under Nested Leave-One-Participant-Out (LOPO) evaluation.

## 2. Problem Statement

Scale-to-zero FaaS platforms (such as AWS Lambda, Knative, and Apache OpenWhisk) eliminate idle container costs by tearing down inactive instances, incurring multi-second **cold-start delays** (`1800–2500 ms` configured in this study) when a sporadic user action arrives. Keeping every backend function perpetually warm wastes memory and increases autoscaling churn.

## 3. Research Motivation and Gap

Within our reviewed **15-study corpus** ([`CITATION_AND_REFERENCES.md`](CITATION_AND_REFERENCES.md)):
- **Browser interaction & prefetching studies** predict UI clicks, next URLs, or read-only content/tile fetches, rather than stateful FaaS container warm pools under multi-second startup deadlines and keep-alive memory locks.
- **Server-side FaaS prewarmers** operate on post-arrival invocation logs or cluster state, leaving intra-page pre-click user behavior unobserved until an HTTP request arrives.
- **Reviewed coarse client-informed approaches** rely on 15 s route-level polling or simulated mobility geofences rather than intra-page DOM geometry, hover dwell, and application state.

We address four research questions (**RQ1–RQ4**): 5 s prediction quality vs. warm-pool retention (**RQ1**), signal-group mechanisms across pointer kinematics, DOM proximity, hover, and app context (**RQ2**), comparison against deterministic `DOM-Hover-Only`, kinematic `Rule`, `Server-Side Markov`, and `Page-Level ASIP` (**RQ3**), and keep-alive tightening from `90 s` down to `15 s` (**RQ4**).

## 4. Architecture Overview

The system separates **implemented** live Shadow Mode collection and offline Python evaluation from **conceptual** future live FaaS deployment (see [`docs/architecture.md`](docs/architecture.md) and [`docs/implementation_boundaries.md`](docs/implementation_boundaries.md)):

```mermaid
flowchart LR
    subgraph L1["1. Implemented: Browser Shadow Mode"]
        A["Bookstore SPA<br/>(8 local JS functions)"] --> B["Telemetry Logger<br/>(40 Hz active / 2 Hz idle)"]
        B --> C["Node.js Collector<br/>(tools/serve.js -> NDJSON)"]
    end

    subgraph L2["2. Implemented: Offline Python ML & Simulator"]
        D["Boundary-Clean Audit<br/>(74,226 eligible samples, 99 features)"] --> E["22-Fold Nested LOPO<br/>(3-fold GroupKFold + Ablations)"]
        E --> F["Trace-Driven Simulator<br/>(1800-2500 ms L_cold, 256 MB, maxWarm=2)"]
    end

    subgraph L3["3. Conceptual: Future Live FaaS (Not Built)"]
        G["In-Browser ML<br/>(Web Worker / WASM)"] -. "Future prewarm hints" .-> H["Knative / OpenWhisk<br/>Control Plane"]
    end

    C -- "Exported CSV traces" --> D
```

## 5. Dataset Summary

- **Testbed:** *Al-Warraq* eight-function e-commerce bookstore SPA (`fn-home`, `fn-catalog`, `fn-search`, `fn-book`, `fn-reviews`, `fn-cart`, `fn-checkout`, `fn-invoice`).
- **Cohort:** `37` recorded sessions → **`22` valid participants** (`8` external mouse, `14` laptop touchpad by `declared_device` at $t=0$; `14` incomplete sessions and `1` researcher test run `RLBB7CHB` excluded).
- **Volume & Boundary Audit (`Audit v3.4.1-boundary-clean`):** `81,228` raw samples (`39.8 Hz` active median / `2.0 Hz` idle median), `209` post-session events ($t > t_{\text{end}}$) removed, `37` post-session labels reclassified as right-censored, `6,492` study task-overlay rows (`is_task_ui = 1`) excluded → **`74,226` clean training-eligible samples** and **`691` deduplicated invocations** (`473` warm, `218` cold at 90 s keep-alive).

## 6. Feature Engineering

`99` viewport-normalized features (`ml/source/ml/features.py`) across five summary groups (detailed in [`data/data_dictionary.md`](data/data_dictionary.md)):

| Feature Group | Key Signals | Count |
|---|---|---:|
| Pointer kinematics & input state | Normalized $(x, y, v_x, v_y)$, speed, heading $\sin/\cos$, scroll velocity/depth, hover dwell, `declared_device` (`is_mouse`) | 16 |
| Rolling temporal kinematics | 5- and 12-sample rolling mean/max speed, normalized acceleration, 12-sample rolling scroll | 5 |
| Route & application state | 10 one-hot normalized route templates, cart count/non-empty, form fill ratio/missing, search length & focus | 16 |
| Top-$k$ target summary | $d_{1,\text{norm}}, d_{2,\text{norm}}$, distance gap $d_2 - d_1$, $\cos_1, \cos_2$, top-1 approach score | 6 |
| Per-function intent ($7 \times 8$ fns) | Per-function $d_{\min}(f)$, $\cos_{\max}(f)$, in-top-5, directional approach $a_t(f)$, union hover flag, log hover dwell, $\Delta d(f)$ | 56 |
| **Total** | | **99** |

## 7. ML Methodology

- **Task:** 9-class supervised prediction over $\{\text{none}\} \cup \mathcal{F}$ targeting the next deduplicated invocation strictly inside $(t, t + 5000\text{ ms}]$.
- **Nested LOPO:** `22` participant-held-out outer folds × `3`-fold `GroupKFold` inner selection (`seed = 42`) among `LogisticRegression`, `RandomForest`, `HistGradientBoosting`, and `MLP` by inner multi-class log-loss. **Random Forest was selected in 22/22 outer folds** (`1.1059` mean inner log-loss).
- **Threshold & Gating:** Thresholds ($\tau$, $\lambda$, $T_{\text{hover}}$) tune inner-CV $\text{MeanSaved}_{\text{ms}} - W \times \text{WastedCount}$ ($W = 4.0$ primary), followed by causal EMA smoothing ($\alpha = 0.6$), runtime suppression ($g_t = 1$ on task UI / hidden tab / no visible targets), and `maxWarm = 2` slot constraints.
- **Horizon Separation & Ablations:** Separates strict 5 s accepted coverage/readiness from $> 5\text{ s}$ warm-pool hits across `15–90 s` keep-alive and `242` outer ablation folds (`154` macro + `88` DOM/Hover decomposition). See [`docs/methodology.md`](docs/methodology.md).

## 8. Experimental Evaluation & Main Results

All operational metrics below come from the **offline trace-driven simulator** (`1800–2500 ms` configured cold starts, `256 MB` uniform tier, `maxWarm = 2`).

### Primary 90 s Keep-Alive Operational Comparison ($W = 4.0$, $n = 218$ Cold Requests)

| Method | Op. 90 s Recall | Op. Precision | Unused Prewarms | Mean Sim. Saved | Sim. p95 | Config. Memory-Time |
|---|---:|---:|---:|---:|---:|---:|
| No Prewarming | 0.0% | 0.0% | 0 | 0.0 ms | 2500.0 ms | 0 MB·s |
| Rule Baseline | 67.4% | 71.0% | 60 | 1236.9 ms | 2400.0 ms | 2,406,707.5 MB·s |
| Server-Side Markov (Nested) | 66.5% | 69.0% | 65 | 1318.5 ms | 2400.0 ms | 2,736,140.5 MB·s |
| Page-Level ASIP (Nested) | 63.8% | 75.1% | 46 | 1253.8 ms | 2400.0 ms | 2,127,932.4 MB·s |
| `DOM-Hover-Only` ($T_{\text{hover}} = 0\text{ ms}$) | **83.0%** | **85.8%** | **30** | 1265.2 ms | **1900.0 ms** | **1,504,393.4 MB·s** |
| **`Selected ML Fixed (Nested)` (RF 22/22)** | **82.6%** | **81.8%** | **40** | **1463.8 ms** | **1915.0 ms** | **1,840,508.4 MB·s** |
| `Selected ML + Cost-Aware (Nested)` | 82.1% | 82.1% | 39 | 1457.7 ms | 1900.0 ms | 1,757,682.3 MB·s |
| Oracle (Upper Bound) | 100.0% | 100.0% | 0 | 1877.2 ms | 1495.1 ms | 104,815.1 MB·s |

### Key Quantitative Findings

- **Horizon Separation (90 s):** `Selected ML Fixed` achieves `0.5874` outer OOF Top-1 accuracy, `0.4333` 8-function Macro-F1, and `1.0810` clipped log-loss (`1.0855` raw). In simulation, strict 5 s accepted coverage is **30.3%** (`66/218`) and strict 5 s full readiness is **9.2%** (`20/218`), while **62.8%** (`113/180`) of operational hits rely on $> 5\text{ s}$ warm-pool retention.
- **Statistical Comparisons at 90 s ($N = 22$, paired Wilcoxon):**
  - `RF Fixed` vs. `Rule`: **+207.1 ms** ($p_{\text{Bonf}} = 0.0066$, significant); vs. `ASIP`: **+202.0 ms** ($p_{\text{Bonf}} = 0.0199$, significant).
  - `RF Fixed` vs. `DOM-Hover-Only`: **+197.8 ms** ($p_{\text{Holm}} = 0.0038$ in $m=3$, significant) by initiating prewarms prior to hover entry (`134` vs. `105` full hits).
  - `RF Fixed` vs. `Markov` at 90 s: **+139.3 ms** (**Bonferroni-adjusted $p = 0.1172$, not statistically significant**).
  - `RF Fixed` vs. `RF + Cost-Aware` at 90 s: **+11.2 ms** (**$p = 0.3720$, not statistically significant**).
- **Keep-Alive Tightening (`90 s → 15 s`, Full Replay $n = 450$):** `Markov` (`46.4%`) and `ASIP` (`40.0%`) collapse, whereas `Full_99_RF` sustains **83.6%** recall (`1296.0 ms` saved; **+432.6 ms/cold** over `Markov`, $p_{\text{Holm}} = 2.0 \times 10^{-5}$), while `DOM-Hover-Only` uses **27.0% less** configured memory-time (`1,236,356` vs. `1,694,213 MB·s`).
- **242-Fold Ablations:** Pure pointer kinematics fail (`0.1180` F1), dropping dynamic kinematics (`NoKinematics`) causes no significant 15–90 s latency drop ($p_{\text{Holm}} \ge 0.566$), static DOM proximity and hover dwell play complementary roles, and application context sharpens calibration and reduces 15 s waste (`409 → 324`).

See [`experiments/README.md`](experiments/README.md) for the complete experiment index and CSV links.

## 9. Limitations

Key limitations (detailed in [`docs/known_limitations.md`](docs/known_limitations.md)) include: `22` participants on a single desktop/laptop bookstore SPA; Shadow Mode execution without real user-experienced cold starts; fixed configured cold-start durations (`1800–2500 ms`) and linear `256 MB` configured `MB·s` rather than physical RSS or cloud billing; zero measured client ML CPU latency; and `22` session-opening `fn-home` calls occurring before the first telemetry frame.

## 10. Repository Structure

```text
Browser_to_FaaS_Prewarming/
├── README.md                              # Project overview (this file)
├── .gitignore                             # Excludes raw traces, .env, node_modules, venvs, build artifacts
├── requirements.txt                       # Pinned Python 3.12.7 dependencies (scikit-learn==1.6.1)
├── LICENSE_STATUS.md                      # Pending license notice & third-party attribution
├── CITATION.cff                           # Machine-readable citation metadata
├── CITATION_AND_REFERENCES.md             # BibTeX + authoritative 15-reference table
├── DATA_PUBLICATION_AND_PRIVACY_REPORT.md # Exclusion audit & privacy assessment
├── GITHUB_PUBLISHING_INSTRUCTIONS.md      # Private-first GitHub creation & push instructions
├── REPOSITORY_INVENTORY.md                # File inventory & directory summary
├── REPOSITORY_VALIDATION_REPORT.md        # 18-point QC & verification results
├── SHA256_MANIFEST.json                   # Integrity checksums for curated files
├── paper/                                 # 15-reference LaTeX source, figures, and 19-page PDF
├── presentation/                          # 16-slide editable PPTX and PDF defense deck
├── proposal/                              # Updated 14-page research proposal PDF, editable HTML/SVG source, build script, and README
├── application/                           # Bookstore SPA, Shadow Mode collector, and 53 unit tests
├── ml/                                    # Offline Python ML package, configs, and experiment scripts
├── experiments/                           # Aggregate, non-identifying experiment CSVs & JSONs
├── data/                                  # Dataset provenance, privacy policy, and data dictionary
├── docs/                                  # Architecture, methodology, reproducibility, boundaries, AI usage, limitations
└── scripts/                               # Index of runnable application & ML scripts
```

## 11. Installation and Usage

### Bookstore Testbed & Unit Tests (`Node.js v22.20.0`)

```bash
cd application/source
npm test        # Runs: node --test tests/unit.test.js (53/53 passing)
npm run serve   # Starts local Shadow Mode server + collector (node tools/serve.js)
```

### Offline ML Package Check (`Python 3.12.7`)

```bash
pip install -r requirements.txt
python -m compileall -q ml/
python -c "import sys; sys.path.insert(0, 'ml/source'); from ml.config import FUNCTIONS, CLASSES; from ml.train_eval import build_models; print(len(FUNCTIONS), len(CLASSES), list(build_models(42)))"
```

## 12. Reproducibility

Exact environment specifications (`Python 3.12.7`, `scikit-learn 1.6.1`, `NumPy 2.4.6`, `pandas 2.2.3`, `SciPy 1.16.3`, `Node.js v22.20.0`), runnable verification steps, and instructions for re-running full Nested LOPO scripts when authorized processed data are supplied are documented in [`docs/reproducibility.md`](docs/reproducibility.md).

## 13. Dataset Availability and Privacy

**Raw participant traces (`.jsonl`) and participant-level processed CSVs are NOT publicly released in this repository** to protect participant behavioral trajectories and honor the study's academic-research-only consent wording. See [`data/README.md`](data/README.md) and [`DATA_PUBLICATION_AND_PRIVACY_REPORT.md`](DATA_PUBLICATION_AND_PRIVACY_REPORT.md).

## 14. Paper, Presentation, and Proposal Links

- **Research Paper (19-page PDF, 15 references):** [`paper/final_paper.pdf`](paper/final_paper.pdf) ([LaTeX source](paper/main.tex), [BibTeX](paper/references.bib))
- **Defense Presentation (16 slides):** [`presentation/AI2_Research_Presentation.pptx`](presentation/AI2_Research_Presentation.pptx) | [`presentation/AI2_Research_Presentation.pdf`](presentation/AI2_Research_Presentation.pdf)
- **Research Proposal (14-page PDF, 15 references):** [`proposal/project_proposal.pdf`](proposal/project_proposal.pdf) ([Editable HTML/SVG source](proposal/project_proposal.html), [README](proposal/README.md))

## 15. Citation & License Status

- **Citation:** See [`CITATION.cff`](CITATION.cff) and [`CITATION_AND_REFERENCES.md`](CITATION_AND_REFERENCES.md).
- **License:** No open-source reuse license has been selected yet; see [`LICENSE_STATUS.md`](LICENSE_STATUS.md).
- **AI Assistance Disclosure:** See [`docs/ai_usage.md`](docs/ai_usage.md) (pending author review).
