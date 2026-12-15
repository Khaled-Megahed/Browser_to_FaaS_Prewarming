# Known Limitations & Threats to Validity

Consistent with Section V-B of [`../paper/main.tex`](../paper/main.tex), this project has the following explicit internal, external, and construct validity limitations:

## 1. Internal Validity

- **In-Page Study Overlay:** Task instructions rendered in an overlay could influence user pacing or inject non-natural pointer paths; all `is_task_ui = 1` samples (`6,492` rows) were excluded from training eligibility and suppressed via causal runtime gating ($g_t = 1$) during replay.
- **Post-Session Boundary Cleaning:** Removing `209` post-session events ($t > t_{\text{end}}$) reclassified `37` labels (`RZKY45UY`) as right-censored and right-censored one unclosed visibility interval; reported transparently as a boundary-cleaned protocol rather than claiming universal zero leakage.
- **Rule Baseline Logging:** Browser logs recorded post-slot accepted Rule Baseline prewarms (`207` at 90 s) rather than pre-slot raw candidates, making raw candidate opportunity observable for ML, DOM-Hover, Markov, and ASIP but not Rule Baseline.
- **Multiplicity Families:** The original 90 s three-comparison Bonferroni family was protocol-defined rather than preregistered prior to data collection; diagnostic outer-OOF threshold sweeps are kept strictly isolated from policy selection.

## 2. External Validity

- **Cohort & Hardware Scope:** Data come from `22` participants (`8` external mouse, `14` laptop touchpad) interacting with a single desktop/laptop eight-function e-commerce bookstore SPA (*Al-Warraq*). Subgroup sample sizes are small and imbalanced; device breakdowns are descriptive only.
- **Unseen Domains & Mobile Touch:** Findings may not generalize to other application domains, deeper microservice DAGs, or hover-free touch mobile devices lacking pointer trajectories and hover dwell.
- **Session-Opening Causal Ceiling:** Across all methods and retention windows, `22` session-opening `fn-home` calls occur before the first telemetry tick, imposing an external causal ceiling on entry-point recall.

## 3. Construct Validity

- **Shadow Mode Execution:** Local browser handlers executed in JS, so participants never experienced real `1.8–2.5 s` cold-start delays that could alter interaction pacing.
- **Configured Cold Starts & Linear Memory-Time:** Cold-start durations (`1800–2500 ms`) are fixed configured simulator values rather than stochastic container-boot/image-pull distributions on Knative or OpenWhisk, and `MB·s` reflects linear configured `256 MB` capacity—not physical RSS or cloud provider billing.
- **Coupled Simulator Keep-Alive Timer:** The simulator couples speculative slot TTL and invoked warm TTL to a single shared `keep_alive_ms` timer and treats in-window arrivals as warm without modeling queue-proxy contention (audited separately for the `1/691` overlapping request in Section IV-J).
- **Zero Client Inference Overhead Assumption:** `15–90 s` keep-alive and `0–100 ms` RTT sweeps assume `0 ms` client ML CPU/inference latency; live Web Worker / WebAssembly inference overhead was not measured.
- **JS–Python Parity Scope:** Exact row-by-row parity was verified for the deterministic Rule Baseline, not a live browser ML runtime.
- **Observational Ablation Couplings:** Irreducible couplings (`d1 = 0` inside `DOM_Static_Only_19` and `syncScrollHover` inside `dom_hover_id`) prevent randomized causal claims; non-significant Wilcoxon outcomes (e.g., 90 s Markov vs. RF Fixed, `NoKinematics` vs. `Full_99`, or `Pure_DOM_Hover_ML_17` vs. `DOM-Hover-Only`) do not constitute formal statistical equivalence.
