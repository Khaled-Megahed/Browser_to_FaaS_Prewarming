# Scripts Index (`scripts/`)

All runnable project scripts are co-located with their respective modules rather than duplicated here:

- **Application & Data Export Scripts (`application/source/tools/`):**
  - `serve.js` (`npm run serve`): Static web server + NDJSON Shadow Mode telemetry collector.
  - `export.js` (`npm run export`): Raw NDJSON session converter (`sessions.csv`, `samples.csv`, `labeled.csv`, `events.csv`, `fn_calls.csv`, `target_map.csv`, `shadow_*`, `rule_baseline_*`).
  - `export_profile_rules.js`: Generates `knative_like` and `openwhisk_like` rule baseline replay CSVs.
  - `audit_sessions.js`: Summarizes session validity, effective Hz, and exclusion reasons.
  - `eval_rule_baseline.js`: Evaluates the deterministic JS Rule Baseline against raw sessions.
  - See [`../application/README.md`](../application/README.md) for usage.

- **ML, Simulation & Statistical Scripts (`ml/scripts/`):**
  - `ablation/run_ablation_sk161.py`: 154-fold Nested LOPO ablation + `Full_99` control gate.
  - `dom_hover_only/run_dom_hover_lopo.py`: 22-fold causal deterministic `DOM-Hover-Only` baseline.
  - `keep_alive_sensitivity/export_rule_ka.mjs` & `run_keep_alive_sensitivity.py`: 15–90 s keep-alive sensitivity replay.
  - `feature_mechanism_analysis/run_feature_mechanism_analysis.py`: Per-function breakdown, lead-time transitions, and feature entanglement audit.
  - `feature_decomposition/run_feature_decomposition.py`: 88-fold targeted DOM geometry vs. hover dwell decomposition.
  - `audit/posthoc_reconstruct_v2_1.py`, `posthoc_oof_probability_audit_v1_2.py`, `diagnose_oof_logloss_v1.py`: Independent reconstruction and OOF probability audits.
  - See [`../ml/README.md`](../ml/README.md) for usage.
