# Experimental Results (`experiments/`)

This directory contains **aggregate, non-identifying experimental CSVs and JSON summaries** verified against the manuscript (`../paper/main.tex`). All operational latency, hit/miss, and memory-time metrics are produced by the **offline trace-driven simulator** (`../ml/source/ml/simulator.py`) using configured parameters (`1800–2500 ms` cold starts, `256 MB` uniform capacity, `maxWarm = 2`)—not live FaaS cluster measurements or physical RSS / cloud billing.

Participant-level breakdowns and fold-level prediction arrays are excluded from the public repository for privacy.

## 1. Directory Map & Manuscript Correspondence

| Folder | Experiment & Research Question | Key Output Files | Manuscript Tables / Figures |
|---|---|---|---|
| [`baseline/`](baseline/) | **Main 99-Feature Nested LOPO, OOF Quality & Sensitivity (RQ1, RQ3)**<br>Compares `Selected ML Fixed (Nested)` (RF 22/22), `Selected ML + Cost-Aware`, `Markov`, `ASIP`, `Rule Baseline`, and `Oracle` at 90 s keep-alive (`218` cold requests), plus $W \in \{2,4,6,8\}$, RTT `{0,50,100} ms`, Knative/OpenWhisk profiles, strict 5 s vs. 90 s separation, memory accounting, and outer OOF probability/calibration audits (`74,226` eligible samples). | `nested_lopo_comparison.csv`, `nested_wilcoxon_two_sided.csv`, `nested_objective_w_sensitivity.csv`, `nested_per_function_recall.csv`, `nested_device_breakdown.csv`, `nested_rtt_sensitivity.csv`, `nested_platform_profiles.csv`, `nested_probability_quality.csv`, `nested_feature_importance_clean.csv`, `oof_v1_2_*.csv`, `v2_1_*.csv` | Tables IV, V, VI, VII, X, XI, XII, XIII, XIV; Figs. 2, 3, 4, 5, 6 |
| [`dom_hover/`](dom_hover/) | **Deterministic `DOM-Hover-Only` Benchmark (RQ3)**<br>22-fold Nested LOPO evaluation of causal zero-ML `dom_hover_ms >= T_hover` (`T_hover = 0 ms` selected in 22/22 folds) against `Full_99_RF`, `NoKinematics_RF`, `Rule`, `Markov`, and `ASIP`. | `aggregate_comparison.csv`, `statistical_comparisons.csv`, `validation_checks.json` | Tables IV, V, VI (DOM-Hover row & Holm $m=3$ test) |
| [`keep_alive/`](keep_alive/) | **Keep-Alive Retention Sensitivity `15–90 s` (RQ4)**<br>Replays all frozen policies across `15, 30, 60, 90 s` keep-alive under both Full Trace Replay (`450, 352, 269, 218` cold requests) and Controlled Fixed-218 Cohort (`218` identical cold requests). | `aggregate_full_replay.csv`, `aggregate_fixed_218.csv`, `no_prewarm_reference.csv`, `parity_90s_check.csv`, `statistical_comparisons_between_methods.csv`, `statistical_comparisons_within_method.csv`, `validation_checks.json` | Table VIII |
| [`feature_ablation/`](feature_ablation/) | **242-Fold Signal Ablations & Mechanism Analysis (RQ2)**<br>154 macro-ablation folds (`7` subsets × `22` folds), 88 targeted DOM/Hover decomposition folds (`4` subsets × `22` folds separating `SelectedML` and `RF_Only`), per-function breakdowns, lead-time transition audits, and feature entanglement metrics. | `macro_*.csv`, `decomposition_*.{csv,json}`, `mechanism_*.{csv,json}` | Tables IX, X |
| [`results/`](results/) | **Consolidated Summary Table**<br>Single flat CSV unifying key operational metrics across baseline, keep-alive sensitivity, and feature decomposition runs. | `consolidated_key_metrics.csv` | Cross-table reference |

## 2. Verified Anchor Numbers (Simulated Offline Evaluation)

- **Main `Selected ML Fixed (Nested)` (RF 22/22) at 90 s (`W = 4.0`, `n = 218` cold requests):**
  - Operational 90 s recall: **82.6%** (`180/218`: `134` full hits, `46` partial hits, `38` misses)
  - Operational precision: **81.8%** (`180/220` accepted prewarms)
  - Unused (wasted) prewarms: **40** (`921,600.0 MB·s`)
  - Mean simulated latency saved: **1463.8 ms/cold**
  - p95 simulated latency (Python linear): **1915.0 ms**
  - Total configured speculative memory-time: **1,840,508.4 MB·s** (`921,600.0` unused + `918,908.4` consumed holding)
  - Strict 5 s accepted coverage / readiness: **30.3%** (`66/218`) / **9.2%** (`20/218`); **62.8%** (`113/180`) of hits occur $> 5\text{ s}$ after issuance
- **Deterministic `DOM-Hover-Only` ($T_{\text{hover}} = 0\text{ ms}$) at 90 s:**
  - Operational 90 s recall: **83.0%** (`181/218`: `105` full, `76` partial, `37` misses)
  - Operational precision: **85.8%** (`181/211`)
  - Unused prewarms: **30** (`691,200.0 MB·s`)
  - Mean simulated latency saved: **1265.2 ms/cold** (`1900.0 ms` p95, `1,504,393.4 MB·s` total)
- **Statistical Tests ($N = 22$ participants, two-sided paired Wilcoxon):**
  - `RF Fixed` vs. `Markov` (90 s): mean gain **+139.3 ms**, unadjusted $p = 0.0391$, **Bonferroni-adjusted $p = 0.1172$** (*not statistically significant*)
  - `RF Fixed` vs. `DOM-Hover-Only` (90 s): mean gain **+197.8 ms**, $p = 0.001262$, Holm $p = 0.0038$ ($m=3$) / $0.0050$ ($m=4$) (*significant*)
  - `RF Fixed` vs. `RF + Cost-Aware` (90 s): mean difference **+11.2 ms**, **$p = 0.3720$** (*not statistically significant*)
  - `RF Fixed` vs. `Markov` (15 s Full Replay, `n = 450`): **83.6%** vs. **46.4%** recall, **+432.6 ms/cold**, Holm $p = 2.0 \times 10^{-5}$ (*significant*); `DOM-Hover-Only` uses **27.0% less** configured memory-time (`1,236,356` vs. `1,694,213 MB·s`).
