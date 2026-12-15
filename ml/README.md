# Machine Learning & Trace-Driven Simulation (`ml/`)

This directory contains the offline Python feature engineering, Nested Leave-One-Participant-Out (LOPO) training/selection, baseline implementations, trace-driven FaaS simulator, and experiment/audit scripts.

## 1. Directory Organization

- [`source/ml/`](source/ml/): Core reusable Python package:
  - `config.py`: 8 logical functions, 9 classes (`none` + 8 functions), configured simulator cold-start durations (`1800–2500 ms`), uniform `256 MB` memory tier, `DEFAULT_KEEP_ALIVE_MS = 90000.0`, `DEFAULT_MAX_WARM = 2`, `PLATFORM_PROFILES`, and `KNOWN_ROUTE_TPLS`.
  - `features.py`: Builds the 99 viewport-normalized browser-side features (`build_feature_matrix()`) and causal DOM target lookup (`build_target_fn_lookup()`).
  - `simulator.py`: Trace-driven FaaS warm-pool simulator (`load_requests_from_out()`, `apply_slot_constraints()`, `simulate_prewarms()`, `summarize_simulation()`).
  - `baselines.py`: Server-Side Markov transition model (`fit_markov_transitions`, `predict_markov_prewarms`), Page-Level ASIP route model (`extract_page_entries`, `fit_asip_page_probs`, `predict_asip_prewarms`), and Oracle upper bound (`generate_oracle_prewarms`).
  - `train_eval.py`: Exposes `CLS_TO_IDX` and `build_models(seed=42)` for the four candidate model families (legacy general-CV `run_pipeline()` was intentionally removed to avoid confusion with Nested LOPO).
- [`configs/`](configs/): Experiment configurations and frozen feature-group/subset definitions (`ablation_feature_groups.{json,csv}`, `feature_decomposition_subset_definitions.{json,csv}`, `dom_hover_config.json`, `keep_alive_config.json`, `feature_decomposition_config.json`, `feature_entanglement_stats.json`).
- [`scripts/`](scripts/): Experiment and verification scripts:
  - `ablation/run_ablation_sk161.py`: 154-fold (`7` subsets × `22` outer folds) Nested LOPO evaluation and `Full_99` control gate (`scikit-learn==1.6.1`).
  - `dom_hover_only/{dom_hover_baseline.py, run_dom_hover_lopo.py}`: 22-fold strictly causal deterministic `DOM-Hover-Only` heuristic baseline.
  - `keep_alive_sensitivity/{run_keep_alive_sensitivity.py, export_rule_ka.mjs}`: Keep-alive replay across `{15, 30, 60, 90} s` under both Full Trace Replay and Controlled Fixed-218 views.
  - `feature_mechanism_analysis/run_feature_mechanism_analysis.py`: Per-function breakdown, lead-time transitions, and feature entanglement statistics.
  - `feature_decomposition/run_feature_decomposition.py`: 88-fold targeted DOM geometry vs. hover dwell decomposition (`DOM_Static_Only_19`, `Hover_Dwell_Union_18`, `Pure_DOM_Hover_ML_17`, `DOM_Static_Plus_Hover_37`).
  - `audit/{posthoc_reconstruct_v2_1.py, posthoc_oof_probability_audit_v1_2.py, diagnose_oof_logloss_v1.py}`: Independent post-hoc reconstruction (`306/306` checks), strict 5 s vs. 90 s horizon separation, memory-time decomposition, and outer OOF probability/calibration audits.

## 2. Prediction Task & Evaluation Protocol

- **9-Class Prediction Target:** $y_t \in \{\text{none}\} \cup \mathcal{F}$, identifying the next deduplicated logical FaaS function invoked strictly within $(t, t + 5000\text{ ms}]$ (and within the session boundary $t_{\text{req}} \le t_{\text{end}}$), or `none` otherwise.
- **Boundary-Clean Filtering:** Removes 209 post-session events ($t > t_{\text{end}}$), reclassifies 37 post-session labels as right-censored (`label_valid = 0`), excludes `is_task_ui = 1` overlay intervals (`6,492` rows), and retains **74,226** clean training-eligible samples across **22** participants (`691` deduplicated requests; `218` default 90 s cold requests).
- **99 Engineered Features:** Viewport-normalized features across five summary groups (pointer kinematics & input state: 16; rolling temporal kinematics: 5; route & app state: 16; top-$k$ target summary: 6; per-function intent across 8 functions: 56). Uses `declared_device` at $t = 0$ for `is_mouse` to prevent post-hoc metadata leakage.
- **Nested LOPO (22 Outer Folds × 3-Fold Inner `GroupKFold`):**
  - Each of the 22 participants is held out once as the unseen test fold (21 training participants per fold).
  - Inside each outer training split (`seed = 42`), four candidate models are evaluated via 3-fold participant-grouped inner CV by multi-class log-loss:
    1. `LogisticRegression` (median-imputed, standardized, `max_iter=300`) — mean inner log-loss `1.2709 ± 0.0218`
    2. `RandomForest` (median-imputed, `n_estimators=200`, `max_depth=14`, `min_samples_leaf=5`) — mean inner log-loss `1.1059 ± 0.0121`
    3. `HistGradientBoosting` (`max_iter=150`, `max_depth=6`, `learning_rate=0.06`, `min_samples_leaf=50`, `l2_regularization=5.0`) — mean inner log-loss `1.3400 ± 0.0274`
    4. `MLP` (median-imputed, standardized, `hidden_layer_sizes=(64, 32)`, `alpha=1e-3`, `batch_size=256`, `max_iter=35`) — mean inner log-loss `2.2684 ± 0.0687`
  - **Random Forest was selected unanimously in 22/22 outer folds** on `Full_99`.
- **Policy Threshold Tuning & Causal Gating:** Thresholds ($\tau$ for Fixed-Threshold ML, $\lambda$ for Cost-Aware utility gating, $T_{\text{hover}}$ for DOM-Hover, and Markov/ASIP thresholds) are selected inside inner CV using $\text{MeanSaved}_{\text{ms}} - W \times \text{WastedCount}$ (primary $W = 4.0$). Probabilities are smoothed via causal EMA ($\alpha = 0.6$) with runtime suppression $g_t = 1$ on task UI, hidden tabs, or empty targets.

## 3. Environment Setup & Verification Commands

Install exact pinned dependencies (Python `3.12.7`):

```bash
pip install -r requirements.txt
```

Verify core ML module imports and definitions without requiring restricted participant traces:

```bash
python -c "import sys; sys.path.insert(0, 'ml/source'); from ml.config import FUNCTIONS, CLASSES, COLD_START_MS; from ml.features import build_feature_matrix; from ml.simulator import simulate_prewarms; from ml.baselines import generate_oracle_prewarms; from ml.train_eval import build_models; print(len(FUNCTIONS), len(CLASSES), list(build_models(42)))"
```

Verify syntax across all Python scripts:

```bash
python -m compileall -q ml/
```

## 4. Full Re-Training Note (Restricted Data)

Full end-to-end retraining scripts (`run_ablation_sk161.py`, `run_dom_hover_lopo.py`, `run_keep_alive_sensitivity.py`, `run_feature_mechanism_analysis.py`, `run_feature_decomposition.py`) require the processed participant dataset CSVs (`data/processed_dataset/`), which are **not publicly included** in this repository for participant privacy (see [`../data/README.md`](../data/README.md)). Where authorized access to the processed CSVs is available, set `PROCESSED_DATA_DIR` (and `RAW_DATA_DIR` for `export_rule_ka.mjs`) and run scripts in order:

```bash
python ml/scripts/ablation/run_ablation_sk161.py
python ml/scripts/dom_hover_only/run_dom_hover_lopo.py
node ml/scripts/keep_alive_sensitivity/export_rule_ka.mjs
python ml/scripts/keep_alive_sensitivity/run_keep_alive_sensitivity.py
python ml/scripts/feature_mechanism_analysis/run_feature_mechanism_analysis.py
python ml/scripts/feature_decomposition/run_feature_decomposition.py
```
