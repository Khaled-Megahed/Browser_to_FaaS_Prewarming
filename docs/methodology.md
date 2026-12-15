# Research Methodology

This document summarizes the end-to-end methodology connecting Shadow Mode data collection, offline feature extraction, Nested LOPO evaluation, trace-driven FaaS simulation, and statistical testing.

## 1. Problem Formulation

At each sampled interaction frame $t$, we formulate next-function invocation prediction as a 9-class supervised classification problem over $\mathcal{C} = \{\text{none}\} \cup \mathcal{F}$, where $\mathcal{F}$ contains the eight logical bookstore functions. The ground-truth label $y_t$ is the next deduplicated logical function invocation (`300 ms` deduplication window) occurring strictly within $(t, t + 5000\text{ ms}]$ and within the session boundary ($t_{\text{req}} \le t_{\text{end}}$), or `none` if no invocation occurs within that 5-second lookahead.

## 2. Data Collection & Boundary-Clean Audit (`Audit v3.4.1-boundary-clean`)

1. **Cohort Selection:** From 37 recorded remote sessions, 14 incomplete sessions (`< 3` tasks and missing `session_end`) and 1 researcher deployment test run (`RLBB7CHB`) were excluded, leaving **22 valid participants** (`8` external mouse, `14` laptop touchpad by `declared_device` at $t = 0$).
2. **Temporal Boundary Cleaning:**
   - Removed `209` post-session events ($t > t_{\text{end}}$), reducing deduplicated requests from `694` to `691` (`473` already-warm, `218` cold at 90 s keep-alive).
   - Reclassified `37` samples in `RZKY45UY` whose `fn-catalog` label originated from a post-session invocation to `none` with `label_valid = 0` (`right_censored`), yielding `74,226` clean training-eligible samples (`is_task_ui == 0 & label_valid == 1`).
   - Right-censored one unclosed in-session `visibility: hidden` span at $t_{\text{end}}$ and verified causal `target_map` lookups ($t_{\text{map}} \le t_{\text{sample}}$) with `0` causal misses or mismatches.

## 3. Feature Representation (99 Viewport-Normalized Features)

To generalize across resolutions and hardware (`ml/source/ml/features.py`):

- Coordinates and velocities are normalized by viewport dimensions ($W_{\text{vp}}, H_{\text{vp}}$) and diagonal $D = \sqrt{W_{\text{vp}}^2 + H_{\text{vp}}^2}$.
- Per-session DOM target maps project the top-5 nearest interactive DOM elements onto the 8 functions $\mathcal{F}$, computing $d_{\min}(f)$, $\cos_{\max}(f)$, top-5 membership, 4-sample distance delta $\Delta d(f)$, union hover/dwell features (`hover_id` $\cup$ `dom_hover_id`), and directional approach score $a_t(f) = \max_{k \in \mathcal{K}_t(f)} \frac{\max(0, \cos_k)}{d_{k,\text{norm}} + 0.05}$.
- Route templates (10 one-hot), cart/form/search state (6), scroll dynamics (4), and `declared_device` (1) complete the 99 features.

## 4. Strict Causal Nested LOPO & Policy Gating

- **Outer Loop (22 folds):** Each participant is held out once (21 training participants per fold).
- **Inner Loop (3-fold `GroupKFold`, `seed = 42`):** Selects among `LogisticRegression`, `RandomForest`, `HistGradientBoosting`, and `MLP` by minimum inner out-of-fold multi-class log-loss. Random Forest was selected in **22/22** folds on `Full_99`.
- **Inner Threshold Tuning:** Policy thresholds ($\tau$ for Fixed ML, $\lambda$ for Cost-Aware utility gating, $T_{\text{hover}}$ for `DOM-Hover-Only`, and thresholds for Markov/ASIP) maximize $\text{MeanSaved}_{\text{ms}} - W \times \text{WastedCount}$ (primary $W = 4.0$, sensitivity $W \in \{2,4,6,8\}$) over pooled inner out-of-fold predictions.
- **Causal EMA & Suppression:** Predicted probabilities are smoothed via $\hat{p}_t(f) = \alpha P(f \mid \mathbf{x}_t) + (1-\alpha)\hat{p}_{t-1}(f)$ ($\alpha = 0.6$) when $g_t = 0$, and decayed by $0.5$ with zero emissions when $g_t = 1$ (task overlay, hidden tab, or no visible targets).

## 5. Trace-Driven Simulation & Five-Concept Horizon Separation

The simulator (`ml/source/ml/simulator.py`) replays the 691 requests against `real-warm` and `prewarm-slot` container sets (`maxWarm = 2`, uniform `256 MB`, `L_cold` in `1800–2500 ms`):

1. **Raw prediction candidates (pre-slot)** vs. **Accepted prewarms (post-slot)**.
2. **Strict 5 s accepted coverage and precision** (prewarm targets the strictly next deduplicated cold call inside `(0, 5000 ms]`).
3. **Strict 5 s full readiness** (strict 5 s accepted prewarm with $\Delta t_{\text{eff}} = \max(0, t_{\text{req}} - t_{\text{pw}} - \text{RTT}) \ge L_{\text{cold}}(f)$).
4. **Operational warm-pool hits ($> 5\text{ s}$)** served warm from retained containers within $T_{\text{KA}}$.
5. **Configured Memory-Time (`MB·s`):** Sum of unused expired prewarm waste $M(f)\cdot T_{\text{KA}}$ and consumed pre-hit holding $M(f)(t_{\text{req}} - t_{\text{pw}})/1000$.

## 6. Statistical Testing

All significance tests use two-sided paired Wilcoxon signed-rank tests across $N = 22$ held-out participants with 5,000-resample participant bootstrap 95% confidence intervals and explicit multiplicity adjustment families (Bonferroni $m = 3$ for 90 s primary baselines; Holm-Bonferroni $m = 3$ / $m = 4$ / $m = 5$ / $m = 6$ for DOM-Hover, keep-alive sensitivity, and ablations).
