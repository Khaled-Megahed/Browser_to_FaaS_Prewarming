# Data Dictionary

This dictionary documents the schemas of the restricted telemetry dataset (not distributed in this public repository) and the 99 engineered ML features computed by [`../ml/source/ml/features.py`](../ml/source/ml/features.py).

## 1. Raw Session NDJSON (`*.jsonl`, Excluded from Public Repo)

Each `.jsonl` file stores one JSON record per line:

- **Line 1 (Session Metadata):** `sid`, `participant`, `input_type`, `declared_device`, `input_device`, `device_reclassified`, `pointer_type`, `viewport_w`, `viewport_h`, `dpr`, `browser_family`, `app_version`, `protocol_version`, `study_version`, `start_epoch_ms`, `initial_credit`, `task_order`, `pilot`, `wheel_check`, `wheel_why`.
- **Subsequent Lines (Telemetry Chunks):** `{seq, tStart, s: [...], e: [...]}` where:
  - `s` records pointer/scroll/DOM/app samples: `t, dt, x, y, vx, vy, sx, sy, svy, sd, pt, h, hd, nn, r, cn, sl, sf, fr`
  - `e` records discrete events: `fn_call`, `click`, `hover_enter`, `hover_leave`, `layout`, `pageview`, `visibility`, `resize`, `field_focus`, `field_blur`, `field_input`, `wheel`, `prediction`, `task_start`, `task_end`, `session_end`, `pagehide`.

## 2. Processed CSV Schemas (`14` Files, Excluded from Public Repo)

Generated from raw `.jsonl` traces by `application/source/tools/export.js` and `export_profile_rules.js`:

| File | Rows | Cols | Description |
|---|---:|---:|---|
| `sessions.csv` | 22 | 40 | One row per valid participant session (`declared_device`, `input_device`, viewport, `duration_ms`, `effective_hz`, `valid=1`). |
| `samples.csv` | 81,228 | 44 | Exported pointer, scroll, hover, route, app-state, `nn[1..5]` DOM geometry, and `is_task_ui` rows (`is_task_ui=1` on `6,492` rows). |
| `labeled.csv` | 81,228 | 48 | `samples.csv` + `next_target_fn`, `time_to_click_ms`, `label_valid`, `session_valid` (`74,263` raw eligible → `74,226` boundary-clean). |
| `events.csv` | 27,124 | 19 | Discrete session events (`209` post-session events with `t_ms > duration_ms` removed in Python audit). |
| `fn_calls.csv` | 710 | 15 | Raw logical function invocations (`694` deduplicated at `300 ms`; `691` boundary-clean `t_ms <= duration_ms`). |
| `target_map.csv` | 23,878 | 17 | Layout snapshots mapping `target_id` → `target_fn` (`304` unique FaaS IDs, `0` conflicts, `161` non-FaaS IDs). |
| `shadow_hits.csv` | 694 | 13 | Deduplicated function requests with `already_warm` and `is_zero_motion_click` (`691` clean → `473` warm, `218` cold at `90 s`). |
| `shadow_issues.csv` | 0 | 8 | Empty header file (Shadow Mode issues zero live prewarms). |
| `rule_baseline_hits.csv` | 694 | 14 | JS Rule Baseline request replay (`study_default` `90 s`, `691` clean → `147/218` hits = `67.4%`). |
| `rule_baseline_issues.csv` | 207 | 12 | Accepted JS Rule Baseline prewarms (`90 s`: `147` hit, `60` wasted). |
| `rule_baseline_hits_knative.csv` | 694 | 14 | JS Rule Baseline replay (`knative_like`: `60 s` KA, `1.15x` cold; `269` clean cold requests). |
| `rule_baseline_issues_knative.csv` | 285 | 12 | Accepted JS Rule Baseline prewarms under `knative_like`. |
| `rule_baseline_hits_openwhisk.csv` | 694 | 14 | JS Rule Baseline replay (`openwhisk_like`: `300 s` KA, `0.9x` cold; `184` clean cold requests). |
| `rule_baseline_issues_openwhisk.csv` | 138 | 12 | Accepted JS Rule Baseline prewarms under `openwhisk_like`. |

## 3. Engineered ML Feature Matrix (`99` Features)

Partitioned into **9 atomic modality blocks** (used in 242-fold ablations) and **5 summary groups** (manuscript Table III):

1. `route_one_hot` (`10`): One-hot normalized route templates (`/`, `/books`, `/search`, `/book/:id`, `/book/:id/reviews`, `/cart`, `/checkout`, `/order/:id`, `/start`, `other`).
2. `app_state` (`6`): `cart_count`, `cart_nonempty`, `form_filled_missing`, `form_filled_ratio`, `search_len`, `search_focused`.
3. `scroll` (`4`): `scroll_v_norm`, `abs_scroll_v_norm`, `scroll_depth`, `scroll_roll12_mean`.
4. `declared_device` (`1`): `is_mouse` (populated strictly from `declared_device` at $t = 0$).
5. `pointer_position` (`2`): `x_norm`, `y_norm`.
6. `pointer_kinematics` (`12`): `vx_norm`, `vy_norm`, `speed_norm`, `speed_log`, `heading_sin`, `heading_cos`, `dt_ms_log`, `is_moving`, `speed_roll5_mean`, `speed_roll12_mean`, `speed_roll12_max`, `accel_norm`.
7. `dom_static_geometry` (`19`): `d1_norm`, `d2_norm`, `d1_d2_gap`, plus `fn_min_dist_{f}` (`8`) and `fn_in_top5_{f}` (`8`).
8. `hover_dwell` (`18`): `hover_ms_log`, `dom_hover_ms_log`, plus `fn_hover_{f}` (`8`) and `fn_hover_ms_{f}` (`8`) (union of geometric `hover_id` and native `dom_hover_id`).
9. `dom_motion_alignment` (`27`): `cos1`, `cos2`, `top1_approach`, plus `fn_max_cos_{f}` (`8`), `fn_approach_{f}` (`8`), and `fn_dist_delta_{f}` (`8`).
