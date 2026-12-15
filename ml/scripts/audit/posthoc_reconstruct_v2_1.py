#!/usr/bin/env python3
"""
Post-Hoc Reconstruction of Audit v3.4.1-boundary-clean — Version 2.1 (No Model Retraining).

Key patches over v2:
- Preserves Steps 1-4 and original simulator reproduction workflow intact; saves all
  v2.1 artifacts with `v2_1_` prefixes without modifying v1, v2, or original audit files.
- Fix 1 (Raw-Candidate Opportunity vs. Accepted-Prewarm Readiness):
    Explicitly separates raw-candidate opportunity metrics (counting any sufficiently
    early correct raw candidate regardless of slot rejection) from accepted-prewarm
    readiness metrics (requiring strict next-invocation match within 5 s,
    eff_lead_ms >= cold_start_ms, AND slot_accepted == 1) at candidate, episode,
    and request levels, with cross-table consistency assertions.
- Fix 2 (Incomplete Observation Horizons / Right-Censoring):
    Passes sessions_df (duration_ms) into Step 5-6. For candidates with no subsequent
    invocation (next_req_idx == -1), distinguishes:
      * no_invocation_within_5s (t_ms + 5000 <= duration_ms; evaluable incorrect positive)
      * right_censored (t_ms + 5000 > duration_ms; excluded from evaluable denominators
        and reported separately)
    Splits episodes on censoring status so no episode mixes evaluable and right-censored
    candidates. Never silently discards censored candidates.
- Fix 3 (Validation Gate Reporting):
    Compares raw unrounded differences (cv - rv) against an explicitly documented
    numerical tolerance (VALIDATION_ABS_TOL = 1e-9) before any display rounding, and
    describes scope accurately (selected rows and metrics of the two rounded summary
    tables, not every column of every original audit file).

Run from the repository environment (with AUDIT_DIR and PROCESSED_DATA_DIR configured):
    python ml/scripts/audit/posthoc_reconstruct_v2_1.py
"""

from bisect import bisect_right
import json
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# ==============================================================================
# CONFIGURATION
# ==============================================================================
import os
REPO_ROOT = Path(__file__).resolve().parents[3]
AUDIT_DIR = Path(os.environ.get("AUDIT_DIR", REPO_ROOT / "experiments" / "baseline"))
CKPT_DIR = Path(os.environ.get("CKPT_DIR", AUDIT_DIR / "checkpoints" / "19457212d1d8"))
OUT_DIR = Path(os.environ.get("RECONSTRUCT_OUT_DIR", AUDIT_DIR / "posthoc_reconstruction_v1"))

OUT_REMOTE_DIR = Path(os.environ.get("PROCESSED_DATA_DIR", REPO_ROOT / "data" / "processed_dataset"))
ML_PARENT_CANDIDATES = [
    REPO_ROOT / "ml" / "source",
]

EXPECTED_WS = ["2.0", "4.0", "6.0", "8.0"]
EXPECTED_POLICIES = [
    "Server-Side Markov",
    "Page-Level (ASIP-style)",
    "Selected ML (Fixed)",
    "Selected ML + Cost-Aware",
]
POLICY_TO_SLUG = {
    "No Prewarming": "no_prewarming",
    "Rule Baseline": "rule_baseline",
    "Server-Side Markov": "server_side_markov",
    "Page-Level (ASIP-style)": "page_level_asip",
    "Selected ML (Fixed)": "selected_ml_fixed",
    "Selected ML + Cost-Aware": "selected_ml_cost_aware",
    "Oracle (Upper Bound)": "oracle_upper_bound",
}

EPISODE_GAP_PRIMARY_MS = 500.0
EPISODE_GAP_SENSITIVITY_MS = [100.0, 250.0, 500.0, 1000.0, 2000.0]
PREDICTION_HORIZON_MS = 5000.0

# Explicit raw floating-point tolerance for Step 4 validation against rounded reference CSVs.
VALIDATION_ABS_TOL = 1e-9


def _locate_ml_parent() -> Path:
    for p in ML_PARENT_CANDIDATES:
        if (p / "ml" / "simulator.py").exists():
            return p
    raise FileNotFoundError(
        f"Cannot locate ml/simulator.py in any of: {[str(p) for p in ML_PARENT_CANDIDATES]}"
    )


def _r1(v: float) -> float:
    return round(float(v), 1)


def _pct(a: float, b: float) -> float:
    return round((a / b) * 100.0, 1) if b else 0.0


def _median_hit_lead_ms(hits_df: pd.DataFrame) -> float:
    cold_hits = hits_df[
        (hits_df["already_warm"] == 0) & (hits_df["hit_type"].isin(["full", "partial"]))
    ]
    vals = cold_hits["lead_ms"].dropna().to_numpy(dtype=float)
    return _r1(float(np.median(vals))) if len(vals) else 0.0


# ==============================================================================
# STEP 1 — Verify all source inputs (preserved)
# ==============================================================================
def step1_verify_inputs() -> dict:
    print("\n" + "=" * 72)
    print("STEP 1 — VERIFYING ALL SOURCE INPUTS")
    print("=" * 72)
    missing = []

    json_files = sorted(CKPT_DIR.glob("fold_*.json")) if CKPT_DIR.exists() else []
    npz_files = sorted(CKPT_DIR.glob("fold_*.npz")) if CKPT_DIR.exists() else []
    if len(json_files) != 22:
        missing.append(f"Expected 22 fold_*.json in {CKPT_DIR}, found {len(json_files)}")

    ml_parent = None
    try:
        ml_parent = _locate_ml_parent()
        for mod in ["simulator.py", "config.py", "baselines.py", "features.py"]:
            if not (ml_parent / "ml" / mod).exists():
                missing.append(f"Missing module: {ml_parent / 'ml' / mod}")
    except FileNotFoundError as exc:
        missing.append(str(exc))

    for fn in [
        "rule_baseline_hits.csv",
        "rule_baseline_issues.csv",
        "fn_calls.csv",
        "sessions.csv",
    ]:
        if not (OUT_REMOTE_DIR / fn).exists():
            missing.append(f"Missing out_remote file: {OUT_REMOTE_DIR / fn}")

    for fn in [
        "nested_lopo_comparison.csv",
        "nested_objective_w_sensitivity.csv",
        "nested_fold_hyperparams.csv",
    ]:
        if not (AUDIT_DIR / fn).exists():
            missing.append(f"Missing reference audit CSV: {AUDIT_DIR / fn}")

    zip_path = AUDIT_DIR / "ml_audit_v3_4_1_clean.zip"
    zip_contents = []
    if zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zip_contents = [(zi.filename, zi.file_size) for zi in zf.infolist()]
        print(f"Inspected {zip_path.name}: {len(zip_contents)} entries")
        for zname, zsize in zip_contents:
            print(f"  - {zname} ({zsize:,} bytes)")

    npz_schema = {}
    if npz_files:
        sample_npz = npz_files[0]
        with np.load(sample_npz, allow_pickle=False) as d:
            npz_schema = {k: (list(d[k].shape), str(d[k].dtype)) for k in d.files}
        print(
            f"Inspected sample NPZ {sample_npz.name} ({len(npz_files)} total NPZ files): keys = {npz_schema}"
        )

    if missing:
        print("\nCRITICAL MISSING INPUTS — STOPPING:")
        for m in missing:
            print(f"  * {m}")
        sys.exit(1)

    sys.path.insert(0, str(ml_parent))
    return {
        "ml_parent": ml_parent,
        "json_files": json_files,
        "npz_files": npz_files,
        "npz_schema": npz_schema,
        "zip_contents": zip_contents,
    }


def load_boundary_clean_inputs(ml_simulator):
    """Exact original request loader priority + Audit v3.4.1 boundary-clean filter."""
    sessions_df = pd.read_csv(OUT_REMOTE_DIR / "sessions.csv")
    sessions_df["session_id"] = sessions_df["session_id"].astype(str)
    sessions_df["participant_code"] = sessions_df["participant_code"].astype(str)
    sessions_df["duration_ms"] = pd.to_numeric(sessions_df["duration_ms"], errors="coerce")

    raw_reqs = ml_simulator.load_requests_from_out(str(OUT_REMOTE_DIR))
    raw_count = len(raw_reqs)

    t_end_map = dict(zip(sessions_df["session_id"], sessions_df["duration_ms"]))
    t_end_series = raw_reqs["session_id"].map(t_end_map)
    post_session_mask = raw_reqs["request_t_ms"] > t_end_series
    removed_reqs = raw_reqs[post_session_mask].copy()
    clean_reqs = raw_reqs[~post_session_mask].copy().reset_index(drop=True)

    rule_issues_raw = pd.read_csv(OUT_REMOTE_DIR / "rule_baseline_issues.csv")
    rule_issues_raw["session_id"] = rule_issues_raw["session_id"].astype(str)
    rule_issues_raw["t_ms"] = pd.to_numeric(rule_issues_raw["t_ms"], errors="coerce")
    rule_t_end = rule_issues_raw["session_id"].map(t_end_map)
    rule_issues_clean = rule_issues_raw[rule_issues_raw["t_ms"] <= rule_t_end].copy()

    print(
        f"Loaded sessions.csv: {len(sessions_df)} sessions / {sessions_df['participant_code'].nunique()} participants"
    )
    print(
        f"Loaded requests via load_requests_from_out(): {raw_count} raw -> {len(clean_reqs)} boundary-clean (removed {len(removed_reqs)} post-session)"
    )
    if len(removed_reqs) > 0:
        print(
            removed_reqs[
                ["session_id", "participant_code", "trial_id", "request_t_ms", "fn"]
            ].to_string(index=False)
        )
    print(
        f"Loaded rule_baseline_issues.csv: {len(rule_issues_raw)} raw -> {len(rule_issues_clean)} boundary-clean"
    )
    return sessions_df, clean_reqs, rule_issues_clean, removed_reqs


# ==============================================================================
# STEP 2 — Reconstruct candidate streams (preserved, v2_1_ prefix)
# ==============================================================================
def step2_reconstruct_candidates(json_files: List[Path]) -> Tuple[dict, pd.DataFrame]:
    print("\n" + "=" * 72)
    print("STEP 2 — RECONSTRUCTING PRE-SLOT CANDIDATE STREAMS")
    print("=" * 72)

    pws_global = {w: {pol: {} for pol in EXPECTED_POLICIES} for w in EXPECTED_WS}
    inv_rows = []
    seen_participants = set()

    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            data = json.load(f)
        p_code = str(data["params"]["participant"])
        seen_participants.add(p_code)
        pws_by_w = data.get("pws_by_w", {})

        for w in EXPECTED_WS:
            if w not in pws_by_w:
                raise KeyError(f"{jf.name} missing objective weight W={w}")
            for pol in EXPECTED_POLICIES:
                if pol not in pws_by_w[w]:
                    raise KeyError(f"{jf.name} missing policy '{pol}' under W={w}")
                sess_dict = pws_by_w[w][pol]
                if len(sess_dict) == 0:
                    raise ValueError(f"{jf.name} has empty session dict for W={w}, policy={pol}")
                for sid, cand_list in sess_dict.items():
                    sid = str(sid)
                    tuples = [(float(c[0]), str(c[1]), float(c[2])) for c in cand_list]
                    pws_global[w][pol][sid] = tuples
                    ts = [c[0] for c in tuples]
                    inv_rows.append(
                        {
                            "participant": p_code,
                            "session_id": sid,
                            "objective_W": float(w),
                            "policy": pol,
                            "raw_candidate_count": len(tuples),
                            "first_candidate_t_ms": min(ts) if ts else np.nan,
                            "last_candidate_t_ms": max(ts) if ts else np.nan,
                        }
                    )

    assert len(seen_participants) == 22, f"Expected 22 participants, got {len(seen_participants)}"
    inv_df = (
        pd.DataFrame(inv_rows)
        .sort_values(["objective_W", "policy", "participant"])
        .reset_index(drop=True)
    )
    inv_path = OUT_DIR / "v2_1_01_candidate_inventory.csv"
    inv_df.to_csv(inv_path, index=False)
    print(f"Verified 22/22 participants x 4 weights x 4 policies = {len(inv_df)} rows -> {inv_path.name}")
    return pws_global, inv_df


# ==============================================================================
# STEP 3 & STEP 4 — Reconstruct original simulation + Fix 3 Validation Gate
# ==============================================================================
def step3_and_4_reconstruct_and_validate(
    pws_global: dict,
    sessions_df: pd.DataFrame,
    clean_reqs: pd.DataFrame,
    rule_issues_clean: pd.DataFrame,
    ml_simulator,
    ml_baselines,
    ml_config,
):
    print("\n" + "=" * 72)
    print("STEP 3 & STEP 4 — RECONSTRUCTING SIMULATION & VALIDATION GATE (FIX 3)")
    print("=" * 72)

    hits_dir = OUT_DIR / "v2_1_reconstructed_hits"
    issues_dir = OUT_DIR / "v2_1_reconstructed_issues"
    accepted_dir = OUT_DIR / "v2_1_reconstructed_accepted_prewarms"
    for d in [hits_dir, issues_dir, accepted_dir]:
        d.mkdir(parents=True, exist_ok=True)

    rule_pws = {
        str(sid): list(
            zip(
                pd.to_numeric(g["t_ms"]).to_numpy(float),
                g["fn"].astype(str).to_numpy(),
                pd.to_numeric(g["score"]).fillna(0.5).to_numpy(float),
            )
        )
        for sid, g in rule_issues_clean.groupby("session_id", sort=False)
    }
    no_pws = ml_baselines.generate_no_prewarm(clean_reqs)
    oracle_pws = ml_baselines.generate_oracle_prewarms(
        clean_reqs,
        keep_alive_ms=ml_config.DEFAULT_KEEP_ALIVE_MS,
        cold_scale=1.0,
        rtt_ms=0.0,
    )

    sim_results = {}

    def _run_and_save(w_str: str, pol_key: str, pws_by_sid: dict, enforce_slots: bool):
        res = ml_simulator.simulate_prewarms(
            clean_reqs,
            pws_by_sid,
            sessions_df=sessions_df,
            keep_alive_ms=ml_config.DEFAULT_KEEP_ALIVE_MS,
            cold_scale=1.0,
            rtt_ms=0.0,
            enforce_slots=enforce_slots,
            max_warm=ml_config.DEFAULT_MAX_WARM,
        )
        res["summary"]["median_hit_lead_ms"] = _median_hit_lead_ms(res["hits"])
        sim_results[(w_str, pol_key)] = res

        slug = POLICY_TO_SLUG[pol_key]
        w_tag = f"W{int(float(w_str))}"

        res["hits"].to_csv(hits_dir / f"v2_1_hits_{w_tag}_{slug}_all.csv", index=False)
        res["issues"].to_csv(issues_dir / f"v2_1_issues_{w_tag}_{slug}_all.csv", index=False)

        acc_cols = [
            "session_id", "participant_code", "t_ms", "fn", "score",
            "hit", "wasted", "lead_ms", "saved_ms",
        ]
        if len(res["issues"]) > 0:
            res["issues"][acc_cols].to_csv(
                accepted_dir / f"v2_1_accepted_{w_tag}_{slug}_all.csv", index=False
            )
        else:
            pd.DataFrame(columns=acc_cols).to_csv(
                accepted_dir / f"v2_1_accepted_{w_tag}_{slug}_all.csv", index=False
            )

        if w_str == "4.0":
            p_hits_dir = hits_dir / f"by_participant_{w_tag}_{slug}"
            p_issues_dir = issues_dir / f"by_participant_{w_tag}_{slug}"
            p_hits_dir.mkdir(parents=True, exist_ok=True)
            p_issues_dir.mkdir(parents=True, exist_ok=True)
            for p_code, g_h in res["hits"].groupby("participant_code", sort=True):
                g_h.to_csv(p_hits_dir / f"hits_{p_code}.csv", index=False)
            if len(res["issues"]) > 0:
                for p_code, g_i in res["issues"].groupby("participant_code", sort=True):
                    g_i.to_csv(p_issues_dir / f"issues_{p_code}.csv", index=False)

    _run_and_save("4.0", "No Prewarming", no_pws, enforce_slots=True)
    _run_and_save("4.0", "Rule Baseline", rule_pws, enforce_slots=False)
    _run_and_save("4.0", "Oracle (Upper Bound)", oracle_pws, enforce_slots=False)

    for w_str in EXPECTED_WS:
        for pol in EXPECTED_POLICIES:
            _run_and_save(w_str, pol, pws_global[w_str][pol], enforce_slots=True)

    # ---- Mandatory Step 4 Validation Gate (Fix 3: raw diff before display rounding) ----
    ref_lopo = pd.read_csv(AUDIT_DIR / "nested_lopo_comparison.csv")
    ref_w = pd.read_csv(AUDIT_DIR / "nested_objective_w_sensitivity.csv")

    check_metrics_lopo = [
        "total_requests", "cold_requests", "full_hits", "partial_hits", "misses",
        "overall_recall_pct", "precision_pct", "issues_wasted", "wasted_mb_s",
        "total_prewarm_mb_s", "total_saved_ms", "mean_saved_per_cold_ms",
        "p95_latency_ms", "median_hit_lead_ms",
    ]
    check_metrics_w = [m for m in check_metrics_lopo if m != "median_hit_lead_ms"]

    val_rows = []
    failures = []

    lopo_map = [
        ("No Prewarming", "No Prewarming"),
        ("Rule Baseline", "Rule Baseline"),
        ("Server-Side Markov", "Server-Side Markov (Nested)"),
        ("Page-Level (ASIP-style)", "Page-Level ASIP (Nested)"),
        ("Selected ML (Fixed)", "Selected ML Fixed (Nested)"),
        ("Selected ML + Cost-Aware", "Selected ML + Cost-Aware (Nested)"),
        ("Oracle (Upper Bound)", "Oracle (Upper Bound)"),
    ]
    for pol_key, ref_name in lopo_map:
        ref_row = ref_lopo[ref_lopo["method"] == ref_name].iloc[0]
        rec_sum = sim_results[("4.0", pol_key)]["summary"]
        for m in check_metrics_lopo:
            rv = float(ref_row[m])
            cv = float(rec_sum[m])
            raw_diff = cv - rv
            abs_diff = abs(raw_diff)
            ok = bool(abs_diff <= VALIDATION_ABS_TOL)
            val_rows.append(
                {
                    "reference_table": "nested_lopo_comparison.csv",
                    "objective_W": 4.0,
                    "method": ref_name,
                    "metric": m,
                    "reference_value": rv,
                    "reconstructed_value": cv,
                    "raw_diff": raw_diff,
                    "abs_diff": abs_diff,
                    "abs_tolerance": VALIDATION_ABS_TOL,
                    "within_tolerance": ok,
                    "comparison_note": "raw float difference vs 1-decimal-rounded summarize_simulation() reference CSV",
                }
            )
            if not ok:
                failures.append((ref_name, 4.0, m, rv, cv, raw_diff))

    for w_str in EXPECTED_WS:
        w_val = float(w_str)
        for pol in EXPECTED_POLICIES:
            ref_row = ref_w[(ref_w["objective_W"] == w_val) & (ref_w["method"] == pol)].iloc[0]
            rec_sum = sim_results[(w_str, pol)]["summary"]
            for m in check_metrics_w:
                rv = float(ref_row[m])
                cv = float(rec_sum[m])
                raw_diff = cv - rv
                abs_diff = abs(raw_diff)
                ok = bool(abs_diff <= VALIDATION_ABS_TOL)
                val_rows.append(
                    {
                        "reference_table": "nested_objective_w_sensitivity.csv",
                        "objective_W": w_val,
                        "method": pol,
                        "metric": m,
                        "reference_value": rv,
                        "reconstructed_value": cv,
                        "raw_diff": raw_diff,
                        "abs_diff": abs_diff,
                        "abs_tolerance": VALIDATION_ABS_TOL,
                        "within_tolerance": ok,
                        "comparison_note": "raw float difference vs 1-decimal-rounded summarize_simulation() reference CSV",
                    }
                )
                if not ok:
                    failures.append((pol, w_val, m, rv, cv, raw_diff))

    val_df = pd.DataFrame(val_rows)
    val_df.to_csv(OUT_DIR / "v2_1_05_reproduction_validation.csv", index=False)

    max_abs_diff = float(val_df["abs_diff"].max()) if len(val_df) else 0.0
    val_meta = {
        "n_checks": len(val_df),
        "n_passed": int(val_df["within_tolerance"].sum()),
        "n_failed": len(failures),
        "max_abs_diff": max_abs_diff,
        "abs_tolerance": VALIDATION_ABS_TOL,
        "lopo_rows_checked": len(lopo_map),
        "lopo_rows_total": len(ref_lopo),
        "lopo_cols_checked": len(check_metrics_lopo),
        "lopo_cols_total": len(ref_lopo.columns),
        "w_rows_checked": len(EXPECTED_WS) * len(EXPECTED_POLICIES),
        "w_rows_total": len(ref_w),
        "w_cols_checked": len(check_metrics_w),
        "w_cols_total": len(ref_w.columns),
    }

    print(
        f"Validation checks: {val_meta['n_passed']}/{val_meta['n_checks']} within raw abs_tolerance={VALIDATION_ABS_TOL:.1e} "
        f"(max |raw_diff| = {max_abs_diff:.3e}; failures = {val_meta['n_failed']})"
    )
    print(
        f"Validation scope: {val_meta['lopo_rows_checked']}/{val_meta['lopo_rows_total']} rows x "
        f"{val_meta['lopo_cols_checked']}/{val_meta['lopo_cols_total']} cols of nested_lopo_comparison.csv; "
        f"{val_meta['w_rows_checked']}/{val_meta['w_rows_total']} rows x "
        f"{val_meta['w_cols_checked']}/{val_meta['w_cols_total']} cols of nested_objective_w_sensitivity.csv."
    )
    if failures:
        print("\nVALIDATION GATE FAILED — STOPPING ALL DOWNSTREAM ANALYSIS:")
        for item in failures[:30]:
            print("  FAILURE:", item)
        raise RuntimeError(
            f"Step 4 validation failed with {len(failures)} out-of-tolerance checks. See v2_1_05_reproduction_validation.csv."
        )

    print("STEP 4 PASSED: All checked rows and metrics are within raw tolerance against the rounded reference CSVs.")
    return sim_results, val_df, val_meta, rule_pws, oracle_pws, no_pws


# ==============================================================================
# V2.1 CORE HELPERS — Request Indexing, Fix 1 Readiness Separation, Fix 2 Censoring
# ==============================================================================
def build_session_request_records(clean_reqs: pd.DataFrame, keep_alive_ms: float) -> Dict[str, List[dict]]:
    """
    Build per-session sorted request lists with exact same-function keep-alive
    warm/cold classification matching ml/simulator.py.
    """
    reqs_by_sid: Dict[str, List[dict]] = {}
    for sid, g in clean_reqs.groupby("session_id", sort=False):
        sid = str(sid)
        gs = g.sort_values("request_t_ms", kind="mergesort").reset_index(drop=True)
        recs: List[dict] = []
        for idx, row in gs.iterrows():
            ct = float(row["request_t_ms"])
            cfn = str(row["fn"])
            already_warm = int(
                any(
                    recs[j]["fn"] == cfn
                    and recs[j]["request_t_ms"] < ct
                    and (ct - recs[j]["request_t_ms"]) <= keep_alive_ms
                    for j in range(idx)
                )
            )
            recs.append(
                {
                    "req_idx": idx,
                    "session_id": sid,
                    "participant_code": str(row["participant_code"]),
                    "trial_id": str(row["trial_id"]),
                    "request_t_ms": ct,
                    "prev_req_t_ms": recs[idx - 1]["request_t_ms"] if idx > 0 else np.nan,
                    "fn": cfn,
                    "cold_start_ms": float(row["cold_start_ms"]),
                    "already_warm": already_warm,
                    "is_cold": 1 - already_warm,
                    "is_zero_motion_click": int(row["is_zero_motion_click"]),
                }
            )
        reqs_by_sid[sid] = recs
    return reqs_by_sid


def evaluate_candidate_strict_next_5s_v21(
    t_pred: float,
    pred_fn: str,
    slot_accepted: int,
    session_reqs: List[dict],
    req_times: List[float],
    session_duration_ms: float,
    rtt_ms: float = 0.0,
    horizon_ms: float = PREDICTION_HORIZON_MS,
) -> dict:
    """
    Evaluate a single prediction candidate at t_pred against:
      1. Strictly next deduplicated invocation across ALL 8 functions (rt > t_pred).
      2. Observation-horizon completeness using session_duration_ms (Fix 2):
         - When next_req_idx == -1:
             * remaining_obs_ms = session_duration_ms - t_pred >= horizon_ms ->
               'no_invocation_within_5s' (evaluable, incorrect positive)
             * remaining_obs_ms < horizon_ms ->
               'right_censored' (incomplete horizon, excluded from evaluable denominators)
         - When next_req_idx >= 0:
             * Always evaluable (either next invocation occurs within 5 s, or next invocation
               occurs > 5 s away while still <= session_duration_ms, proving full 5 s window
               elapsed with no invocation).
      3. Separate raw-candidate opportunity readiness vs. accepted-prewarm readiness (Fix 1):
         - raw_strict_5s_ready = (strict_5s_correct == 1 and eff_lead_ms >= cold_start_ms)
         - accepted_strict_5s_ready = (raw_strict_5s_ready == 1 and slot_accepted == 1)
    """
    remaining_obs_ms = round(session_duration_ms - t_pred, 1)
    nxt_idx = bisect_right(req_times, t_pred)

    if nxt_idx >= len(session_reqs):
        full_5s_observable = (t_pred + horizon_ms) <= session_duration_ms
        if full_5s_observable:
            h_status = "no_invocation_within_5s"
            is_eval = 1
            is_cens = 0
            is_no_inv_5s = 1
        else:
            h_status = "right_censored"
            is_eval = 0
            is_cens = 1
            is_no_inv_5s = 0

        return {
            "session_duration_ms": session_duration_ms,
            "remaining_obs_ms": remaining_obs_ms,
            "horizon_status": h_status,
            "is_evaluable_5s": is_eval,
            "is_right_censored_5s": is_cens,
            "is_no_invocation_within_5s": is_no_inv_5s,
            "next_req_idx": -1,
            "next_req_t_ms": np.nan,
            "next_req_fn": "",
            "next_req_trial_id": "",
            "next_req_is_cold": -1,
            "next_req_already_warm": -1,
            "cold_start_ms": np.nan,
            "dt_to_next_ms": np.nan,
            "eff_lead_ms": np.nan,
            "within_5s": 0,
            "matches_next_fn": 0,
            "strict_5s_correct": 0,
            "strict_5s_correct_cold": 0,
            "strict_5s_correct_warm": 0,
            # Fix 1: Raw-candidate opportunity readiness
            "raw_strict_5s_ready": 0,
            "raw_strict_5s_insufficient_lead": 0,
            "raw_strict_5s_ready_cold": 0,
            "raw_strict_5s_insufficient_lead_cold": 0,
            # Fix 1: Accepted-prewarm readiness
            "accepted_strict_5s_correct": 0,
            "accepted_strict_5s_correct_cold": 0,
            "accepted_strict_5s_ready": 0,
            "accepted_strict_5s_insufficient_lead": 0,
            "accepted_strict_5s_ready_cold": 0,
            "accepted_strict_5s_insufficient_lead_cold": 0,
            "same_fn_later_in_5s_not_next": 0,
        }

    nxt = session_reqs[nxt_idx]
    rt = nxt["request_t_ms"]
    rfn = nxt["fn"]
    rcold = nxt["cold_start_ms"]
    is_cold = nxt["is_cold"]
    dt = rt - t_pred
    eff_lead = max(0.0, dt - rtt_ms)

    within_5s = int(0.0 < dt <= horizon_ms)
    matches_next = int(pred_fn == rfn)
    strict_correct = int(within_5s == 1 and matches_next == 1)

    if within_5s == 0:
        h_status = "observed_next_gt_5s"
    elif matches_next == 1:
        h_status = "observed_next_within_5s_match"
    else:
        h_status = "observed_next_within_5s_mismatch"

    # Fix 1: Raw-candidate opportunity readiness
    raw_ready = int(strict_correct == 1 and eff_lead >= rcold)
    raw_insuff = int(strict_correct == 1 and eff_lead < rcold)

    # Fix 1: Accepted-prewarm readiness (strictly requires slot_accepted == 1)
    acc_correct = int(strict_correct == 1 and slot_accepted == 1)
    acc_ready = int(raw_ready == 1 and slot_accepted == 1)
    acc_insuff = int(acc_correct == 1 and eff_lead < rcold)

    later_same_not_next = 0
    if within_5s == 1 and matches_next == 0:
        for j in range(nxt_idx + 1, len(session_reqs)):
            if session_reqs[j]["request_t_ms"] - t_pred > horizon_ms:
                break
            if session_reqs[j]["fn"] == pred_fn:
                later_same_not_next = 1
                break

    return {
        "session_duration_ms": session_duration_ms,
        "remaining_obs_ms": remaining_obs_ms,
        "horizon_status": h_status,
        "is_evaluable_5s": 1,
        "is_right_censored_5s": 0,
        "is_no_invocation_within_5s": 0,
        "next_req_idx": nxt_idx,
        "next_req_t_ms": rt,
        "next_req_fn": rfn,
        "next_req_trial_id": nxt["trial_id"],
        "next_req_is_cold": is_cold,
        "next_req_already_warm": nxt["already_warm"],
        "cold_start_ms": rcold,
        "dt_to_next_ms": round(dt, 1),
        "eff_lead_ms": round(eff_lead, 1),
        "within_5s": within_5s,
        "matches_next_fn": matches_next,
        "strict_5s_correct": strict_correct,
        "strict_5s_correct_cold": int(strict_correct == 1 and is_cold == 1),
        "strict_5s_correct_warm": int(strict_correct == 1 and is_cold == 0),
        # Fix 1: Raw-candidate opportunity readiness
        "raw_strict_5s_ready": raw_ready,
        "raw_strict_5s_insufficient_lead": raw_insuff,
        "raw_strict_5s_ready_cold": int(raw_ready == 1 and is_cold == 1),
        "raw_strict_5s_insufficient_lead_cold": int(raw_insuff == 1 and is_cold == 1),
        # Fix 1: Accepted-prewarm readiness
        "accepted_strict_5s_correct": acc_correct,
        "accepted_strict_5s_correct_cold": int(acc_correct == 1 and is_cold == 1),
        "accepted_strict_5s_ready": acc_ready,
        "accepted_strict_5s_insufficient_lead": acc_insuff,
        "accepted_strict_5s_ready_cold": int(acc_ready == 1 and is_cold == 1),
        "accepted_strict_5s_insufficient_lead_cold": int(acc_insuff == 1 and is_cold == 1),
        "same_fn_later_in_5s_not_next": later_same_not_next,
    }


def trace_slot_constraints_with_reasons(
    cands_sorted: List[Tuple[float, str, float]],
    reqs_simple: List[Tuple[float, str]],
    keep_alive_ms: float,
    max_warm: int,
) -> Tuple[List[Tuple[float, str, float]], List[dict]]:
    """
    Exact replica of ml.simulator.apply_slot_constraints() that logs each
    candidate's acceptance/rejection reason without changing any decision.
    """
    pw_slots, real_warm, accepted = {}, {}, []
    trace_rows = []
    ri, n = 0, len(reqs_simple)
    for idx, (t_ms, fn, score) in enumerate(cands_sorted):
        while ri < n and reqs_simple[ri][0] <= t_ms:
            rt, rfn = reqs_simple[ri]
            real_warm[rfn] = rt + keep_alive_ms
            pw_slots.pop(rfn, None)
            ri += 1
        for k in [k for k, e in pw_slots.items() if e <= t_ms]:
            del pw_slots[k]
        for k in [k for k, e in real_warm.items() if e <= t_ms]:
            del real_warm[k]

        in_pw = fn in pw_slots
        in_real = fn in real_warm
        cap_full = len(pw_slots) >= max_warm
        if in_pw or in_real or cap_full:
            if in_pw:
                reason = "same_fn_in_pw_slots"
            elif in_real:
                reason = "fn_already_real_warm"
            else:
                reason = "max_warm_capacity_reached"
            trace_rows.append(
                {
                    "cand_idx": idx,
                    "t_ms": t_ms,
                    "pred_fn": fn,
                    "score": score,
                    "slot_accepted": 0,
                    "slot_reject_reason": reason,
                    "active_pw_slots": len(pw_slots),
                    "existing_pw_expires_t_ms": pw_slots.get(fn, np.nan),
                }
            )
            continue

        pw_slots[fn] = t_ms + keep_alive_ms
        accepted.append((t_ms, fn, score))
        trace_rows.append(
            {
                "cand_idx": idx,
                "t_ms": t_ms,
                "pred_fn": fn,
                "score": score,
                "slot_accepted": 1,
                "slot_reject_reason": "accepted",
                "active_pw_slots": len(pw_slots),
                "existing_pw_expires_t_ms": pw_slots[fn],
            }
        )
    return accepted, trace_rows


def group_candidates_into_episodes_v21(
    annotated_cands: List[dict],
    gap_ms: float,
    session_id: str,
    participant_code: str,
    policy: str,
    objective_w: float,
) -> List[dict]:
    """
    Group chronologically sorted, request- and censoring-annotated candidates into
    continuous candidate episodes. Consecutive candidates merge iff:
      1. Identical predicted function (pred_fn),
      2. Identical next_req_idx (splits at every intervening request across all 8 functions),
      3. Identical is_right_censored_5s (Fix 2: guarantees an episode never mixes
         evaluable no_invocation_within_5s candidates with right_censored candidates), AND
      4. Consecutive timestamp gap <= gap_ms.

    Separately computes:
      - Evaluable vs. right_censored vs. no_invocation_within_5s episode outcomes
      - Raw-candidate opportunity readiness vs. accepted-prewarm readiness
      - Warm vs. cold next-request outcomes
      - Slot-suppression breakdown
    """
    groups: List[List[dict]] = []
    cur: List[dict] = []
    for c in annotated_cands:
        if (
            cur
            and cur[-1]["pred_fn"] == c["pred_fn"]
            and cur[-1]["next_req_idx"] == c["next_req_idx"]
            and cur[-1]["is_right_censored_5s"] == c["is_right_censored_5s"]
            and (c["t_ms"] - cur[-1]["t_ms"]) <= gap_ms
        ):
            cur.append(c)
        else:
            if cur:
                groups.append(cur)
            cur = [c]
    if cur:
        groups.append(cur)

    episodes: List[dict] = []
    for ep_idx, grp in enumerate(groups):
        first = grp[0]
        last = grp[-1]
        next_req_idx = first["next_req_idx"]
        next_is_cold = first["next_req_is_cold"]
        is_cens = first["is_right_censored_5s"]
        is_eval = first["is_evaluable_5s"]
        is_no_inv_5s = first["is_no_invocation_within_5s"]

        # Invariants: homogeneous next_req_idx and homogeneous censoring status inside every episode
        assert all(x["next_req_idx"] == next_req_idx for x in grp)
        assert all(x["is_right_censored_5s"] == is_cens for x in grp)
        assert all(x["is_evaluable_5s"] == is_eval for x in grp)

        if is_cens == 1:
            ep_horizon_outcome = "right_censored"
        elif is_no_inv_5s == 1:
            ep_horizon_outcome = "no_invocation_within_5s"
        else:
            ep_horizon_outcome = "has_subsequent_request"

        # Metric A: Episode-onset (t_start)
        onset_correct = first["strict_5s_correct"]
        onset_correct_cold = first["strict_5s_correct_cold"]
        raw_onset_ready = first["raw_strict_5s_ready"]
        raw_onset_insuff = first["raw_strict_5s_insufficient_lead"]
        raw_onset_ready_cold = first["raw_strict_5s_ready_cold"]
        raw_onset_insuff_cold = first["raw_strict_5s_insufficient_lead_cold"]
        acc_onset_ready = first["accepted_strict_5s_ready"]
        acc_onset_ready_cold = first["accepted_strict_5s_ready_cold"]

        # Metric B: Active-episode (>=1 raw candidate inside episode in strict 5s next-invocation)
        active_5s_cands = [x for x in grp if x["strict_5s_correct"] == 1]
        raw_active_5s_correct = int(len(active_5s_cands) > 0)
        raw_active_5s_correct_cold = int(raw_active_5s_correct == 1 and next_is_cold == 1)
        raw_active_5s_correct_warm = int(raw_active_5s_correct == 1 and next_is_cold == 0)

        # Metric C (Fix 1): Raw-candidate opportunity readiness vs. Accepted-prewarm readiness
        raw_active_5s_ready = int(any(x["raw_strict_5s_ready"] == 1 for x in active_5s_cands))
        raw_active_5s_insuff = int(raw_active_5s_correct == 1 and raw_active_5s_ready == 0)
        raw_active_5s_ready_cold = int(raw_active_5s_ready == 1 and next_is_cold == 1)
        raw_active_5s_insuff_cold = int(raw_active_5s_insuff == 1 and next_is_cold == 1)

        # Broader raw-candidate readiness: any candidate in episode (including onset earlier than 5s)
        if raw_active_5s_correct == 1 and not pd.isna(first["cold_start_ms"]):
            max_ep_eff_lead = max(x["eff_lead_ms"] for x in grp)
            raw_active_any_cand_ready = int(max_ep_eff_lead >= first["cold_start_ms"])
        else:
            max_ep_eff_lead = first["eff_lead_ms"]
            raw_active_any_cand_ready = 0
        raw_active_any_cand_ready_cold = int(raw_active_any_cand_ready == 1 and next_is_cold == 1)

        # Accepted-prewarm strict 5s metrics (MUST satisfy slot_accepted == 1 inside 5s)
        acc_active_5s_cands = [x for x in active_5s_cands if x["slot_accepted"] == 1]
        acc_active_5s_correct = int(len(acc_active_5s_cands) > 0)
        acc_active_5s_correct_cold = int(acc_active_5s_correct == 1 and next_is_cold == 1)
        acc_active_5s_ready = int(any(x["accepted_strict_5s_ready"] == 1 for x in acc_active_5s_cands))
        acc_active_5s_insuff = int(acc_active_5s_correct == 1 and acc_active_5s_ready == 0)
        acc_active_5s_ready_cold = int(acc_active_5s_ready == 1 and next_is_cold == 1)
        acc_active_5s_insuff_cold = int(acc_active_5s_insuff == 1 and next_is_cold == 1)

        # Slot acceptance / suppression audit
        acc_cands = [x for x in grp if x["slot_accepted"] == 1]
        ep_any_accepted = int(len(acc_cands) > 0)
        accepted_t_ms = acc_cands[0]["t_ms"] if acc_cands else np.nan
        accepted_before_5s_in_same_ep = int(
            ep_any_accepted == 1 and acc_active_5s_correct == 0 and raw_active_5s_correct == 1
        )
        accepted_earlier_same_ep_ready_cold = int(
            accepted_before_5s_in_same_ep == 1
            and next_is_cold == 1
            and not pd.isna(first["cold_start_ms"])
            and any(x["eff_lead_ms"] >= first["cold_start_ms"] for x in acc_cands)
        )

        # Internal episode invariants (Fix 1)
        assert acc_active_5s_ready <= raw_active_5s_ready <= raw_active_5s_correct
        assert acc_active_5s_ready_cold <= acc_active_5s_correct_cold <= raw_active_5s_correct_cold
        assert acc_active_5s_ready_cold <= raw_active_5s_ready_cold <= raw_active_5s_correct_cold
        if is_cens == 1:
            assert raw_active_5s_correct == 0 and acc_active_5s_correct == 0

        if active_5s_cands:
            act_rej_reasons = [x["slot_reject_reason"] for x in active_5s_cands if x["slot_accepted"] == 0]
            act_first_reason = active_5s_cands[0]["slot_reject_reason"]
            act_reasons_unique = sorted(set(act_rej_reasons))
        else:
            act_first_reason = ""
            act_reasons_unique = []

        if raw_active_5s_correct == 1 and ep_any_accepted == 0:
            if act_reasons_unique == ["same_fn_in_pw_slots"]:
                supp_class = "same_fn_in_pw_slots"
            elif act_reasons_unique == ["max_warm_capacity_reached"]:
                supp_class = "max_warm_capacity_reached"
            elif act_reasons_unique == ["fn_already_real_warm"]:
                supp_class = "fn_already_real_warm"
            else:
                supp_class = "mixed:" + "|".join(act_reasons_unique)
        elif raw_active_5s_correct == 1 and ep_any_accepted == 1:
            supp_class = "accepted_in_5s" if acc_active_5s_correct == 1 else "accepted_earlier_in_same_episode"
        elif is_cens == 1:
            supp_class = "right_censored"
        else:
            supp_class = "not_correct_active_5s"

        episodes.append(
            {
                "session_id": session_id,
                "participant_code": participant_code,
                "policy": policy,
                "objective_W": objective_w,
                "episode_gap_ms": gap_ms,
                "episode_id": f"{session_id}__ep{ep_idx:05d}",
                "cand_idx_start": first["cand_idx"],
                "cand_idx_end": last["cand_idx"],
                "pred_fn": first["pred_fn"],
                "t_start_ms": first["t_ms"],
                "t_end_ms": last["t_ms"],
                "episode_duration_ms": round(last["t_ms"] - first["t_ms"], 1),
                "session_duration_ms": first["session_duration_ms"],
                "n_raw_rows": len(grp),
                "start_score": round(first["score"], 4),
                "max_score": round(max(x["score"] for x in grp), 4),
                # Fix 2: Censoring / horizon completeness
                "episode_horizon_outcome": ep_horizon_outcome,
                "is_evaluable_5s": is_eval,
                "is_right_censored_5s": is_cens,
                "is_no_invocation_within_5s": is_no_inv_5s,
                # Next invocation metadata
                "next_req_idx": next_req_idx,
                "next_req_t_ms": first["next_req_t_ms"],
                "next_req_fn": first["next_req_fn"],
                "next_req_trial_id": first["next_req_trial_id"],
                "next_req_is_cold": next_is_cold,
                "cold_start_ms": first["cold_start_ms"],
                "onset_dt_to_next_ms": first["dt_to_next_ms"],
                "end_dt_to_next_ms": last["dt_to_next_ms"],
                # Metric A: Episode-onset (raw opportunity + accepted)
                "onset_strict_5s_correct": onset_correct,
                "onset_strict_5s_correct_cold": onset_correct_cold,
                "raw_onset_strict_5s_ready": raw_onset_ready,
                "raw_onset_strict_5s_insufficient_lead": raw_onset_insuff,
                "raw_onset_strict_5s_ready_cold": raw_onset_ready_cold,
                "raw_onset_strict_5s_insufficient_lead_cold": raw_onset_insuff_cold,
                "accepted_onset_strict_5s_ready": acc_onset_ready,
                "accepted_onset_strict_5s_ready_cold": acc_onset_ready_cold,
                # Metric B: Active-episode raw-candidate opportunity
                "raw_active_5s_correct": raw_active_5s_correct,
                "raw_active_5s_correct_cold": raw_active_5s_correct_cold,
                "raw_active_5s_correct_warm": raw_active_5s_correct_warm,
                "active_5s_n_rows": len(active_5s_cands),
                "active_5s_first_t_ms": active_5s_cands[0]["t_ms"] if active_5s_cands else np.nan,
                "active_5s_last_t_ms": active_5s_cands[-1]["t_ms"] if active_5s_cands else np.nan,
                "active_5s_max_eff_lead_ms": (
                    max(x["eff_lead_ms"] for x in active_5s_cands) if active_5s_cands else np.nan
                ),
                # Metric C1: Raw-candidate opportunity readiness
                "raw_active_5s_ready": raw_active_5s_ready,
                "raw_active_5s_insufficient_lead": raw_active_5s_insuff,
                "raw_active_5s_ready_cold": raw_active_5s_ready_cold,
                "raw_active_5s_insufficient_lead_cold": raw_active_5s_insuff_cold,
                "raw_active_episode_any_cand_ready": raw_active_any_cand_ready,
                "raw_active_episode_any_cand_ready_cold": raw_active_any_cand_ready_cold,
                "episode_max_eff_lead_ms": max_ep_eff_lead,
                # Metric C2: Accepted-prewarm readiness (slot_accepted == 1 inside 5s)
                "accepted_active_5s_correct": acc_active_5s_correct,
                "accepted_active_5s_correct_cold": acc_active_5s_correct_cold,
                "accepted_active_5s_ready": acc_active_5s_ready,
                "accepted_active_5s_insufficient_lead": acc_active_5s_insuff,
                "accepted_active_5s_ready_cold": acc_active_5s_ready_cold,
                "accepted_active_5s_insufficient_lead_cold": acc_active_5s_insuff_cold,
                "accepted_earlier_same_ep_ready_cold": accepted_earlier_same_ep_ready_cold,
                # Diagnostic: other function invoked first
                "any_same_fn_later_in_5s_not_next": int(
                    any(x["same_fn_later_in_5s_not_next"] == 1 for x in grp)
                ),
                # Slot acceptance / rejection diagnostics
                "episode_any_accepted": ep_any_accepted,
                "accepted_t_ms": accepted_t_ms,
                "accepted_in_5s": acc_active_5s_correct,
                "accepted_before_5s_in_same_ep": accepted_before_5s_in_same_ep,
                "onset_slot_reject_reason": first["slot_reject_reason"],
                "active_5s_first_slot_reason": act_first_reason,
                "active_5s_reject_reasons_set": "|".join(act_reasons_unique),
                "active_5s_suppression_class": supp_class,
                "any_active_5s_rejected_same_fn_slot": int("same_fn_in_pw_slots" in act_reasons_unique),
                "any_active_5s_rejected_max_warm": int("max_warm_capacity_reached" in act_reasons_unique),
                "any_active_5s_rejected_real_warm": int("fn_already_real_warm" in act_reasons_unique),
            }
        )
    return episodes


# ==============================================================================
# STEP 5 & STEP 6 — V2.1 Attribution, Fix 1 Readiness Separation, Fix 2 Censoring
# ==============================================================================
def step5_and_6_v21_analysis(
    pws_global: dict,
    sim_results: dict,
    clean_reqs: pd.DataFrame,
    sessions_df: pd.DataFrame,
    rule_pws: dict,
    oracle_pws: dict,
    no_pws: dict,
    ml_simulator,
    ml_config,
):
    print("\n" + "=" * 72)
    print("STEP 5 & STEP 6 (V2.1) — RAW VS ACCEPTED READINESS, CENSORING & SLOT AUDIT")
    print("=" * 72)

    row_dir = OUT_DIR / "v2_1_row_level_audit"
    row_dir.mkdir(parents=True, exist_ok=True)

    keep_alive_ms = ml_config.DEFAULT_KEEP_ALIVE_MS
    max_warm = ml_config.DEFAULT_MAX_WARM
    reqs_by_sid = build_session_request_records(clean_reqs, keep_alive_ms=keep_alive_ms)
    duration_by_sid = dict(
        zip(
            sessions_df["session_id"].astype(str),
            pd.to_numeric(sessions_df["duration_ms"], errors="coerce").astype(float),
        )
    )

    # Preserve 218 cold / 473 warm / 691 total request assertions
    tot_reqs_chk = sum(len(v) for v in reqs_by_sid.values())
    tot_cold_chk = sum(r["is_cold"] for v in reqs_by_sid.values() for r in v)
    tot_warm_chk = sum(r["already_warm"] for v in reqs_by_sid.values() for r in v)
    assert tot_reqs_chk == 691 and tot_cold_chk == 218 and tot_warm_chk == 473, (
        f"Unexpected request counts: total={tot_reqs_chk}, cold={tot_cold_chk}, warm={tot_warm_chk}"
    )
    assert all(sid in duration_by_sid and not pd.isna(duration_by_sid[sid]) for sid in reqs_by_sid)

    all_policies_w4 = [
        ("No Prewarming", no_pws, "no_candidates", True),
        ("Rule Baseline", rule_pws, "accepted_issues_only", False),
        ("Server-Side Markov", pws_global["4.0"]["Server-Side Markov"], "pre_slot_candidates", True),
        ("Page-Level (ASIP-style)", pws_global["4.0"]["Page-Level (ASIP-style)"], "pre_slot_candidates", True),
        ("Selected ML (Fixed)", pws_global["4.0"]["Selected ML (Fixed)"], "pre_slot_candidates", True),
        ("Selected ML + Cost-Aware", pws_global["4.0"]["Selected ML + Cost-Aware"], "pre_slot_candidates", True),
        ("Oracle (Upper Bound)", oracle_pws, "oracle_candidates", False),
    ]

    # ------------------------------------------------------------------
    # Part A: Accepted-prewarm lead-time breakdown & strict 5s vs 90s (W=4)
    # ------------------------------------------------------------------
    lead_bucket_rows = []
    accepted_5s_vs_90s_rows = []
    accepted_summary_by_pol: Dict[str, dict] = {}

    for pol_key, _, _, _ in all_policies_w4:
        res = sim_results[("4.0", pol_key)]
        hits_df = res["hits"]
        issues_df = res["issues"]
        cold_df = hits_df[hits_df["already_warm"] == 0]
        cold_hits = cold_df[cold_df["hit_type"].isin(["full", "partial"])]
        leads = cold_hits["lead_ms"].dropna().to_numpy(float)

        b_0_5 = int(((leads > 0) & (leads <= 5000)).sum())
        b_5_10 = int(((leads > 5000) & (leads <= 10000)).sum())
        b_10_30 = int(((leads > 10000) & (leads <= 30000)).sum())
        b_30_90 = int(((leads > 30000) & (leads <= 90000)).sum())
        assert b_0_5 + b_5_10 + b_10_30 + b_30_90 == len(leads)

        acc_same_fn_5s_full = int(((cold_hits["lead_ms"] <= 5000) & (cold_hits["hit_type"] == "full")).sum())
        acc_same_fn_5s_partial = int(((cold_hits["lead_ms"] <= 5000) & (cold_hits["hit_type"] == "partial")).sum())

        acc_eval_5s = 0
        acc_cens_5s = 0
        acc_no_inv_5s = 0
        acc_next_5s_all = 0
        acc_next_5s_cold = 0
        acc_next_5s_ready_cold = 0
        acc_next_5s_insuff_cold = 0
        acc_next_5s_warm = 0
        acc_warm_pool_only_gt5s = 0

        if len(issues_df) > 0:
            for _, ir in issues_df.iterrows():
                sid = str(ir["session_id"])
                s_reqs = reqs_by_sid[sid]
                req_times = [r["request_t_ms"] for r in s_reqs]
                ev = evaluate_candidate_strict_next_5s_v21(
                    t_pred=float(ir["t_ms"]),
                    pred_fn=str(ir["fn"]),
                    slot_accepted=1,
                    session_reqs=s_reqs,
                    req_times=req_times,
                    session_duration_ms=duration_by_sid[sid],
                    rtt_ms=0.0,
                )
                acc_eval_5s += ev["is_evaluable_5s"]
                acc_cens_5s += ev["is_right_censored_5s"]
                acc_no_inv_5s += ev["is_no_invocation_within_5s"]
                acc_next_5s_all += ev["accepted_strict_5s_correct"]
                acc_next_5s_cold += ev["accepted_strict_5s_correct_cold"]
                acc_next_5s_ready_cold += ev["accepted_strict_5s_ready_cold"]
                acc_next_5s_insuff_cold += ev["accepted_strict_5s_insufficient_lead_cold"]
                acc_next_5s_warm += ev["strict_5s_correct_warm"]
                if int(ir["hit"]) == 1 and (pd.isna(ir["lead_ms"]) or float(ir["lead_ms"]) > 5000.0):
                    acc_warm_pool_only_gt5s += 1

        n_cold = len(cold_df)
        n_iss = len(issues_df)
        assert acc_eval_5s + acc_cens_5s == n_iss

        q25, q50, q75, q90, q95 = (
            [round(float(np.quantile(leads, q)), 1) for q in (0.25, 0.50, 0.75, 0.90, 0.95)]
            if len(leads)
            else [0.0] * 5
        )
        lead_bucket_rows.append(
            {
                "policy": pol_key,
                "cold_requests": n_cold,
                "full_hits_90s": int((cold_df["hit_type"] == "full").sum()),
                "partial_hits_90s": int((cold_df["hit_type"] == "partial").sum()),
                "misses_90s": int((cold_df["hit_type"] == "miss").sum()),
                "accepted_prewarms": n_iss,
                "bucket_0_to_5000ms": b_0_5,
                "bucket_5000_to_10000ms": b_5_10,
                "bucket_10000_to_30000ms": b_10_30,
                "bucket_30000_to_90000ms": b_30_90,
                "lead_median_ms": q50,
                "lead_q25_ms": q25,
                "lead_q75_ms": q75,
                "lead_iqr_ms": round(q75 - q25, 1),
                "lead_p90_ms": q90,
                "lead_p95_ms": q95,
                "interval_convention": "(0, 5000], (5000, 10000], (10000, 30000], (30000, 90000] ms",
            }
        )

        acc_row = {
            "policy": pol_key,
            "cold_requests": n_cold,
            "accepted_prewarms_total": n_iss,
            # Fix 2: Censoring decomposition on accepted prewarms
            "accepted_prewarms_evaluable_5s": acc_eval_5s,
            "accepted_prewarms_no_invocation_within_5s": acc_no_inv_5s,
            "accepted_prewarms_right_censored_5s": acc_cens_5s,
            # Strict next-invocation within 5s on accepted prewarms (denominator = evaluable accepted prewarms)
            "acc_strict_next_5s_correct_all": acc_next_5s_all,
            "acc_strict_next_5s_correct_cold": acc_next_5s_cold,
            "acc_strict_next_5s_ready_cold": acc_next_5s_ready_cold,
            "acc_strict_next_5s_insuff_lead_cold": acc_next_5s_insuff_cold,
            "acc_strict_next_5s_correct_warm": acc_next_5s_warm,
            "acc_strict_next_5s_prec_all_evaluable_pct": _pct(acc_next_5s_all, acc_eval_5s),
            "acc_strict_next_5s_prec_cold_evaluable_pct": _pct(acc_next_5s_cold, acc_eval_5s),
            "acc_strict_next_5s_ready_prec_cold_evaluable_pct": _pct(acc_next_5s_ready_cold, acc_eval_5s),
            "acc_strict_next_5s_cold_recall_pct": _pct(acc_next_5s_cold, n_cold),
            "acc_strict_next_5s_ready_cold_recall_pct": _pct(acc_next_5s_ready_cold, n_cold),
            # Same-function cold hits within 5s (accepted prewarms)
            "acc_same_fn_5s_cold_hits": b_0_5,
            "acc_same_fn_5s_cold_full_hits": acc_same_fn_5s_full,
            "acc_same_fn_5s_cold_partial_hits": acc_same_fn_5s_partial,
            "acc_same_fn_5s_cold_recall_pct": _pct(b_0_5, n_cold),
            "acc_same_fn_5s_cold_full_recall_pct": _pct(acc_same_fn_5s_full, n_cold),
            # Operational 90-second warm-pool retention metrics (strictly separate)
            "acc_warm_pool_only_hits_gt_5s": acc_warm_pool_only_gt5s,
            "op_90s_cold_hits": len(leads),
            "op_90s_cold_full_hits": int((cold_df["hit_type"] == "full").sum()),
            "op_90s_cold_recall_pct": _pct(len(leads), n_cold),
            "op_90s_precision_pct": _pct(int((issues_df["hit"] == 1).sum()) if n_iss else 0, n_iss),
            "op_90s_mean_saved_ms": res["summary"]["mean_saved_per_cold_ms"],
            "op_90s_p95_latency_ms": res["summary"]["p95_latency_ms"],
        }
        accepted_5s_vs_90s_rows.append(acc_row)
        accepted_summary_by_pol[pol_key] = acc_row

    # ------------------------------------------------------------------
    # Part B: Row-level candidates, request- & censoring-split episodes (5 gaps),
    #         request-level coverage (raw vs accepted), and slot suppression audit
    # ------------------------------------------------------------------
    episode_summary_rows = []
    request_coverage_rows = []
    suppression_summary_rows = []

    for pol_key, pws_by_sid, cand_source_type, enforce_slots in all_policies_w4:
        slug = POLICY_TO_SLUG[pol_key]
        hits_df = sim_results[("4.0", pol_key)]["hits"]
        sim_hits_by_sid: Dict[str, List[dict]] = {}
        for sid, g in hits_df.groupby("session_id", sort=False):
            gs = g.sort_values("request_t_ms", kind="mergesort").reset_index(drop=True)
            sim_hits_by_sid[str(sid)] = gs.to_dict("records")

        all_cand_rows: List[dict] = []
        all_req_rows: List[dict] = []
        all_ep_rows_by_gap: Dict[float, List[dict]] = {g: [] for g in EPISODE_GAP_SENSITIVITY_MS}
        same_fn_gaps_within_req: List[float] = []

        for sid, s_reqs in reqs_by_sid.items():
            p_code = s_reqs[0]["participant_code"]
            s_dur = duration_by_sid[sid]
            req_times = [r["request_t_ms"] for r in s_reqs]
            reqs_simple = [(r["request_t_ms"], r["fn"]) for r in s_reqs]
            raw_list = sorted(pws_by_sid.get(sid, []), key=lambda x: x[0])

            # Exact slot-constraint parity check against original simulator
            if enforce_slots:
                orig_acc = ml_simulator.apply_slot_constraints(
                    raw_list, reqs_simple, keep_alive_ms=keep_alive_ms, max_warm=max_warm
                )
                diag_acc, trace_rows = trace_slot_constraints_with_reasons(
                    raw_list, reqs_simple, keep_alive_ms=keep_alive_ms, max_warm=max_warm
                )
                assert orig_acc == diag_acc, f"Slot parity failed on {pol_key}/{sid}"
            else:
                trace_rows = [
                    {
                        "cand_idx": idx,
                        "t_ms": float(t_ms),
                        "pred_fn": str(fn),
                        "score": float(score),
                        "slot_accepted": 1,
                        "slot_reject_reason": "accepted_no_slot_filter",
                        "active_pw_slots": np.nan,
                        "existing_pw_expires_t_ms": np.nan,
                    }
                    for idx, (t_ms, fn, score) in enumerate(raw_list)
                ]

            annotated_cands: List[dict] = []
            for tr in trace_rows:
                ev = evaluate_candidate_strict_next_5s_v21(
                    t_pred=tr["t_ms"],
                    pred_fn=tr["pred_fn"],
                    slot_accepted=tr["slot_accepted"],
                    session_reqs=s_reqs,
                    req_times=req_times,
                    session_duration_ms=s_dur,
                    rtt_ms=0.0,
                )
                annotated_cands.append(
                    {
                        "session_id": sid,
                        "participant_code": p_code,
                        "policy": pol_key,
                        "objective_W": 4.0,
                        "candidate_source": cand_source_type,
                        **tr,
                        **ev,
                    }
                )

            for i in range(1, len(annotated_cands)):
                if (
                    annotated_cands[i]["pred_fn"] == annotated_cands[i - 1]["pred_fn"]
                    and annotated_cands[i]["next_req_idx"] == annotated_cands[i - 1]["next_req_idx"]
                    and annotated_cands[i]["is_right_censored_5s"] == annotated_cands[i - 1]["is_right_censored_5s"]
                ):
                    same_fn_gaps_within_req.append(
                        annotated_cands[i]["t_ms"] - annotated_cands[i - 1]["t_ms"]
                    )

            if cand_source_type == "pre_slot_candidates":
                for gap_ms in EPISODE_GAP_SENSITIVITY_MS:
                    eps = group_candidates_into_episodes_v21(
                        annotated_cands,
                        gap_ms=gap_ms,
                        session_id=sid,
                        participant_code=p_code,
                        policy=pol_key,
                        objective_w=4.0,
                    )
                    all_ep_rows_by_gap[gap_ms].extend(eps)
                    if gap_ms == EPISODE_GAP_PRIMARY_MS:
                        for ep in eps:
                            for k in range(ep["cand_idx_start"], ep["cand_idx_end"] + 1):
                                annotated_cands[k]["episode_id_500ms"] = ep["episode_id"]
            else:
                for c in annotated_cands:
                    c["episode_id_500ms"] = ""

            all_cand_rows.extend(annotated_cands)

            # Request-level preceding-5s coverage: separate RAW opportunity vs ACCEPTED prewarm
            cands_by_req: Dict[int, List[dict]] = {}
            for c in annotated_cands:
                if c["strict_5s_correct"] == 1:
                    cands_by_req.setdefault(c["next_req_idx"], []).append(c)

            sim_s_hits = sim_hits_by_sid[sid]
            assert len(sim_s_hits) == len(s_reqs)

            for r_rec, sh in zip(s_reqs, sim_s_hits):
                r_idx = r_rec["req_idx"]
                assert abs(r_rec["request_t_ms"] - float(sh["request_t_ms"])) < 1e-6
                assert r_rec["fn"] == str(sh["fn"])
                assert r_rec["already_warm"] == int(sh["already_warm"])

                elig = cands_by_req.get(r_idx, [])
                acc_elig = [x for x in elig if x["slot_accepted"] == 1]

                # Raw-candidate opportunity metrics
                has_raw_elig = int(len(elig) > 0)
                has_raw_ready = int(any(x["raw_strict_5s_ready"] == 1 for x in elig))
                has_raw_insuff_only = int(has_raw_elig == 1 and has_raw_ready == 0)

                # Accepted-prewarm metrics (Fix 1)
                has_acc_elig = int(len(acc_elig) > 0)
                has_acc_ready = int(any(x["accepted_strict_5s_ready"] == 1 for x in acc_elig))
                has_acc_insuff_only = int(has_acc_elig == 1 and has_acc_ready == 0)

                assert has_acc_ready <= has_acc_elig <= has_raw_elig
                assert has_acc_ready <= has_raw_ready <= has_raw_elig

                if has_raw_elig == 1 and has_acc_elig == 0:
                    rej_set = sorted(set(x["slot_reject_reason"] for x in elig))
                    elig_slot_status = rej_set[0] if len(rej_set) == 1 else "mixed:" + "|".join(rej_set)
                elif has_acc_elig == 1:
                    elig_slot_status = "accepted"
                else:
                    elig_slot_status = "no_eligible_5s_candidate"

                prev_t = r_rec["prev_req_t_ms"]
                win_start = (
                    max(prev_t, r_rec["request_t_ms"] - PREDICTION_HORIZON_MS)
                    if not pd.isna(prev_t)
                    else max(0.0, r_rec["request_t_ms"] - PREDICTION_HORIZON_MS)
                )
                op_hit_type = str(sh["hit_type"])
                op_lead = float(sh["lead_ms"]) if not pd.isna(sh["lead_ms"]) else np.nan
                op_warm_pool_gt5s = int(
                    r_rec["is_cold"] == 1
                    and op_hit_type in ("full", "partial")
                    and (not pd.isna(op_lead) and op_lead > PREDICTION_HORIZON_MS)
                )

                all_req_rows.append(
                    {
                        "session_id": sid,
                        "participant_code": p_code,
                        "policy": pol_key,
                        "objective_W": 4.0,
                        "candidate_source": cand_source_type,
                        "req_idx": r_idx,
                        "trial_id": r_rec["trial_id"],
                        "request_t_ms": r_rec["request_t_ms"],
                        "prev_req_t_ms": prev_t,
                        "window_start_t_ms": round(win_start, 1),
                        "actual_fn": r_rec["fn"],
                        "cold_start_ms": r_rec["cold_start_ms"],
                        "is_cold": r_rec["is_cold"],
                        "already_warm": r_rec["already_warm"],
                        "is_zero_motion_click": r_rec["is_zero_motion_click"],
                        # Fix 1: Raw-candidate opportunity
                        "has_raw_eligible_5s_cand": has_raw_elig,
                        "n_raw_eligible_5s_cands": len(elig),
                        "first_raw_eligible_5s_cand_t_ms": elig[0]["t_ms"] if elig else np.nan,
                        "max_raw_eligible_5s_eff_lead_ms": (
                            max(x["eff_lead_ms"] for x in elig) if elig else np.nan
                        ),
                        "has_raw_eligible_5s_ready_cand": has_raw_ready,
                        "has_raw_eligible_5s_insuff_lead_only": has_raw_insuff_only,
                        # Fix 1: Accepted-prewarm readiness
                        "has_accepted_eligible_5s_cand": has_acc_elig,
                        "accepted_eligible_5s_cand_t_ms": acc_elig[0]["t_ms"] if acc_elig else np.nan,
                        "accepted_eligible_5s_eff_lead_ms": (
                            max(x["eff_lead_ms"] for x in acc_elig) if acc_elig else np.nan
                        ),
                        "has_accepted_eligible_5s_ready_cand": has_acc_ready,
                        "has_accepted_eligible_5s_insuff_lead_only": has_acc_insuff_only,
                        "eligible_5s_slot_status": elig_slot_status,
                        # Operational 90 s outcome (strictly separate)
                        "op_90s_hit_type": op_hit_type,
                        "op_90s_lead_ms": op_lead,
                        "op_90s_saved_ms": float(sh["saved_ms"]),
                        "op_90s_policy_latency_ms": float(sh["policy_latency_ms"]),
                        "op_90s_warm_pool_only_gt_5s": op_warm_pool_gt5s,
                    }
                )

        # Save row-level CSVs
        req_df_pol = pd.DataFrame(all_req_rows)
        req_df_pol.to_csv(row_dir / f"v2_1_row_requests_W4_{slug}.csv", index=False)

        if cand_source_type in ("pre_slot_candidates", "accepted_issues_only"):
            cand_df_pol = pd.DataFrame(all_cand_rows)
            cand_df_pol.to_csv(row_dir / f"v2_1_row_candidates_W4_{slug}.csv", index=False)
            if cand_source_type == "pre_slot_candidates":
                rej_df_pol = cand_df_pol[cand_df_pol["slot_accepted"] == 0].copy()
                rej_df_pol.to_csv(row_dir / f"v2_1_row_slot_rejections_W4_{slug}.csv", index=False)
                ep_df_500 = pd.DataFrame(all_ep_rows_by_gap[EPISODE_GAP_PRIMARY_MS])
                ep_df_500.to_csv(
                    row_dir / f"v2_1_row_episodes_W4_{slug}_gap{int(EPISODE_GAP_PRIMARY_MS)}ms.csv",
                    index=False,
                )

        # Summarize request-level coverage (Fix 1: raw vs accepted)
        cold_r = req_df_pol[req_df_pol["is_cold"] == 1]
        warm_r = req_df_pol[req_df_pol["is_cold"] == 0]
        n_all_r, n_cold_r, n_warm_r = len(req_df_pol), len(cold_r), len(warm_r)

        all_raw_cov = int(req_df_pol["has_raw_eligible_5s_cand"].sum())
        all_raw_ready = int(req_df_pol["has_raw_eligible_5s_ready_cand"].sum())
        all_acc_cov = int(req_df_pol["has_accepted_eligible_5s_cand"].sum())
        all_acc_ready = int(req_df_pol["has_accepted_eligible_5s_ready_cand"].sum())

        cold_raw_cov = int(cold_r["has_raw_eligible_5s_cand"].sum())
        cold_raw_ready = int(cold_r["has_raw_eligible_5s_ready_cand"].sum())
        cold_raw_insuff = int(cold_r["has_raw_eligible_5s_insuff_lead_only"].sum())

        cold_acc_cov = int(cold_r["has_accepted_eligible_5s_cand"].sum())
        cold_acc_ready = int(cold_r["has_accepted_eligible_5s_ready_cand"].sum())
        cold_acc_insuff = int(cold_r["has_accepted_eligible_5s_insuff_lead_only"].sum())

        # Cross-table consistency assertions between request-level and accepted-issues-level
        acc_ref = accepted_summary_by_pol[pol_key]
        assert cold_acc_cov == acc_ref["acc_strict_next_5s_correct_cold"], (
            f"Accepted 5s cold mismatch on {pol_key}: req={cold_acc_cov} vs issues={acc_ref['acc_strict_next_5s_correct_cold']}"
        )
        assert cold_acc_ready == acc_ref["acc_strict_next_5s_ready_cold"], (
            f"Accepted 5s ready cold mismatch on {pol_key}: req={cold_acc_ready} vs issues={acc_ref['acc_strict_next_5s_ready_cold']}"
        )
        assert cold_acc_ready <= cold_raw_ready <= cold_raw_cov
        assert cold_acc_ready <= acc_ref["op_90s_cold_full_hits"]
        assert cold_acc_cov <= cold_raw_cov

        cold_rej_same_slot = int(
            ((cold_r["has_raw_eligible_5s_cand"] == 1) & (cold_r["eligible_5s_slot_status"] == "same_fn_in_pw_slots")).sum()
        )
        cold_rej_max_warm = int(
            ((cold_r["has_raw_eligible_5s_cand"] == 1) & (cold_r["eligible_5s_slot_status"] == "max_warm_capacity_reached")).sum()
        )
        cold_rej_real_warm = int(
            ((cold_r["has_raw_eligible_5s_cand"] == 1) & (cold_r["eligible_5s_slot_status"] == "fn_already_real_warm")).sum()
        )
        cold_rej_mixed = int(
            ((cold_r["has_raw_eligible_5s_cand"] == 1) & (cold_r["eligible_5s_slot_status"].str.startswith("mixed:"))).sum()
        )
        cold_cov_and_served_90s = int(
            ((cold_r["has_raw_eligible_5s_cand"] == 1) & (cold_r["op_90s_hit_type"].isin(["full", "partial"]))).sum()
        )
        cold_no_5s_yet_served_90s = int(
            ((cold_r["has_raw_eligible_5s_cand"] == 0) & (cold_r["op_90s_hit_type"].isin(["full", "partial"]))).sum()
        )
        cold_mot = cold_r[cold_r["is_zero_motion_click"] == 0]
        cold_zm = cold_r[cold_r["is_zero_motion_click"] == 1]

        request_coverage_rows.append(
            {
                "policy": pol_key,
                "candidate_source": cand_source_type,
                "total_requests": n_all_r,
                "all_reqs_raw_5s_covered": all_raw_cov,
                "all_reqs_raw_5s_coverage_pct": _pct(all_raw_cov, n_all_r),
                "all_reqs_raw_5s_ready": all_raw_ready,
                "all_reqs_raw_5s_ready_pct": _pct(all_raw_ready, n_all_r),
                "all_reqs_accepted_5s_covered": all_acc_cov,
                "all_reqs_accepted_5s_coverage_pct": _pct(all_acc_cov, n_all_r),
                "all_reqs_accepted_5s_ready": all_acc_ready,
                "all_reqs_accepted_5s_ready_pct": _pct(all_acc_ready, n_all_r),
                # Cold requests: RAW opportunity vs ACCEPTED prewarm
                "cold_requests": n_cold_r,
                "cold_reqs_raw_5s_covered": cold_raw_cov,
                "cold_reqs_raw_5s_coverage_pct": _pct(cold_raw_cov, n_cold_r),
                "cold_reqs_raw_5s_ready": cold_raw_ready,
                "cold_reqs_raw_5s_ready_pct": _pct(cold_raw_ready, n_cold_r),
                "cold_reqs_raw_5s_insuff_lead_only": cold_raw_insuff,
                "cold_reqs_accepted_5s_covered": cold_acc_cov,
                "cold_reqs_accepted_5s_coverage_pct": _pct(cold_acc_cov, n_cold_r),
                "cold_reqs_accepted_5s_ready": cold_acc_ready,
                "cold_reqs_accepted_5s_ready_pct": _pct(cold_acc_ready, n_cold_r),
                "cold_reqs_accepted_5s_insuff_lead_only": cold_acc_insuff,
                # Motion vs zero-motion breakdown (raw and accepted)
                "cold_reqs_raw_5s_covered_motion_pct": _pct(int(cold_mot["has_raw_eligible_5s_cand"].sum()), len(cold_mot)),
                "cold_reqs_raw_5s_covered_zero_motion_pct": _pct(int(cold_zm["has_raw_eligible_5s_cand"].sum()), len(cold_zm)),
                "cold_reqs_accepted_5s_ready_motion_pct": _pct(int(cold_mot["has_accepted_eligible_5s_ready_cand"].sum()), len(cold_mot)),
                "cold_reqs_accepted_5s_ready_zero_motion_pct": _pct(int(cold_zm["has_accepted_eligible_5s_ready_cand"].sum()), len(cold_zm)),
                # Slot suppression of cold requests that had raw 5s candidates
                "cold_reqs_5s_all_rej_same_fn_slot": cold_rej_same_slot,
                "cold_reqs_5s_all_rej_max_warm": cold_rej_max_warm,
                "cold_reqs_5s_all_rej_real_warm": cold_rej_real_warm,
                "cold_reqs_5s_all_rej_mixed": cold_rej_mixed,
                # Overlap with 90s operational warm-pool hits
                "cold_reqs_with_raw_5s_cand_served_90s": cold_cov_and_served_90s,
                "cold_reqs_without_raw_5s_cand_served_90s": cold_no_5s_yet_served_90s,
                # Already-warm requests (kept strictly separate from cold-start mitigation)
                "warm_requests": n_warm_r,
                "warm_reqs_raw_5s_covered": int(warm_r["has_raw_eligible_5s_cand"].sum()),
                "warm_reqs_raw_5s_coverage_pct": _pct(int(warm_r["has_raw_eligible_5s_cand"].sum()), n_warm_r),
                "warm_reqs_accepted_5s_covered": int(warm_r["has_accepted_eligible_5s_cand"].sum()),
                # Operational 90 s warm-pool recall
                "op_90s_cold_hits": int(cold_r["op_90s_hit_type"].isin(["full", "partial"]).sum()),
                "op_90s_cold_recall_pct": _pct(
                    int(cold_r["op_90s_hit_type"].isin(["full", "partial"]).sum()), n_cold_r
                ),
            }
        )

        # Summarize episode sensitivity & slot suppression for pre-slot candidate policies
        if cand_source_type == "pre_slot_candidates":
            cand_df_pol = pd.DataFrame(all_cand_rows)
            raw_cands_total = len(cand_df_pol)
            raw_cands_eval = int(cand_df_pol["is_evaluable_5s"].sum())
            raw_cands_cens = int(cand_df_pol["is_right_censored_5s"].sum())
            raw_cands_no_inv = int(cand_df_pol["is_no_invocation_within_5s"].sum())
            assert raw_cands_eval + raw_cands_cens == raw_cands_total

            gap_arr = np.asarray(same_fn_gaps_within_req, dtype=float)
            gap_med = round(float(np.median(gap_arr)), 1) if len(gap_arr) else np.nan
            gap_p90 = round(float(np.quantile(gap_arr, 0.90)), 1) if len(gap_arr) else np.nan

            for gap_ms in EPISODE_GAP_SENSITIVITY_MS:
                ep_df = pd.DataFrame(all_ep_rows_by_gap[gap_ms])
                n_ep_total = len(ep_df)
                ep_eval_df = ep_df[ep_df["is_evaluable_5s"] == 1]
                n_ep_eval = len(ep_eval_df)
                n_ep_cens = int((ep_df["is_right_censored_5s"] == 1).sum())
                n_ep_no_inv = int((ep_df["is_no_invocation_within_5s"] == 1).sum())
                assert n_ep_eval + n_ep_cens == n_ep_total

                # Metric A: Episode-onset (evaluable denominator)
                on_all = int(ep_eval_df["onset_strict_5s_correct"].sum())
                on_cold = int(ep_eval_df["onset_strict_5s_correct_cold"].sum())
                raw_on_ready_cold = int(ep_eval_df["raw_onset_strict_5s_ready_cold"].sum())
                raw_on_insuff_cold = int(ep_eval_df["raw_onset_strict_5s_insufficient_lead_cold"].sum())
                acc_on_ready_cold = int(ep_eval_df["accepted_onset_strict_5s_ready_cold"].sum())

                # Metric B: Active-episode raw-candidate opportunity (evaluable denominator)
                raw_act_all = int(ep_eval_df["raw_active_5s_correct"].sum())
                raw_act_cold = int(ep_eval_df["raw_active_5s_correct_cold"].sum())
                raw_act_warm = int(ep_eval_df["raw_active_5s_correct_warm"].sum())
                ep_eval_incorrect = n_ep_eval - raw_act_all
                ep_incorrect_subseq = ep_eval_incorrect - n_ep_no_inv
                assert ep_incorrect_subseq >= 0

                # Metric C1: Raw-candidate opportunity readiness
                raw_act_ready_all = int(ep_eval_df["raw_active_5s_ready"].sum())
                raw_act_insuff_all = int(ep_eval_df["raw_active_5s_insufficient_lead"].sum())
                raw_act_ready_cold = int(ep_eval_df["raw_active_5s_ready_cold"].sum())
                raw_act_insuff_cold = int(ep_eval_df["raw_active_5s_insufficient_lead_cold"].sum())
                raw_act_any_ready_cold = int(ep_eval_df["raw_active_episode_any_cand_ready_cold"].sum())

                # Metric C2: Accepted-prewarm readiness (Fix 1)
                acc_act_all = int(ep_eval_df["accepted_active_5s_correct"].sum())
                acc_act_cold = int(ep_eval_df["accepted_active_5s_correct_cold"].sum())
                acc_act_ready_all = int(ep_eval_df["accepted_active_5s_ready"].sum())
                acc_act_insuff_all = int(ep_eval_df["accepted_active_5s_insufficient_lead"].sum())
                acc_act_ready_cold = int(ep_eval_df["accepted_active_5s_ready_cold"].sum())
                acc_act_insuff_cold = int(ep_eval_df["accepted_active_5s_insufficient_lead_cold"].sum())
                acc_earlier_same_ep_ready_cold = int(ep_eval_df["accepted_earlier_same_ep_ready_cold"].sum())

                # Deduplicated unique-request counts (prevent double-counting)
                def _uniq_reqs(sub_df: pd.DataFrame) -> int:
                    if len(sub_df) == 0:
                        return 0
                    return int(sub_df[["session_id", "next_req_idx"]].drop_duplicates().shape[0])

                uniq_all_onset = _uniq_reqs(ep_eval_df[ep_eval_df["onset_strict_5s_correct"] == 1])
                uniq_all_raw_act = _uniq_reqs(ep_eval_df[ep_eval_df["raw_active_5s_correct"] == 1])
                uniq_all_raw_ready = _uniq_reqs(ep_eval_df[ep_eval_df["raw_active_5s_ready"] == 1])
                uniq_all_acc_act = _uniq_reqs(ep_eval_df[ep_eval_df["accepted_active_5s_correct"] == 1])
                uniq_all_acc_ready = _uniq_reqs(ep_eval_df[ep_eval_df["accepted_active_5s_ready"] == 1])

                uniq_cold_onset = _uniq_reqs(ep_eval_df[ep_eval_df["onset_strict_5s_correct_cold"] == 1])
                uniq_cold_raw_act = _uniq_reqs(ep_eval_df[ep_eval_df["raw_active_5s_correct_cold"] == 1])
                uniq_cold_raw_ready = _uniq_reqs(ep_eval_df[ep_eval_df["raw_active_5s_ready_cold"] == 1])
                uniq_cold_acc_act = _uniq_reqs(ep_eval_df[ep_eval_df["accepted_active_5s_correct_cold"] == 1])
                uniq_cold_acc_ready = _uniq_reqs(ep_eval_df[ep_eval_df["accepted_active_5s_ready_cold"] == 1])

                # Cross-level consistency assertions (required across all 5 episode gaps)
                assert uniq_all_raw_act == all_raw_cov
                assert uniq_all_raw_ready == all_raw_ready
                assert uniq_all_acc_act == all_acc_cov
                assert uniq_all_acc_ready == all_acc_ready
                assert uniq_cold_raw_act == cold_raw_cov
                assert uniq_cold_raw_ready == cold_raw_ready
                assert uniq_cold_acc_act == cold_acc_cov
                assert uniq_cold_acc_ready == cold_acc_ready
                # At most one accepted prewarm per cold request inside 5 s (keep_alive = 90 s >= 5 s)
                assert acc_act_cold == uniq_cold_acc_act
                assert acc_act_ready_cold == uniq_cold_acc_ready
                assert acc_act_ready_cold <= raw_act_ready_cold <= raw_act_cold

                # Slot suppression counts among correct active episodes (evaluable only)
                act_ep_all = ep_eval_df[ep_eval_df["raw_active_5s_correct"] == 1]
                act_ep_cold = ep_eval_df[ep_eval_df["raw_active_5s_correct_cold"] == 1]

                def _supp_counts(sub: pd.DataFrame) -> dict:
                    vc = sub["active_5s_suppression_class"].value_counts()
                    return {
                        "acc_in_5s": int(vc.get("accepted_in_5s", 0)),
                        "acc_earlier_same_ep": int(vc.get("accepted_earlier_in_same_episode", 0)),
                        "rej_same_slot": int(vc.get("same_fn_in_pw_slots", 0)),
                        "rej_max_warm": int(vc.get("max_warm_capacity_reached", 0)),
                        "rej_real_warm": int(vc.get("fn_already_real_warm", 0)),
                        "rej_mixed": int(sum(v for k, v in vc.items() if str(k).startswith("mixed:"))),
                    }

                sc_all = _supp_counts(act_ep_all)
                sc_cold = _supp_counts(act_ep_cold)
                assert sc_cold["acc_in_5s"] == acc_act_cold

                episode_summary_rows.append(
                    {
                        "policy": pol_key,
                        "episode_gap_ms": gap_ms,
                        "is_primary_gap": int(gap_ms == EPISODE_GAP_PRIMARY_MS),
                        # Raw candidate censoring counts (Fix 2)
                        "raw_candidate_rows_total": raw_cands_total,
                        "raw_candidate_rows_evaluable_5s": raw_cands_eval,
                        "raw_candidate_rows_no_invocation_within_5s": raw_cands_no_inv,
                        "raw_candidate_rows_right_censored_5s": raw_cands_cens,
                        "same_fn_gap_median_ms": gap_med,
                        "same_fn_gap_p90_ms": gap_p90,
                        # Episode censoring counts (Fix 2)
                        "total_episodes": n_ep_total,
                        "evaluable_episodes": n_ep_eval,
                        "right_censored_episodes": n_ep_cens,
                        "no_invocation_within_5s_episodes": n_ep_no_inv,
                        "incorrect_with_subsequent_req_episodes": ep_incorrect_subseq,
                        # Metric A: Episode-onset (evaluable denominator)
                        "onset_correct_all": on_all,
                        "onset_prec_all_evaluable_pct": _pct(on_all, n_ep_eval),
                        "onset_correct_cold": on_cold,
                        "onset_prec_cold_evaluable_pct": _pct(on_cold, n_ep_eval),
                        "raw_onset_ready_cold": raw_on_ready_cold,
                        "raw_onset_insuff_lead_cold": raw_on_insuff_cold,
                        "accepted_onset_ready_cold": acc_on_ready_cold,
                        # Metric B: Active-episode raw-candidate opportunity (evaluable denominator)
                        "raw_active_5s_correct_all": raw_act_all,
                        "raw_active_5s_prec_all_evaluable_pct": _pct(raw_act_all, n_ep_eval),
                        "evaluable_incorrect_episodes": ep_eval_incorrect,
                        "raw_active_5s_correct_cold": raw_act_cold,
                        "raw_active_5s_prec_cold_evaluable_pct": _pct(raw_act_cold, n_ep_eval),
                        "raw_active_5s_correct_warm": raw_act_warm,
                        # Metric C1: Raw-candidate opportunity readiness
                        "raw_active_5s_ready_all": raw_act_ready_all,
                        "raw_active_5s_insuff_lead_all": raw_act_insuff_all,
                        "raw_active_5s_ready_cold": raw_act_ready_cold,
                        "raw_active_5s_insuff_lead_cold": raw_act_insuff_cold,
                        "raw_active_5s_ready_prec_cold_evaluable_pct": _pct(raw_act_ready_cold, n_ep_eval),
                        "raw_active_episode_any_cand_ready_cold": raw_act_any_ready_cold,
                        # Metric C2: Accepted-prewarm readiness (Fix 1)
                        "accepted_active_5s_correct_all": acc_act_all,
                        "accepted_active_5s_correct_cold": acc_act_cold,
                        "accepted_active_5s_ready_all": acc_act_ready_all,
                        "accepted_active_5s_insuff_lead_all": acc_act_insuff_all,
                        "accepted_active_5s_ready_cold": acc_act_ready_cold,
                        "accepted_active_5s_insuff_lead_cold": acc_act_insuff_cold,
                        "accepted_active_5s_ready_prec_cold_evaluable_pct": _pct(acc_act_ready_cold, n_ep_eval),
                        "accepted_earlier_same_ep_ready_cold": acc_earlier_same_ep_ready_cold,
                        # Unique request counts (no double-counting)
                        "unique_all_reqs_onset_5s": uniq_all_onset,
                        "unique_all_reqs_raw_active_5s": uniq_all_raw_act,
                        "unique_all_reqs_raw_active_5s_ready": uniq_all_raw_ready,
                        "unique_all_reqs_accepted_active_5s": uniq_all_acc_act,
                        "unique_all_reqs_accepted_active_5s_ready": uniq_all_acc_ready,
                        "duplicate_correct_raw_active_5s_episodes_all": raw_act_all - uniq_all_raw_act,
                        "unique_cold_reqs_onset_5s": uniq_cold_onset,
                        "unique_cold_reqs_raw_active_5s": uniq_cold_raw_act,
                        "unique_cold_reqs_raw_active_5s_recall_pct": _pct(uniq_cold_raw_act, n_cold_r),
                        "unique_cold_reqs_raw_active_5s_ready": uniq_cold_raw_ready,
                        "unique_cold_reqs_raw_active_5s_ready_recall_pct": _pct(uniq_cold_raw_ready, n_cold_r),
                        "unique_cold_reqs_accepted_active_5s": uniq_cold_acc_act,
                        "unique_cold_reqs_accepted_active_5s_recall_pct": _pct(uniq_cold_acc_act, n_cold_r),
                        "unique_cold_reqs_accepted_active_5s_ready": uniq_cold_acc_ready,
                        "unique_cold_reqs_accepted_active_5s_ready_recall_pct": _pct(uniq_cold_acc_ready, n_cold_r),
                        "duplicate_correct_raw_active_5s_episodes_cold": raw_act_cold - uniq_cold_raw_act,
                        # Diagnostic: wrong-order function invoked first
                        "episodes_same_fn_later_in_5s_not_next": int(
                            ep_eval_df["any_same_fn_later_in_5s_not_next"].sum()
                        ),
                        # Episode acceptance & suppression
                        "episodes_any_accepted": int(ep_df["episode_any_accepted"].sum()),
                        "episodes_fully_rejected": int((ep_df["episode_any_accepted"] == 0).sum()),
                        "active_all_acc_in_5s": sc_all["acc_in_5s"],
                        "active_all_acc_earlier_same_ep": sc_all["acc_earlier_same_ep"],
                        "active_all_suppressed_same_fn_slot": sc_all["rej_same_slot"],
                        "active_all_suppressed_max_warm": sc_all["rej_max_warm"],
                        "active_all_suppressed_real_warm": sc_all["rej_real_warm"],
                        "active_all_suppressed_mixed": sc_all["rej_mixed"],
                        "active_cold_acc_in_5s": sc_cold["acc_in_5s"],
                        "active_cold_acc_earlier_same_ep": sc_cold["acc_earlier_same_ep"],
                        "active_cold_suppressed_same_fn_slot": sc_cold["rej_same_slot"],
                        "active_cold_suppressed_max_warm": sc_cold["rej_max_warm"],
                        "active_cold_suppressed_real_warm": sc_cold["rej_real_warm"],
                        "active_cold_suppressed_mixed": sc_cold["rej_mixed"],
                    }
                )

                if gap_ms == EPISODE_GAP_PRIMARY_MS:
                    raw_rej = cand_df_pol[cand_df_pol["slot_accepted"] == 0]
                    raw_vc = raw_rej["slot_reject_reason"].value_counts()
                    raw_c5 = raw_rej[raw_rej["strict_5s_correct"] == 1]["slot_reject_reason"].value_counts()
                    raw_c5_cold = raw_rej[raw_rej["strict_5s_correct_cold"] == 1]["slot_reject_reason"].value_counts()

                    suppression_summary_rows.append(
                        {
                            "policy": pol_key,
                            "episode_gap_ms": gap_ms,
                            "raw_candidate_rows_total": raw_cands_total,
                            "raw_candidate_rows_evaluable_5s": raw_cands_eval,
                            "raw_candidate_rows_no_invocation_within_5s": raw_cands_no_inv,
                            "raw_candidate_rows_right_censored_5s": raw_cands_cens,
                            "raw_accepted_prewarms": int((cand_df_pol["slot_accepted"] == 1).sum()),
                            "raw_rejected_total": len(raw_rej),
                            "raw_rejected_same_fn_in_pw_slots": int(raw_vc.get("same_fn_in_pw_slots", 0)),
                            "raw_rejected_max_warm_capacity": int(raw_vc.get("max_warm_capacity_reached", 0)),
                            "raw_rejected_fn_already_real_warm": int(raw_vc.get("fn_already_real_warm", 0)),
                            "raw_correct_5s_all_rej_same_fn_slot": int(raw_c5.get("same_fn_in_pw_slots", 0)),
                            "raw_correct_5s_all_rej_max_warm": int(raw_c5.get("max_warm_capacity_reached", 0)),
                            "raw_correct_5s_all_rej_real_warm": int(raw_c5.get("fn_already_real_warm", 0)),
                            "raw_correct_5s_cold_rej_same_fn_slot": int(raw_c5_cold.get("same_fn_in_pw_slots", 0)),
                            "raw_correct_5s_cold_rej_max_warm": int(raw_c5_cold.get("max_warm_capacity_reached", 0)),
                            "raw_correct_5s_cold_rej_real_warm": int(raw_c5_cold.get("fn_already_real_warm", 0)),
                            "total_episodes": n_ep_total,
                            "evaluable_episodes": n_ep_eval,
                            "right_censored_episodes": n_ep_cens,
                            "no_invocation_within_5s_episodes": n_ep_no_inv,
                            "episodes_any_accepted": int(ep_df["episode_any_accepted"].sum()),
                            "episodes_fully_rejected": int((ep_df["episode_any_accepted"] == 0).sum()),
                            "correct_raw_active_ep_all": raw_act_all,
                            "correct_raw_active_ep_all_acc_in_5s": sc_all["acc_in_5s"],
                            "correct_raw_active_ep_all_acc_earlier_same_ep": sc_all["acc_earlier_same_ep"],
                            "correct_raw_active_ep_all_suppressed_same_fn_slot": sc_all["rej_same_slot"],
                            "correct_raw_active_ep_all_suppressed_max_warm": sc_all["rej_max_warm"],
                            "correct_raw_active_ep_all_suppressed_real_warm": sc_all["rej_real_warm"],
                            "correct_raw_active_ep_all_suppressed_mixed": sc_all["rej_mixed"],
                            "correct_raw_active_ep_cold": raw_act_cold,
                            "correct_raw_active_ep_cold_acc_in_5s": sc_cold["acc_in_5s"],
                            "correct_raw_active_ep_cold_acc_earlier_same_ep": sc_cold["acc_earlier_same_ep"],
                            "correct_raw_active_ep_cold_suppressed_same_fn_slot": sc_cold["rej_same_slot"],
                            "correct_raw_active_ep_cold_suppressed_max_warm": sc_cold["rej_max_warm"],
                            "correct_raw_active_ep_cold_suppressed_real_warm": sc_cold["rej_real_warm"],
                            "correct_raw_active_ep_cold_suppressed_mixed": sc_cold["rej_mixed"],
                            "op_90s_cold_hits": int(cold_r["op_90s_hit_type"].isin(["full", "partial"]).sum()),
                        }
                    )

    lead_df = pd.DataFrame(lead_bucket_rows)
    acc_cmp_df = pd.DataFrame(accepted_5s_vs_90s_rows)
    ep_sum_df = pd.DataFrame(episode_summary_rows)
    req_cov_df = pd.DataFrame(request_coverage_rows)
    supp_sum_df = pd.DataFrame(suppression_summary_rows)

    lead_df.to_csv(OUT_DIR / "v2_1_06a_accepted_lead_time_breakdown.csv", index=False)
    acc_cmp_df.to_csv(OUT_DIR / "v2_1_06_strict_5s_vs_90s_accepted.csv", index=False)
    ep_sum_df.to_csv(OUT_DIR / "v2_1_06b_episode_metrics_sensitivity.csv", index=False)
    req_cov_df.to_csv(OUT_DIR / "v2_1_06c_request_level_5s_coverage.csv", index=False)
    supp_sum_df.to_csv(OUT_DIR / "v2_1_07_slot_suppression_audit.csv", index=False)
    print("Saved all v2.1 Step 5 & Step 6 summary and row-level CSVs; all consistency assertions PASSED.")
    return lead_df, acc_cmp_df, ep_sum_df, req_cov_df, supp_sum_df


# ==============================================================================
# STEP 7 — Memory accounting (preserved & verified)
# ==============================================================================
def step7_memory_accounting(
    sim_results: dict,
    clean_reqs: pd.DataFrame,
    sessions_df: pd.DataFrame,
    pws_global: dict,
    ml_simulator,
    ml_config,
):
    print("\n" + "=" * 72)
    print("STEP 7 — MEMORY ACCOUNTING")
    print("=" * 72)

    mem_rows = []
    for pol_key in [
        "No Prewarming", "Rule Baseline", "Server-Side Markov",
        "Page-Level (ASIP-style)", "Selected ML (Fixed)",
        "Selected ML + Cost-Aware", "Oracle (Upper Bound)",
    ]:
        res = sim_results[("4.0", pol_key)]
        s = res["summary"]
        unused = round(float(s["wasted_mb_s"]), 2)
        total_pw = round(float(s["total_prewarm_mb_s"]), 2)
        consumed_hold = round(total_pw - unused, 2)
        init_overlap = round(256.0 * (float(s["total_saved_ms"]) / 1000.0), 2)
        post_ready_idle = round(consumed_hold - init_overlap, 2)
        total_idle_excl_init = round(unused + post_ready_idle, 2)
        n_hit = int(s["issues_hit"])
        mem_rows.append(
            {
                "policy": pol_key,
                "rtt_ms": 0.0,
                "accepted_prewarms": int(s["issues_total"]),
                "consumed_prewarms": n_hit,
                "unused_prewarms": int(s["issues_wasted"]),
                "unused_prewarm_mb_s": unused,
                "consumed_prewarm_holding_mb_s": consumed_hold,
                "active_init_overlap_mb_s": init_overlap,
                "post_readiness_idle_mb_s": post_ready_idle,
                "total_prewarm_mb_s": total_pw,
                "total_idle_excl_init_mb_s": total_idle_excl_init,
                "mean_pre_hit_holding_s": round((consumed_hold / 256.0) / n_hit, 3) if n_hit else 0.0,
                "mean_post_readiness_idle_s": round((post_ready_idle / 256.0) / n_hit, 3) if n_hit else 0.0,
                "clock_start_rule": "prewarm_issuance (t_pw), verified via raw_lead in ml/simulator.py",
                "overlap_note": "total_prewarm_mb_s = unused_prewarm_mb_s + consumed_prewarm_holding_mb_s; do NOT add them",
            }
        )

    sim_rtt100 = ml_simulator.simulate_prewarms(
        clean_reqs,
        pws_global["4.0"]["Selected ML (Fixed)"],
        sessions_df=sessions_df,
        keep_alive_ms=ml_config.DEFAULT_KEEP_ALIVE_MS,
        cold_scale=1.0,
        rtt_ms=100.0,
        enforce_slots=True,
        max_warm=ml_config.DEFAULT_MAX_WARM,
    )
    iss0 = sim_results[("4.0", "Selected ML (Fixed)")]["issues"]
    iss100 = sim_rtt100["issues"]
    common = iss0.merge(iss100, on=["session_id", "t_ms", "fn"], suffixes=("_0", "_100"))
    common = common[(common["hit_0"] == 1) & (common["hit_100"] == 1)]
    max_diff_rtt_mem = (
        float((common["total_prewarm_mb_s_100"] - common["total_prewarm_mb_s_0"]).abs().max())
        if len(common)
        else 0.0
    )
    print(
        f"Nonzero RTT memory check (RF Fixed, RTT=0 vs 100 on {len(common)} common hits): max |diff| = {max_diff_rtt_mem} MB*s"
    )

    mem_df = pd.DataFrame(mem_rows)
    mem_df.to_csv(OUT_DIR / "v2_1_08_memory_accounting.csv", index=False)
    return mem_df, max_diff_rtt_mem


# ==============================================================================
# STEP 8 — V2.1 Markdown Report (clearly separating Raw Opportunity, Accepted, & 90s)
# ==============================================================================
def step8_write_v21_report(val_meta, acc_cmp_df, ep_sum_df, req_cov_df, supp_sum_df, mem_df, step1_info, max_diff_rtt_mem):
    rf_acc = acc_cmp_df[acc_cmp_df["policy"] == "Selected ML (Fixed)"].iloc[0]
    rf_ep = ep_sum_df[(ep_sum_df["policy"] == "Selected ML (Fixed)") & (ep_sum_df["is_primary_gap"] == 1)].iloc[0]
    rf_req = req_cov_df[req_cov_df["policy"] == "Selected ML (Fixed)"].iloc[0]
    rf_sup = supp_sum_df[supp_sum_df["policy"] == "Selected ML (Fixed)"].iloc[0]
    rf_mem = mem_df[mem_df["policy"] == "Selected ML (Fixed)"].iloc[0]

    lines = [
        "# Post-Hoc Reconstruction Report (v2.1) — Audit v3.4.1-boundary-clean",
        "",
        "## 1. Reproduction Validation Gate (Selected Summary Scope — Fix 3)",
        f"- **PASSED (`{val_meta['n_passed']}/{val_meta['n_checks']}` checks within raw tolerance `|raw_diff| <= {val_meta['abs_tolerance']:.1e}`; `max |raw_diff| = {val_meta['max_abs_diff']:.3e}`).**",
        f"- **Exact scope checked:** `{val_meta['lopo_rows_checked']}/{val_meta['lopo_rows_total']}` rows × `{val_meta['lopo_cols_checked']}/{val_meta['lopo_cols_total']}` columns of `nested_lopo_comparison.csv` (excluding the un-nested Global OOF reference row) and `{val_meta['w_rows_checked']}/{val_meta['w_rows_total']}` rows × `{val_meta['w_cols_checked']}/{val_meta['w_cols_total']}` columns of `nested_objective_w_sensitivity.csv`.",
        "- **Precision caveat:** Because the original summary CSVs store 1-decimal-rounded outputs from `summarize_simulation()`, this gate confirms agreement within raw floating-point tolerance against those rounded reference values for the checked subset of rows and metrics—not every column of every audit file.",
        "",
        "## 2. Explicit Separation of Three Metric Layers (Fixes 1 & 2)",
        "1. **Raw-Candidate Model Opportunity (Pre-Slot):** Evaluates raw threshold-crossing candidates/episodes before `apply_slot_constraints()`, measuring model predictive opportunity independent of slot locking.",
        "2. **Accepted-Prewarm Strict 5 s Performance (Post-Slot, Horizon <= 5 s):** Counts a candidate/episode/request only when `strict_5s_correct == 1`, `eff_lead_ms >= cold_start_ms`, AND `slot_accepted == 1`.",
        "3. **Operational 90 s Warm-Pool Performance (Post-Slot, Keep-Alive <= 90 s):** Original simulator warm-pool retention metrics; NOT 5-second prediction accuracy.",
        f"- **Right-Censoring Rule (Fix 2):** Candidates with `next_req_idx == -1` are split into `no_invocation_within_5s` (`t_ms + 5000 <= duration_ms`; evaluable incorrect positive) vs. `right_censored` (`t_ms + 5000 > duration_ms`; excluded from evaluable precision/accuracy denominators and reported separately). Episodes are split on censoring status as well as intervening requests (`gap_ms = {EPISODE_GAP_PRIMARY_MS:.0f}` ms primary; sensitivity `{EPISODE_GAP_SENSITIVITY_MS}` ms).",
        "",
        "## 3. Selected ML (Fixed) — Verified Results (W = 4.0, gap = 500 ms)",
        "### A. Censoring & Observation Horizon Breakdown",
        f"- **Raw candidates:** `{int(rf_ep['raw_candidate_rows_total'])}` total = `{int(rf_ep['raw_candidate_rows_evaluable_5s'])}` evaluable (`{int(rf_ep['raw_candidate_rows_no_invocation_within_5s'])}` `no_invocation_within_5s`) + `{int(rf_ep['raw_candidate_rows_right_censored_5s'])}` `right_censored`.",
        f"- **Episodes (500 ms gap):** `{int(rf_ep['total_episodes'])}` total = `{int(rf_ep['evaluable_episodes'])}` evaluable (`{int(rf_ep['no_invocation_within_5s_episodes'])}` `no_invocation_within_5s`, `{int(rf_ep['incorrect_with_subsequent_req_episodes'])}` incorrect with subsequent req) + `{int(rf_ep['right_censored_episodes'])}` `right_censored`.",
        f"- **Accepted prewarms:** `{int(rf_acc['accepted_prewarms_total'])}` total = `{int(rf_acc['accepted_prewarms_evaluable_5s'])}` evaluable (`{int(rf_acc['accepted_prewarms_no_invocation_within_5s'])}` `no_invocation_within_5s`) + `{int(rf_acc['accepted_prewarms_right_censored_5s'])}` `right_censored`.",
        "",
        "### B. Raw-Candidate Model Opportunity (Pre-Slot, Evaluable Denominators)",
        f"- **Episode-onset strict 5 s accuracy:** `{int(rf_ep['onset_correct_all'])}/{int(rf_ep['evaluable_episodes'])}` ({rf_ep['onset_prec_all_evaluable_pct']}%) all next reqs; `{int(rf_ep['onset_correct_cold'])}` cold (`{int(rf_ep['raw_onset_ready_cold'])}` raw-ready, `{int(rf_ep['raw_onset_insuff_lead_cold'])}` insufficient lead).",
        f"- **Active-episode strict 5 s accuracy:** `{int(rf_ep['raw_active_5s_correct_all'])}/{int(rf_ep['evaluable_episodes'])}` ({rf_ep['raw_active_5s_prec_all_evaluable_pct']}%) all next reqs (`{int(rf_ep['raw_active_5s_correct_cold'])}` cold, `{int(rf_ep['raw_active_5s_correct_warm'])}` already-warm — warm requests excluded from cold-start mitigation).",
        f"- **Raw-candidate opportunity readiness (cold episodes):** `{int(rf_ep['raw_active_5s_ready_cold'])}` ready inside 5 s (`{int(rf_ep['raw_active_5s_insuff_lead_cold'])}` insufficient lead); `{int(rf_ep['raw_active_episode_any_cand_ready_cold'])}` ready if including earlier onset candidates in the same episode.",
        f"- **Request-level raw-candidate opportunity (cold requests, n=218):** `{int(rf_req['cold_reqs_raw_5s_covered'])}/218` ({rf_req['cold_reqs_raw_5s_coverage_pct']}%) had >=1 eligible 5 s candidate; `{int(rf_req['cold_reqs_raw_5s_ready'])}/218` ({rf_req['cold_reqs_raw_5s_ready_pct']}%) had raw-candidate full readiness (`{int(rf_req['cold_reqs_raw_5s_insuff_lead_only'])}` insufficient lead only).",
        "",
        "### C. Accepted-Prewarm Strict 5 s Performance (Post-Slot, slot_accepted == 1)",
        f"- **Accepted-prewarm strict 5 s episodes (cold):** `{int(rf_ep['accepted_active_5s_correct_cold'])}` accepted in 5 s (`{int(rf_ep['accepted_active_5s_ready_cold'])}` accepted-ready, `{int(rf_ep['accepted_active_5s_insuff_lead_cold'])}` insufficient lead); `{int(rf_ep['accepted_earlier_same_ep_ready_cold'])}` additional cold active episodes had an earlier accepted prewarm in the same episode with full readiness.",
        f"- **Request-level accepted-prewarm strict 5 s recall (cold requests, n=218):** `{int(rf_req['cold_reqs_accepted_5s_covered'])}/218` ({rf_req['cold_reqs_accepted_5s_coverage_pct']}%) covered by an accepted 5 s next-invocation prewarm; **`{int(rf_req['cold_reqs_accepted_5s_ready'])}/218` ({rf_req['cold_reqs_accepted_5s_ready_pct']}%) achieved accepted-prewarm full readiness** (`{int(rf_req['cold_reqs_accepted_5s_insuff_lead_only'])}` accepted with insufficient lead).",
        f"- **Accepted-prewarm strict 5 s precision (evaluable accepted prewarms):** `{int(rf_acc['acc_strict_next_5s_correct_all'])}/{int(rf_acc['accepted_prewarms_evaluable_5s'])}` ({rf_acc['acc_strict_next_5s_prec_all_evaluable_pct']}%) all next reqs; `{int(rf_acc['acc_strict_next_5s_correct_cold'])}/{int(rf_acc['accepted_prewarms_evaluable_5s'])}` ({rf_acc['acc_strict_next_5s_prec_cold_evaluable_pct']}%) cold next reqs; `{int(rf_acc['acc_strict_next_5s_ready_cold'])}/{int(rf_acc['accepted_prewarms_evaluable_5s'])}` ({rf_acc['acc_strict_next_5s_ready_prec_cold_evaluable_pct']}%) cold & fully ready.",
        "",
        "### D. Slot Suppression & Operational 90 s Warm-Pool Performance",
        f"- **Slot suppression (cold correct raw active episodes, n={int(rf_sup['correct_raw_active_ep_cold'])}):** `{int(rf_sup['correct_raw_active_ep_cold_acc_in_5s'])}` accepted in 5 s, `{int(rf_sup['correct_raw_active_ep_cold_acc_earlier_same_ep'])}` accepted earlier in same episode, `{int(rf_sup['correct_raw_active_ep_cold_suppressed_same_fn_slot'])}` suppressed by same-fn slot locking, `{int(rf_sup['correct_raw_active_ep_cold_suppressed_max_warm'])}` rejected by maxWarm=2, `{int(rf_sup['correct_raw_active_ep_cold_suppressed_real_warm'])}` real-warm, `{int(rf_sup['correct_raw_active_ep_cold_suppressed_mixed'])}` mixed.",
        f"- **Operational 90 s warm-pool performance (unchanged):** `{int(rf_acc['op_90s_cold_hits'])}/218` ({rf_acc['op_90s_cold_recall_pct']}%) recall, `{rf_acc['op_90s_precision_pct']}%` precision, `{rf_acc['op_90s_mean_saved_ms']} ms` mean saved, `{rf_acc['op_90s_p95_latency_ms']} ms` p95. Of these 180 hits, `{int(rf_acc['acc_warm_pool_only_hits_gt_5s'])}` arrived >5 s after accepted prewarm issuance, and `{int(rf_req['cold_reqs_without_raw_5s_cand_served_90s'])}` cold requests were served warm despite having NO raw eligible candidate in the preceding 5 s.",
        f"- **Memory accounting:** Unused `{rf_mem['unused_prewarm_mb_s']:,.1f}` + consumed holding `{rf_mem['consumed_prewarm_holding_mb_s']:,.1f}` (`{rf_mem['post_readiness_idle_mb_s']:,.1f}` post-readiness idle) = `{rf_mem['total_prewarm_mb_s']:,.1f}` MB·s total (clock starts at `t_pw`; RTT=100 vs 0 max diff = `{max_diff_rtt_mem}` MB·s).",
        "",
        "## 4. Remaining Limitations",
        f"- Sampled NPZ checkpoint schema: `{step1_info['npz_schema']}`.",
        "- Rule Baseline (`rule_baseline_issues.csv`) records only post-slot accepted issues; raw pre-slot candidate opportunity and slot suppression cannot be observed for Rule Baseline.",
        "- Threshold-free probability audits require sample-level outer OOF probabilities (`fold_*.npz`) + `labeled.csv`, and isolating pointer kinematics from route/DOM state requires feature-ablation retraining (excluded here).",
        "",
    ]
    report_path = OUT_DIR / "v2_1_09_posthoc_reconstruction_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved concise v2.1 Markdown report -> {report_path.name}")


def main():
    step1_info = step1_verify_inputs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    import ml.baselines as ml_baselines
    import ml.config as ml_config
    import ml.simulator as ml_simulator

    sessions_df, clean_reqs, rule_issues_clean, _ = load_boundary_clean_inputs(ml_simulator)
    pws_global, _ = step2_reconstruct_candidates(step1_info["json_files"])
    sim_results, _, val_meta, rule_pws, oracle_pws, no_pws = step3_and_4_reconstruct_and_validate(
        pws_global,
        sessions_df,
        clean_reqs,
        rule_issues_clean,
        ml_simulator,
        ml_baselines,
        ml_config,
    )
    _, acc_cmp_df, ep_sum_df, req_cov_df, supp_sum_df = step5_and_6_v21_analysis(
        pws_global,
        sim_results,
        clean_reqs,
        sessions_df,
        rule_pws,
        oracle_pws,
        no_pws,
        ml_simulator,
        ml_config,
    )
    mem_df, max_diff_rtt_mem = step7_memory_accounting(
        sim_results, clean_reqs, sessions_df, pws_global, ml_simulator, ml_config
    )
    step8_write_v21_report(
        val_meta, acc_cmp_df, ep_sum_df, req_cov_df, supp_sum_df, mem_df, step1_info, max_diff_rtt_mem
    )
    print("\nALL V2.1 STEPS (1-8) COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
