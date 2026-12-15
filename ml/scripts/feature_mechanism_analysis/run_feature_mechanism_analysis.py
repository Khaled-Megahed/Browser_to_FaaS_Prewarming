"""Stage 1 Step 5: Feature Mechanism Decomposition & Per-Function Error Analysis.

Read-only analytical decomposition over frozen Stage 1 outputs:
- Original Nested LOPO / 7-subset Feature Ablation (ablation_audit_sk161/)
- DOM-Hover-Only Nested LOPO (stage_1_experiments/dom_hover_only/)
- Keep-Alive Sensitivity 15/30/60/90s (stage_1_experiments/keep_alive_sensitivity/)

Does NOT rerun any prior experiment or train any new ML models.
Outputs all Stage 1 Step 5 CSVs, entanglement JSON, and validation JSON to:
  the configured feature-mechanism output directory.
"""

import glob
import hashlib
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import sklearn

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
ML_PKG_PARENT = os.environ.get("ML_ROOT", os.path.join(REPO_ROOT, "ml", "source"))
OUT_REMOTE = os.environ.get("PROCESSED_DATA_DIR", os.path.join(REPO_ROOT, "data", "processed_dataset"))
ABL_SCRIPT_DIR = os.path.join(REPO_ROOT, "ml", "scripts", "ablation")
ABL_DIR = os.environ.get("ABLATION_OUT_DIR", os.path.join(REPO_ROOT, "experiments", "feature_ablation"))
DOM_DIR = os.environ.get("DOM_HOVER_EXP_DIR", os.path.join(REPO_ROOT, "experiments", "dom_hover"))
KA_DIR = os.environ.get("KEEP_ALIVE_EXP_DIR", os.path.join(REPO_ROOT, "experiments", "keep_alive"))
OUT_DIR = os.environ.get("MECHANISM_OUT_DIR", os.path.join(REPO_ROOT, "experiments", "feature_ablation"))

for _p in (ML_PKG_PARENT, ABL_SCRIPT_DIR, ABL_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ml.baselines import (
    extract_page_entries,
    fit_asip_page_probs,
    fit_markov_transitions,
    predict_asip_prewarms,
    predict_markov_prewarms,
)
from ml.config import FUNCTIONS
from ml.features import build_target_fn_lookup
from ml.simulator import load_requests_from_out, simulate_prewarms
from run_ablation_sk161 import load_boundary_clean_dataset

METHODS = [
    "Full_99_RF",
    "NoKinematics_RF",
    "DOM_Hover_Only",
    "ContextOnly_SelectedML",
    "ContextOnly_RF_Only",
    "Markov_Nested",
    "Rule_Baseline",
    "ASIP_Nested",
]
KEEP_ALIVES_S = [15, 30, 60, 90]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def count_files_under(path: str) -> int:
    tot = 0
    for _, _, files in os.walk(path):
        tot += len(files)
    return tot


def pct(num: float, den: float, digits: int = 2) -> float:
    return round((float(num) / float(den)) * 100.0, digits) if den else 0.0


def q_val(arr: np.ndarray, q: float) -> float:
    arr = arr[~np.isnan(arr)]
    return round(float(np.quantile(np.sort(arr), q)), 1) if len(arr) else np.nan


def load_boundary_clean_meta() -> Dict:
    data = load_boundary_clean_dataset()
    feat_df = data["df"]
    elig = data["elig"]
    feat_elig = feat_df.loc[elig].copy().reset_index(drop=True)
    assert len(feat_elig) == 74226

    lab = pd.read_csv(os.path.join(OUT_REMOTE, "labeled.csv"))
    lab["session_id"] = lab["session_id"].astype(str)
    lab["t_ms"] = pd.to_numeric(lab["t_ms"], errors="coerce")

    first_sample_t_map: Dict[str, float] = {
        str(sid): float(g["t_ms"].min()) for sid, g in lab.groupby("session_id", sort=False)
    }

    # Align raw hover columns with exact 74,226 boundary-clean eligible rows on (session_id, t_ms)
    elig_keys = feat_elig[["session_id", "t_ms"]].copy()
    elig_keys["session_id"] = elig_keys["session_id"].astype(str)
    elig_keys["t_ms"] = pd.to_numeric(elig_keys["t_ms"], errors="coerce")
    lab_dedup = lab.drop_duplicates(subset=["session_id", "t_ms"]).copy()
    elig_raw = elig_keys.merge(
        lab_dedup[["session_id", "t_ms", "hover_id", "dom_hover_id", "hover_ms", "dom_hover_ms"]],
        on=["session_id", "t_ms"],
        how="left",
    )
    assert len(elig_raw) == 74226

    target_map_df = pd.read_csv(os.path.join(OUT_REMOTE, "target_map.csv"))
    end_t_map = data["end_t_map"]
    target_map_df["session_id"] = target_map_df["session_id"].astype(str)
    target_map_df["t_ms"] = pd.to_numeric(target_map_df["t_ms"], errors="coerce")
    tmap_clean = target_map_df[target_map_df["t_ms"] <= target_map_df["session_id"].map(end_t_map)].reset_index(drop=True)

    return {
        "feat_df": feat_df,
        "feat_elig": feat_elig,
        "elig_raw": elig_raw,
        "fcols": data["fcols"],
        "end_t_map": end_t_map,
        "first_sample_t_map": first_sample_t_map,
        "reqs_df": data["reqs_df"],
        "sessions_df": data["sessions_df"],
        "target_map_df": tmap_clean,
    }


def load_all_raw_candidate_streams(meta: Dict) -> Dict[str, Optional[Dict[str, List[Tuple[float, str, float]]]]]:
    all_sids = sorted(meta["reqs_df"]["session_id"].astype(str).unique().tolist())

    def load_ckpt(subset: str, key: str) -> Dict[str, List[Tuple[float, str, float]]]:
        out: Dict[str, List[Tuple[float, str, float]]] = {sid: [] for sid in all_sids}
        for jf in sorted(glob.glob(os.path.join(ABL_DIR, "checkpoints", subset, "fold_*.json"))):
            with open(jf, "r", encoding="utf-8") as f:
                rec = json.load(f)
            for sid, lst in rec[key].items():
                out[str(sid)] = [(float(t), str(fn), float(sc)) for t, fn, sc in lst]
        return out

    def load_dom() -> Dict[str, List[Tuple[float, str, float]]]:
        out: Dict[str, List[Tuple[float, str, float]]] = {sid: [] for sid in all_sids}
        for cf in sorted(glob.glob(os.path.join(DOM_DIR, "decision_traces", "fold_*_candidates.csv"))):
            cdf = pd.read_csv(cf)
            for sid, g in cdf.groupby("session_id", sort=False):
                out[str(sid)] = list(
                    zip(
                        pd.to_numeric(g["t_ms"]).to_numpy(float),
                        g["fn"].astype(str).to_numpy(),
                        pd.to_numeric(g["dom_hover_ms"]).to_numpy(float),
                    )
                )
        return out

    # Markov & ASIP deterministic replay of frozen thresholds (identical to Step 4)
    with open(os.path.join(KA_DIR, "config.json"), "r", encoding="utf-8") as f:
        ka_cfg = json.load(f)
    off_eval_dir = ka_cfg["canonical_paths"]["official_eval_dir"]
    off_fp = pd.read_csv(os.path.join(off_eval_dir, "nested_fold_hyperparams.csv"))
    ev_raw = pd.read_csv(os.path.join(OUT_REMOTE, "events.csv"))
    ev_raw["_sid"] = ev_raw["session_id"].astype(str)
    ev_raw["_t"] = pd.to_numeric(ev_raw["t_ms"], errors="coerce")
    events_clean = ev_raw[ev_raw["_t"] <= ev_raw["_sid"].map(meta["end_t_map"])].drop(columns=["_sid", "_t"]).reset_index(drop=True)
    page_entries = extract_page_entries(events_clean, meta["feat_df"])
    reqs_df = meta["reqs_df"]

    mk_pws: Dict[str, List[Tuple[float, str, float]]] = {sid: [] for sid in all_sids}
    as_pws: Dict[str, List[Tuple[float, str, float]]] = {sid: [] for sid in all_sids}
    for _, r in off_fp.iterrows():
        p_test = str(r["participant"])
        tr_reqs = reqs_df[reqs_df["participant_code"].astype(str) != p_test]
        te_reqs = reqs_df[reqs_df["participant_code"].astype(str) == p_test]
        te_sids = te_reqs["session_id"].astype(str).unique().tolist()
        mk_pws.update(predict_markov_prewarms(te_reqs, fit_markov_transitions(tr_reqs), float(r["markov_th"])))
        as_pws.update(predict_asip_prewarms(te_sids, page_entries, fit_asip_page_probs(tr_reqs, page_entries), float(r["asip_th"])))

    return {
        "Full_99_RF": load_ckpt("Full_99", "pws_selected"),
        "NoKinematics_RF": load_ckpt("NoKinematics", "pws_selected"),
        "ContextOnly_SelectedML": load_ckpt("ContextOnly", "pws_selected"),
        "ContextOnly_RF_Only": load_ckpt("ContextOnly", "pws_rf"),
        "DOM_Hover_Only": load_dom(),
        "Markov_Nested": mk_pws,
        "ASIP_Nested": as_pws,
        "Rule_Baseline": None,  # Rule emits KA-specific native issues; un-admitted raw candidates not logged separately
    }


def compute_per_function_results(
    fixed_218_keys: set,
    agg_full_ref: pd.DataFrame,
    agg_fixed_ref: pd.DataFrame,
) -> Tuple[pd.DataFrame, List[Dict]]:
    rows = []
    recon_checks = []
    per_run_dir = os.path.join(KA_DIR, "per_run_outputs")

    for ka_s in KEEP_ALIVES_S:
        for method in METHODS:
            h_path = os.path.join(per_run_dir, f"{method}_ka{ka_s}s_hits.csv")
            i_path = os.path.join(per_run_dir, f"{method}_ka{ka_s}s_issues.csv")
            hits_df = pd.read_csv(h_path)
            issues_df = pd.read_csv(i_path)

            hits_df["session_id"] = hits_df["session_id"].astype(str)
            hits_df["trial_id"] = hits_df["trial_id"].astype(str)
            issues_df["session_id"] = issues_df["session_id"].astype(str)
            issues_df["trial_id"] = issues_df["trial_id"].astype(str)

            is_fixed = [
                (sid, tid) in fixed_218_keys
                for sid, tid in zip(hits_df["session_id"], hits_df["trial_id"])
            ]
            hits_fixed = hits_df[is_fixed].copy()

            for view, h_sub, iss_sub, ref_df in [
                ("full_replay", hits_df, issues_df, agg_full_ref),
                ("fixed_218", hits_fixed, None, agg_fixed_ref),
            ]:
                cold_sub = h_sub[h_sub["already_warm"] == 0].copy()

                for fn in FUNCTIONS:
                    hf_all = h_sub[h_sub["fn"] == fn]
                    hc = cold_sub[cold_sub["fn"] == fn]
                    n_total_fn = int(len(hf_all))
                    n_cold = int(len(hc))
                    n_full = int((hc["hit_type"] == "full").sum())
                    n_part = int((hc["hit_type"] == "partial").sum())
                    n_hit = n_full + n_part
                    n_miss = int((hc["hit_type"] == "miss").sum())
                    assert n_full + n_part + n_miss == n_cold, f"Sum mismatch {view} {ka_s} {method} {fn}"

                    saved_arr = hc["saved_ms"].to_numpy(float)
                    r_lat_arr = hc["reactive_latency_ms"].to_numpy(float)
                    p_lat_arr = hc["policy_latency_ms"].to_numpy(float)
                    leads = hc.loc[hc["hit_type"].isin(["full", "partial"]), "lead_ms"].to_numpy(float)
                    le5 = hc[hc["hit_type"].isin(["full", "partial"]) & (hc["lead_ms"] > 0) & (hc["lead_ms"] <= 5000.0)]
                    le5_full = le5[le5["hit_type"] == "full"]
                    gt5 = hc[hc["hit_type"].isin(["full", "partial"]) & (hc["lead_ms"] > 5000.0)]

                    mean_saved = round(float(np.mean(saved_arr)), 2) if n_cold else np.nan
                    p95_saved_req = q_val(saved_arr, 0.95) if n_cold else np.nan
                    r_p95 = q_val(r_lat_arr, 0.95) if n_cold else np.nan
                    p_p95 = q_val(p_lat_arr, 0.95) if n_cold else np.nan
                    tail_red = round(float(r_p95 - p_p95), 1) if (n_cold and pd.notna(r_p95)) else np.nan
                    med_lead = round(float(np.median(leads)), 1) if len(leads) else np.nan
                    mean_lead = round(float(np.mean(leads)), 1) if len(leads) else np.nan

                    if iss_sub is not None:
                        iss_f = iss_sub[iss_sub["fn"] == fn]
                        itot = int(len(iss_f))
                        ihit = int((iss_f["hit"] == 1).sum())
                        iwst = int((iss_f["wasted"] == 1).sum())
                        assert ihit + iwst == itot
                        op_prec = pct(ihit, itot) if itot else np.nan
                        w_mbs = round(float(iss_f["wasted_mb_s"].sum()), 2)
                        t_mbs = round(float(iss_f["total_prewarm_mb_s"].sum()), 2)
                    else:
                        itot = np.nan
                        ihit = np.nan
                        iwst = np.nan
                        op_prec = np.nan
                        w_mbs = np.nan
                        t_mbs = np.nan

                    rows.append(
                        {
                            "view": view,
                            "keep_alive_s": ka_s,
                            "method": method,
                            "fn": fn,
                            "total_fn_requests": n_total_fn,
                            "cold_requests": n_cold,
                            "hits_total": n_hit,
                            "hits_full": n_full,
                            "hits_partial": n_part,
                            "misses": n_miss,
                            "op_recall_pct": pct(n_hit, n_cold) if n_cold else np.nan,
                            "full_hit_rate_pct": pct(n_full, n_cold) if n_cold else np.nan,
                            "partial_hit_rate_pct": pct(n_part, n_cold) if n_cold else np.nan,
                            "issues_total": itot,
                            "issues_hit": ihit,
                            "issues_wasted": iwst,
                            "op_precision_pct": op_prec,
                            "mean_saved_ms": mean_saved,
                            "p95_request_saved_ms": p95_saved_req,
                            "reactive_p95_ms": r_p95,
                            "policy_p95_ms": p_p95,
                            "tail_p95_reduction_ms": tail_red,
                            "median_hit_lead_ms": med_lead,
                            "mean_hit_lead_ms": mean_lead,
                            "strict_5s_hits_n": int(len(le5)),
                            "strict_5s_hits_pct": pct(len(le5), n_cold) if n_cold else np.nan,
                            "strict_5s_ready_n": int(len(le5_full)),
                            "strict_5s_ready_pct": pct(len(le5_full), n_cold) if n_cold else np.nan,
                            "retention_gt_5s_hits_n": int(len(gt5)),
                            "wasted_mb_s": w_mbs,
                            "total_prewarm_mb_s": t_mbs,
                        }
                    )

                # Verify exact reconciliation of sums across the 8 functions vs Step 4 aggregate CSV
                ref_row = ref_df[(ref_df["keep_alive_s"] == ka_s) & (ref_df["method"] == method)].iloc[0]
                cur = [r for r in rows[-8:]]
                sum_cold = sum(r["cold_requests"] for r in cur)
                sum_full = sum(r["hits_full"] for r in cur)
                sum_part = sum(r["hits_partial"] for r in cur)
                sum_miss = sum(r["misses"] for r in cur)
                assert sum_cold == int(ref_row["cold_requests"])
                assert sum_full == int(ref_row["hits_full"])
                assert sum_part == int(ref_row["hits_partial"])
                assert sum_miss == int(ref_row["misses"])
                mean_diff = abs(float(cold_sub["saved_ms"].mean()) - float(ref_row["mean_saved_per_cold_ms"]))
                assert mean_diff <= 0.11, f"Mean saved diff {mean_diff} on {view} {ka_s} {method}"
                if iss_sub is not None:
                    sum_iss = sum(r["issues_total"] for r in cur)
                    sum_wst = sum(r["issues_wasted"] for r in cur)
                    sum_tmbs = sum(r["total_prewarm_mb_s"] for r in cur)
                    assert sum_iss == int(ref_row["accepted_prewarms"])
                    assert sum_wst == int(ref_row["wasted_prewarms"])
                    assert abs(sum_tmbs - float(ref_row["total_prewarm_mb_s"])) <= 0.15
                recon_checks.append(
                    {
                        "view": view,
                        "keep_alive_s": ka_s,
                        "method": method,
                        "cold_requests": sum_cold,
                        "hits_full": sum_full,
                        "hits_partial": sum_part,
                        "misses": sum_miss,
                        "mean_saved_diff": round(mean_diff, 4),
                        "status": "PASS",
                    }
                )

    df_out = pd.DataFrame(rows)
    # Add deltas vs KA=90s for same (view, method, fn)
    ref90 = df_out[df_out["keep_alive_s"] == 90].set_index(["view", "method", "fn"])
    for col in ["mean_saved_ms", "op_recall_pct", "full_hit_rate_pct", "strict_5s_ready_pct"]:
        deltas = []
        for _, r in df_out.iterrows():
            v90 = ref90.loc[(r["view"], r["method"], r["fn"]), col]
            deltas.append(round(float(r[col] - v90), 2) if (pd.notna(r[col]) and pd.notna(v90)) else np.nan)
        df_out[f"delta_vs_90s_{col}"] = deltas

    return df_out, recon_checks


def compute_lead_time_analysis(
    meta: Dict,
    raw_streams: Dict[str, Optional[Dict[str, List[Tuple[float, str, float]]]]],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    first_sample_map = meta["first_sample_t_map"]
    per_run_dir = os.path.join(KA_DIR, "per_run_outputs")

    # Index raw timestamps by (method, sid, fn) sorted ascending for fast window lookup
    raw_idx: Dict[str, Dict[Tuple[str, str], np.ndarray]] = {}
    for method, stream in raw_streams.items():
        if stream is None:
            raw_idx[method] = None
            continue
        m_idx: Dict[Tuple[str, str], List[float]] = {}
        for sid, lst in stream.items():
            for t, fn, _ in lst:
                m_idx.setdefault((str(sid), str(fn)), []).append(float(t))
        raw_idx[method] = {k: np.sort(np.asarray(v, dtype=float)) for k, v in m_idx.items()}

    summary_rows = []
    transition_rows = []
    lead_issue_match_max_err = 0.0
    lead_issue_match_count = 0

    for ka_s in KEEP_ALIVES_S:
        ka_ms = float(ka_s * 1000)
        req_records_by_method: Dict[str, pd.DataFrame] = {}

        for method in METHODS:
            hits_df = pd.read_csv(os.path.join(per_run_dir, f"{method}_ka{ka_s}s_hits.csv"))
            issues_df = pd.read_csv(os.path.join(per_run_dir, f"{method}_ka{ka_s}s_issues.csv"))
            hits_df["session_id"] = hits_df["session_id"].astype(str)
            hits_df["trial_id"] = hits_df["trial_id"].astype(str)
            issues_df["session_id"] = issues_df["session_id"].astype(str)
            issues_df["trial_id"] = issues_df["trial_id"].astype(str)

            # Index accepted issues by (sid, fn) sorted by t_ms for exact accepted timestamp cross-check
            iss_by_sf: Dict[Tuple[str, str], np.ndarray] = {}
            for (sid, fn), g in issues_df.groupby(["session_id", "fn"], sort=False):
                iss_by_sf[(str(sid), str(fn))] = np.sort(pd.to_numeric(g["t_ms"]).to_numpy(float))

            cold = hits_df[hits_df["already_warm"] == 0].copy().reset_index(drop=True)
            m_raw = raw_idx[method]

            recs = []
            for _, r in cold.iterrows():
                sid = str(r["session_id"])
                tid = str(r["trial_id"])
                fn = str(r["fn"])
                rt = float(r["request_t_ms"])
                cs = float(r["cold_start_ms"])
                ht = str(r["hit_type"])
                lead = float(r["lead_ms"]) if pd.notna(r["lead_ms"]) else np.nan
                saved = float(r["saved_ms"])

                first_samp_t = first_sample_map.get(sid, np.inf)
                pre_telemetry = int(rt <= first_samp_t)

                # Accepted prewarm timestamp and readiness timestamp
                if ht in ("full", "partial"):
                    acc_approx = rt - lead
                    cand_acc = iss_by_sf.get((sid, fn), np.empty(0))
                    in_win = cand_acc[(cand_acc < rt) & ((rt - cand_acc) <= ka_ms)]
                    assert len(in_win) > 0, f"No matching issue for hit {method} KA={ka_s} {sid} {fn} rt={rt}"
                    acc_exact = float(in_win[0])  # simulator uses prior[0] (earliest accepted issue in window)
                    err = abs((rt - acc_exact) - lead)
                    lead_issue_match_max_err = max(lead_issue_match_max_err, err)
                    lead_issue_match_count += 1
                    assert err <= 0.11, f"Lead mismatch err={err} on {method} {ka_s} {sid} {fn}"
                    ready_t = acc_exact + cs
                    exact_lead = rt - acc_exact
                    slack = exact_lead - cs
                else:
                    acc_exact = np.nan
                    ready_t = np.nan
                    exact_lead = np.nan
                    slack = np.nan

                # Earliest raw candidate in KA window and 5s window
                if m_raw is not None:
                    arr = m_raw.get((sid, fn), np.empty(0))
                    arr_ka = arr[(arr < rt) & ((rt - arr) <= ka_ms)]
                    arr_5s = arr[(arr < rt) & ((rt - arr) <= 5000.0)]
                    earliest_ka = float(arr_ka[0]) if len(arr_ka) else np.nan
                    earliest_5s = float(arr_5s[0]) if len(arr_5s) else np.nan
                    pred_lead_ka = (rt - earliest_ka) if pd.notna(earliest_ka) else np.nan
                    pred_to_acc = (acc_exact - earliest_ka) if (pd.notna(acc_exact) and pd.notna(earliest_ka)) else np.nan
                    miss_pre = int(ht == "miss" and pre_telemetry == 1)
                    miss_no_cand = int(ht == "miss" and pre_telemetry == 0 and len(arr_ka) == 0)
                    miss_sup = int(ht == "miss" and pre_telemetry == 0 and len(arr_ka) > 0)
                else:
                    earliest_ka = np.nan
                    earliest_5s = np.nan
                    pred_lead_ka = np.nan
                    pred_to_acc = np.nan
                    miss_pre = int(ht == "miss" and pre_telemetry == 1)
                    miss_no_cand = np.nan
                    miss_sup = np.nan

                recs.append(
                    {
                        "session_id": sid,
                        "trial_id": tid,
                        "fn": fn,
                        "request_t_ms": rt,
                        "cold_start_ms": cs,
                        "hit_type": ht,
                        "saved_ms": saved,
                        "lead_ms": exact_lead,
                        "earliest_pred_in_ka_t_ms": earliest_ka,
                        "earliest_pred_in_5s_t_ms": earliest_5s,
                        "accepted_prewarm_t_ms": acc_exact,
                        "readiness_t_ms": ready_t,
                        "slack_ms": slack,
                        "pred_lead_ka_ms": pred_lead_ka,
                        "pred_to_accept_delay_ms": pred_to_acc,
                        "miss_pre_telemetry": miss_pre,
                        "miss_no_raw_cand_in_ka": miss_no_cand,
                        "miss_suppressed_by_slot": miss_sup,
                    }
                )
            req_df = pd.DataFrame(recs)
            req_records_by_method[method] = req_df

            for fn_key in FUNCTIONS + ["ALL"]:
                sub = req_df if fn_key == "ALL" else req_df[req_df["fn"] == fn_key]
                n_c = int(len(sub))
                sub_hit = sub[sub["hit_type"].isin(["full", "partial"])]
                sub_full = sub[sub["hit_type"] == "full"]
                sub_part = sub[sub["hit_type"] == "partial"]
                sub_miss = sub[sub["hit_type"] == "miss"]
                has_raw = m_raw is not None

                summary_rows.append(
                    {
                        "keep_alive_s": ka_s,
                        "method": method,
                        "fn": fn_key,
                        "cold_requests": n_c,
                        "hits_full": int(len(sub_full)),
                        "hits_partial": int(len(sub_part)),
                        "misses": int(len(sub_miss)),
                        "miss_pre_telemetry_n": int(sub["miss_pre_telemetry"].sum()),
                        "miss_no_raw_cand_in_ka_n": int(sub["miss_no_raw_cand_in_ka"].sum()) if has_raw else np.nan,
                        "miss_suppressed_by_slot_n": int(sub["miss_suppressed_by_slot"].sum()) if has_raw else np.nan,
                        "cold_start_ms": round(float(sub["cold_start_ms"].iloc[0]), 1) if (n_c and fn_key != "ALL") else (round(float(sub["cold_start_ms"].mean()), 1) if n_c else np.nan),
                        "median_pred_lead_ka_ms": q_val(sub["pred_lead_ka_ms"].to_numpy(float), 0.5) if has_raw else np.nan,
                        "iqr_pred_lead_ka_ms": round(q_val(sub["pred_lead_ka_ms"].to_numpy(float), 0.75) - q_val(sub["pred_lead_ka_ms"].to_numpy(float), 0.25), 1) if (has_raw and sub["pred_lead_ka_ms"].notna().sum() > 0) else np.nan,
                        "median_hit_lead_ms": q_val(sub_hit["lead_ms"].to_numpy(float), 0.5),
                        "p25_hit_lead_ms": q_val(sub_hit["lead_ms"].to_numpy(float), 0.25),
                        "p75_hit_lead_ms": q_val(sub_hit["lead_ms"].to_numpy(float), 0.75),
                        "median_full_hit_lead_ms": q_val(sub_full["lead_ms"].to_numpy(float), 0.5),
                        "median_partial_hit_lead_ms": q_val(sub_part["lead_ms"].to_numpy(float), 0.5),
                        "median_pred_to_accept_delay_ms": q_val(sub_hit["pred_to_accept_delay_ms"].to_numpy(float), 0.5) if has_raw else np.nan,
                        "median_full_slack_ms": q_val(sub_full["slack_ms"].to_numpy(float), 0.5),
                        "median_partial_deficit_ms": round(-q_val(sub_part["slack_ms"].to_numpy(float), 0.5), 1) if len(sub_part) else np.nan,
                        "mean_saved_ms": round(float(sub["saved_ms"].mean()), 2) if n_c else np.nan,
                    }
                )

        # Paired Full_99_RF vs DOM_Hover_Only transition breakdown
        rf_df = req_records_by_method["Full_99_RF"].set_index(["session_id", "trial_id"])
        dm_df = req_records_by_method["DOM_Hover_Only"].set_index(["session_id", "trial_id"])
        assert rf_df.index.equals(dm_df.index)
        paired = pd.DataFrame(
            {
                "fn": rf_df["fn"],
                "rf_ht": rf_df["hit_type"],
                "dm_ht": dm_df["hit_type"],
                "rf_saved": rf_df["saved_ms"],
                "dm_saved": dm_df["saved_ms"],
                "diff_saved": rf_df["saved_ms"] - dm_df["saved_ms"],
                "rf_lead": rf_df["lead_ms"],
                "dm_lead": dm_df["lead_ms"],
                "rf_pred_lead": rf_df["pred_lead_ka_ms"],
                "dm_pred_lead": dm_df["pred_lead_ka_ms"],
            }
        )

        for fn_key in FUNCTIONS + ["ALL"]:
            sub = paired if fn_key == "ALL" else paired[paired["fn"] == fn_key]
            n_c = int(len(sub))
            total_diff_sum = float(sub["diff_saved"].sum())
            c_ff = sub[(sub["rf_ht"] == "full") & (sub["dm_ht"] == "full")]
            c_fp = sub[(sub["rf_ht"] == "full") & (sub["dm_ht"] == "partial")]
            c_fm = sub[(sub["rf_ht"] == "full") & (sub["dm_ht"] == "miss")]
            c_pf = sub[(sub["rf_ht"] == "partial") & (sub["dm_ht"] == "full")]
            c_pp = sub[(sub["rf_ht"] == "partial") & (sub["dm_ht"] == "partial")]
            c_pm = sub[(sub["rf_ht"] == "partial") & (sub["dm_ht"] == "miss")]
            c_mf = sub[(sub["rf_ht"] == "miss") & (sub["dm_ht"] == "full")]
            c_mp = sub[(sub["rf_ht"] == "miss") & (sub["dm_ht"] == "partial")]
            c_mm = sub[(sub["rf_ht"] == "miss") & (sub["dm_ht"] == "miss")]

            both_hit = sub[sub["rf_ht"].isin(["full", "partial"]) & sub["dm_ht"].isin(["full", "partial"])]
            lead_adv_both = (both_hit["rf_lead"] - both_hit["dm_lead"]).to_numpy(float)
            both_pred = sub[sub["rf_pred_lead"].notna() & sub["dm_pred_lead"].notna()]
            pred_adv_both = (both_pred["rf_pred_lead"] - both_pred["dm_pred_lead"]).to_numpy(float)

            transition_rows.append(
                {
                    "keep_alive_s": ka_s,
                    "fn": fn_key,
                    "cold_requests": n_c,
                    "rf_mean_saved_ms": round(float(sub["rf_saved"].mean()), 2) if n_c else np.nan,
                    "dom_mean_saved_ms": round(float(sub["dm_saved"].mean()), 2) if n_c else np.nan,
                    "rf_minus_dom_mean_saved_ms": round(float(sub["diff_saved"].mean()), 2) if n_c else np.nan,
                    "rf_minus_dom_total_saved_ms": round(total_diff_sum, 1),
                    "n_full_full": int(len(c_ff)),
                    "n_full_partial": int(len(c_fp)),
                    "n_full_miss": int(len(c_fm)),
                    "n_partial_full": int(len(c_pf)),
                    "n_partial_partial": int(len(c_pp)),
                    "n_partial_miss": int(len(c_pm)),
                    "n_miss_full": int(len(c_mf)),
                    "n_miss_partial": int(len(c_mp)),
                    "n_miss_miss": int(len(c_mm)),
                    "sum_diff_full_partial_ms": round(float(c_fp["diff_saved"].sum()), 1),
                    "sum_diff_partial_partial_ms": round(float(c_pp["diff_saved"].sum()), 1),
                    "sum_diff_rf_hit_dom_miss_ms": round(float(c_fm["diff_saved"].sum() + c_pm["diff_saved"].sum()), 1),
                    "sum_diff_rf_miss_or_worse_dom_ms": round(float(c_pf["diff_saved"].sum() + c_mf["diff_saved"].sum() + c_mp["diff_saved"].sum()), 1),
                    "median_rf_minus_dom_lead_both_hits_ms": q_val(lead_adv_both, 0.5),
                    "median_rf_minus_dom_raw_pred_lead_ms": q_val(pred_adv_both, 0.5),
                }
            )

    check_info = {
        "hit_to_issue_timestamp_matches": lead_issue_match_count,
        "max_timestamp_rounding_diff_ms": round(lead_issue_match_max_err, 6),
        "status": "PASS",
    }
    return pd.DataFrame(summary_rows), pd.DataFrame(transition_rows), check_info


def compute_feature_entanglement_stats(meta: Dict) -> Dict:
    el = meta["elig_raw"]
    feat_elig = meta["feat_elig"]
    fcols = meta["fcols"]
    tmap = meta["target_map_df"]
    smap, gmap = build_target_fn_lookup(tmap)

    sids = el["session_id"].astype(str).tolist()
    hids = el["hover_id"].fillna("").astype(str).tolist()
    dhids = el["dom_hover_id"].fillna("").astype(str).tolist()

    h_fns = ["" if not tid else smap.get((sid, tid), gmap.get(tid, "")) for sid, tid in zip(sids, hids)]
    dh_fns = ["" if not tid else smap.get((sid, tid), gmap.get(tid, "")) for sid, tid in zip(sids, dhids)]

    n = len(el)
    has_geo_id = sum(1 for x in hids if x != "")
    has_dom_id = sum(1 for x in dhids if x != "")
    has_geo_fn = sum(1 for x in h_fns if x != "")
    has_dom_fn = sum(1 for x in dh_fns if x != "")
    has_union_fn = sum(1 for a, b in zip(h_fns, dh_fns) if (a != "" or b != ""))
    both_fn_same = sum(1 for a, b in zip(h_fns, dh_fns) if (a != "" and a == b))
    both_fn_diff = sum(1 for a, b in zip(h_fns, dh_fns) if (a != "" and b != "" and a != b))
    geo_only_fn = sum(1 for a, b in zip(h_fns, dh_fns) if (a != "" and b == ""))
    dom_only_fn = sum(1 for a, b in zip(h_fns, dh_fns) if (a == "" and b != ""))

    hover_ms = pd.to_numeric(el["hover_ms"], errors="coerce").fillna(0.0).to_numpy(float)
    dom_hover_ms = pd.to_numeric(el["dom_hover_ms"], errors="coerce").fillna(0.0).to_numpy(float)
    dom_gt_geo = int(np.sum((np.array(h_fns) != "") & (np.array(dh_fns) != "") & (dom_hover_ms > hover_ms)))
    geo_gt_dom = int(np.sum((np.array(h_fns) != "") & (np.array(dh_fns) != "") & (hover_ms > dom_hover_ms)))
    eq_ms = int(np.sum((np.array(h_fns) != "") & (np.array(dh_fns) != "") & (hover_ms == dom_hover_ms)))

    # Check scroll leakage into fn_dist_delta_* directly from feat_elig (already built by build_feature_matrix)
    delta_cols = [c for c in fcols if c.startswith("fn_dist_delta_")]
    any_nonzero_delta = (feat_elig[delta_cols].abs().max(axis=1) > 1e-9).to_numpy()
    stationary = (feat_elig["is_moving"].to_numpy() < 0.5) & (feat_elig["speed_norm"].to_numpy() == 0.0)
    scrolling = feat_elig["abs_scroll_v_norm"].to_numpy() > 0.0
    scroll_only_delta = int(np.sum(any_nonzero_delta & stationary & scrolling))
    stationary_delta = int(np.sum(any_nonzero_delta & stationary))

    with open(os.path.join(ABL_DIR, "feature_groups.json"), "r", encoding="utf-8") as f:
        fg = json.load(f)

    return {
        "eligible_samples": n,
        "hover_id_nonempty_samples": has_geo_id,
        "dom_hover_id_nonempty_samples": has_dom_id,
        "geo_hover_fn_mapped_samples": has_geo_fn,
        "geo_hover_fn_mapped_pct": pct(has_geo_fn, n),
        "dom_hover_fn_mapped_samples": has_dom_fn,
        "dom_hover_fn_mapped_pct": pct(has_dom_fn, n),
        "union_fn_hover_samples": has_union_fn,
        "union_fn_hover_pct": pct(has_union_fn, n),
        "both_mapped_same_fn_samples": both_fn_same,
        "both_mapped_different_fn_samples": both_fn_diff,
        "geo_only_mapped_fn_samples": geo_only_fn,
        "dom_only_mapped_fn_samples": dom_only_fn,
        "when_both_mapped_dom_ms_gt_geo_ms": dom_gt_geo,
        "when_both_mapped_geo_ms_gt_dom_ms": geo_gt_dom,
        "when_both_mapped_equal_ms": eq_ms,
        "fn_dist_delta_nonzero_while_pointer_stationary": stationary_delta,
        "fn_dist_delta_nonzero_while_pointer_stationary_and_scrolling": scroll_only_delta,
        "atomic_groups_counts": {k: v["count"] for k, v in fg["atomic_groups"].items()},
        "ablation_configs_counts": {k: v["n_features"] for k, v in fg["configurations"].items()},
    }


def main() -> None:
    t0 = time.time()
    assert sklearn.__version__ == "1.6.1"
    os.makedirs(OUT_DIR, exist_ok=True)

    ro_dir = os.environ.get("VERIFY_READONLY_DIR", "")
    ta_before = count_files_under(ro_dir) if ro_dir else 0
    abl_before = count_files_under(ABL_DIR)
    dom_man_before = sha256_file(os.path.join(DOM_DIR, "SHA256_MANIFEST.json"))
    ka_man_before = sha256_file(os.path.join(KA_DIR, "SHA256_MANIFEST.json"))

    meta = load_boundary_clean_meta()
    agg_full_ref = pd.read_csv(os.path.join(KA_DIR, "aggregate_full_replay.csv"))
    agg_fixed_ref = pd.read_csv(os.path.join(KA_DIR, "aggregate_fixed_218.csv"))

    # Recover exact Fixed-218 cohort keys from No-Prewarm KA=90s reference
    sim_np_90 = simulate_prewarms(meta["reqs_df"], {}, sessions_df=meta["sessions_df"], keep_alive_ms=90000.0, max_warm=2)
    h90 = sim_np_90["hits"]
    c90 = h90[h90["already_warm"] == 0]
    fixed_218_keys = set(zip(c90["session_id"].astype(str), c90["trial_id"].astype(str)))
    assert len(fixed_218_keys) == 218

    print("[Step 5] Computing per_function_results.csv ...")
    per_fn_df, recon_checks = compute_per_function_results(fixed_218_keys, agg_full_ref, agg_fixed_ref)
    per_fn_df.to_csv(os.path.join(OUT_DIR, "per_function_results.csv"), index=False)

    print("[Step 5] Loading frozen raw candidate streams (no ML training) ...")
    raw_streams = load_all_raw_candidate_streams(meta)

    print("[Step 5] Computing lead_time_analysis.csv & RF vs DOM transitions ...")
    lead_df, trans_df, lead_check = compute_lead_time_analysis(meta, raw_streams)
    lead_df.to_csv(os.path.join(OUT_DIR, "lead_time_analysis.csv"), index=False)
    trans_df.to_csv(os.path.join(OUT_DIR, "lead_time_rf_vs_dom_transitions.csv"), index=False)

    print("[Step 5] Computing empirical feature entanglement statistics ...")
    ent_stats = compute_feature_entanglement_stats(meta)
    with open(os.path.join(OUT_DIR, "feature_entanglement_stats.json"), "w", encoding="utf-8") as f:
        json.dump(ent_stats, f, indent=2)

    # Verify protected directories / manifests untouched
    ta_after = count_files_under(ro_dir) if ro_dir else 0
    abl_after = count_files_under(ABL_DIR)
    dom_man_after = sha256_file(os.path.join(DOM_DIR, "SHA256_MANIFEST.json"))
    ka_man_after = sha256_file(os.path.join(KA_DIR, "SHA256_MANIFEST.json"))
    if ro_dir:
        assert ta_before == ta_after
    assert abl_before == abl_after == 357
    assert dom_man_before == dom_man_after
    assert ka_man_before == ka_man_after

    checks = {
        "python_version": sys.version.split()[0],
        "sklearn_version": sklearn.__version__,
        "per_function_rows": int(len(per_fn_df)),
        "lead_time_rows": int(len(lead_df)),
        "rf_vs_dom_transition_rows": int(len(trans_df)),
        "reconciliation_checks_count": len(recon_checks),
        "reconciliation_all_pass": all(c["status"] == "PASS" for c in recon_checks),
        "max_mean_saved_reconcile_diff_ms": max(c["mean_saved_diff"] for c in recon_checks),
        "lead_issue_timestamp_check": lead_check,
        "protected_ta_delivery_files": ta_after,
        "protected_ablation_sk161_files": abl_after,
        "dom_hover_manifest_sha256_unchanged": True,
        "keep_alive_manifest_sha256_unchanged": True,
        "elapsed_s": round(time.time() - t0, 2),
        "verdict": "PASS",
    }
    with open(os.path.join(OUT_DIR, "validation_checks.json"), "w", encoding="utf-8") as f:
        json.dump(checks, f, indent=2)

    print("[Step 5] Done:", json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
