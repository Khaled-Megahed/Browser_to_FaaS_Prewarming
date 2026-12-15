#!/usr/bin/env python3
"""Stage 1 Step 4: Keep-Alive Sensitivity Evaluation.

Evaluates 8 frozen FaaS prewarming systems across keepAliveMs in {15000, 30000, 60000, 90000}
without retraining models or retuning policy thresholds, under both:
  - View A: Controlled Fixed-Request Cohort (the 218 requests that are cold at KA=90s)
  - View B: Full Trace Replay (each KA setting's own no-prewarm cold denominator)

Strictly read-only with respect to protected reference artifacts and upstream experiments.
bookstore/, and main.tex. All outputs written exclusively inside
the configured keep-alive sensitivity output directory.
"""

from __future__ import annotations

from bisect import bisect_right
import glob
import hashlib
import json
import os
import platform
import sys
import time
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata, wilcoxon
import sklearn

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(EXP_DIR, "..", "..", ".."))
CFG_PATH = os.environ.get("KEEP_ALIVE_CONFIG", os.path.join(REPO_ROOT, "ml", "configs", "keep_alive_config.json"))
with open(CFG_PATH, "r", encoding="utf-8") as _f:
    CFG = json.load(_f)
for _k, _v in list(CFG.get("canonical_paths", {}).items()):
    if isinstance(_v, str) and _v.startswith("../"):
        CFG["canonical_paths"][_k] = os.path.abspath(os.path.join(REPO_ROOT, "ml", _v))

OUT_REMOTE = os.environ.get("PROCESSED_DATA_DIR", CFG["canonical_paths"]["out_remote_dir"])
ML_ROOT = os.environ.get("ML_ROOT", CFG["canonical_paths"]["ml_root"])
ABL_DIR = os.environ.get("ABLATION_OUT_DIR", CFG["canonical_paths"]["ablation_audit_dir"])
OFF_EVAL_DIR = os.environ.get("BASELINE_EXP_DIR", CFG["canonical_paths"]["official_eval_dir"])
DOM_DIR = os.environ.get("DOM_HOVER_EXP_DIR", CFG["canonical_paths"]["dom_hover_dir"])
ABL_SCRIPT_DIR = os.path.join(REPO_ROOT, "ml", "scripts", "ablation")

for _p in (ML_ROOT, ABL_SCRIPT_DIR, ABL_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ml.baselines import (  # noqa: E402
    extract_page_entries,
    fit_asip_page_probs,
    fit_markov_transitions,
    predict_asip_prewarms,
    predict_markov_prewarms,
)
from ml.config import DEFAULT_MAX_WARM  # noqa: E402
from ml.simulator import apply_slot_constraints, simulate_prewarms  # noqa: E402
from run_ablation_sk161 import (  # noqa: E402
    HORIZON_MS_EXPECTED,
    holm_bonferroni,
    load_boundary_clean_dataset,
)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_files_under(path: str) -> int:
    total = 0
    for _, _, fns in os.walk(path):
        total += len(fns)
    return total


def pct(a: float, b: float) -> float:
    return round(100.0 * a / b, 1) if b else 0.0


def q_lin(vals: List[float] | np.ndarray, q: float) -> float:
    arr = np.sort(np.asarray(vals, dtype=float))
    return round(float(np.quantile(arr, q)), 1) if len(arr) else 0.0


def compute_rank_biserial_and_dz(diff: np.ndarray) -> Tuple[float, float]:
    sd = float(np.std(diff, ddof=1))
    d_z = float(np.mean(diff) / sd) if sd > 0 else 0.0
    nz = diff[diff != 0.0]
    if len(nz) == 0:
        return 0.0, d_z
    ranks = rankdata(np.abs(nz))
    w_plus = float(np.sum(ranks[nz > 0]))
    w_minus = float(np.sum(ranks[nz < 0]))
    w_tot = w_plus + w_minus
    r_rb = (w_plus - w_minus) / w_tot if w_tot > 0 else 0.0
    return float(r_rb), float(d_z)


def load_frozen_checkpoint_candidates(subset: str, key: str) -> Dict[str, List[Tuple[float, str, float]]]:
    pws: Dict[str, List[Tuple[float, str, float]]] = {}
    for jf in sorted(glob.glob(os.path.join(ABL_DIR, "checkpoints", subset, "fold_*.json"))):
        with open(jf, "r", encoding="utf-8") as f:
            rec = json.load(f)
        for sid, lst in rec[key].items():
            pws[str(sid)] = [tuple(x) for x in lst]
    return pws


def load_frozen_dom_hover_candidates(all_sids: List[str]) -> Dict[str, List[Tuple[float, str, float]]]:
    pws: Dict[str, List[Tuple[float, str, float]]] = {sid: [] for sid in all_sids}
    for cf in sorted(glob.glob(os.path.join(DOM_DIR, "decision_traces", "fold_*_candidates.csv"))):
        df = pd.read_csv(cf)
        for sid, g in df.groupby("session_id", sort=False):
            pws[str(sid)] = list(
                zip(
                    pd.to_numeric(g["t_ms"]).to_numpy(float),
                    g["fn"].astype(str).to_numpy(),
                    pd.to_numeric(g["dom_hover_ms"]).to_numpy(float),
                )
            )
    return pws


def build_session_request_records_ka(clean_reqs: pd.DataFrame, keep_alive_ms: float) -> Dict[str, List[Dict]]:
    reqs_by_sid: Dict[str, List[Dict]] = {}
    for sid, g in clean_reqs.groupby("session_id", sort=False):
        sid_s = str(sid)
        gs = g.sort_values("request_t_ms", kind="mergesort").reset_index(drop=True)
        recs = []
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
                    "session_id": sid_s,
                    "participant_code": str(row["participant_code"]),
                    "trial_id": str(row["trial_id"]),
                    "request_t_ms": ct,
                    "fn": cfn,
                    "cold_start_ms": float(row["cold_start_ms"]),
                    "already_warm": already_warm,
                    "is_cold": 1 - already_warm,
                    "is_zero_motion_click": int(row["is_zero_motion_click"]),
                }
            )
        reqs_by_sid[sid_s] = recs
    return reqs_by_sid


def trace_slot_admission_detailed(
    cands_sorted: List[Tuple[float, str, float]],
    reqs_simple: List[Tuple[float, str]],
    keep_alive_ms: float,
    max_warm: int = DEFAULT_MAX_WARM,
) -> Tuple[List[Tuple[float, str, float]], List[int], Dict[str, int]]:
    pw_slots: Dict[str, float] = {}
    real_warm: Dict[str, float] = {}
    accepted: List[Tuple[float, str, float]] = []
    flags: List[int] = []
    ri, n = 0, len(reqs_simple)
    counts = {
        "raw": 0,
        "accepted": 0,
        "sup_pw": 0,
        "sup_real": 0,
        "sup_cap": 0,
    }
    for t_ms, fn, score in cands_sorted:
        counts["raw"] += 1
        while ri < n and reqs_simple[ri][0] <= t_ms:
            rt, rfn = reqs_simple[ri]
            real_warm[rfn] = rt + keep_alive_ms
            pw_slots.pop(rfn, None)
            ri += 1
        for k in [k for k, e in pw_slots.items() if e <= t_ms]:
            del pw_slots[k]
        for k in [k for k, e in real_warm.items() if e <= t_ms]:
            del real_warm[k]
        if fn in pw_slots:
            counts["sup_pw"] += 1
            flags.append(0)
        elif fn in real_warm:
            counts["sup_real"] += 1
            flags.append(0)
        elif len(pw_slots) >= max_warm:
            counts["sup_cap"] += 1
            flags.append(0)
        else:
            pw_slots[fn] = t_ms + keep_alive_ms
            accepted.append((t_ms, fn, score))
            counts["accepted"] += 1
            flags.append(1)
    assert counts["accepted"] + counts["sup_pw"] + counts["sup_real"] + counts["sup_cap"] == counts["raw"]
    return accepted, flags, counts


def evaluate_strict_5s_and_slots(
    pws_by_sid: Dict[str, List[Tuple[float, str, float]]],
    sim_res: Dict,
    reqs_df: pd.DataFrame,
    end_t_map: Dict[str, float],
    keep_alive_ms: float,
    fixed_218_keys: Set[Tuple[str, str]],
    enforce_slots: bool = True,
) -> Dict:
    reqs_by_sid = build_session_request_records_ka(reqs_df, keep_alive_ms=keep_alive_ms)
    slot_totals = {"raw": 0, "accepted": 0, "sup_pw": 0, "sup_real": 0, "sup_cap": 0}
    full_req_rows = []
    acc_eval_5s = acc_cens_5s = 0
    acc_next_5s_all = acc_next_5s_cold = acc_next_5s_ready_cold = 0

    for sid, s_reqs in reqs_by_sid.items():
        p_code = s_reqs[0]["participant_code"]
        s_dur = end_t_map[sid]
        req_times = [r["request_t_ms"] for r in s_reqs]
        reqs_simple = [(r["request_t_ms"], r["fn"]) for r in s_reqs]
        raw_list = sorted(pws_by_sid.get(sid, []), key=lambda x: x[0])

        if enforce_slots:
            orig_acc = apply_slot_constraints(raw_list, reqs_simple, keep_alive_ms, DEFAULT_MAX_WARM)
            diag_acc, acc_flags, c_s = trace_slot_admission_detailed(raw_list, reqs_simple, keep_alive_ms, DEFAULT_MAX_WARM)
            assert orig_acc == diag_acc, f"Slot mismatch on {sid} KA={keep_alive_ms}"
            for k in slot_totals:
                slot_totals[k] += c_s[k]
        else:
            acc_flags = [1] * len(raw_list)
            slot_totals["accepted"] += len(raw_list)

        elig_by_req: Dict[int, List[Tuple[int, int]]] = {}
        for (t_pred, pred_fn, _), slot_acc in zip(raw_list, acc_flags):
            nxt_idx = bisect_right(req_times, t_pred)
            if nxt_idx >= len(s_reqs):
                is_eval = int((t_pred + HORIZON_MS_EXPECTED) <= s_dur)
                if slot_acc == 1:
                    acc_eval_5s += is_eval
                    acc_cens_5s += (1 - is_eval)
                continue
            if slot_acc == 1:
                acc_eval_5s += 1
            nxt = s_reqs[nxt_idx]
            dt = nxt["request_t_ms"] - t_pred
            within_5s = int(0.0 < dt <= HORIZON_MS_EXPECTED)
            matches_next = int(pred_fn == nxt["fn"])
            strict_ok = int(within_5s == 1 and matches_next == 1)
            raw_ready = int(strict_ok == 1 and max(0.0, dt) >= nxt["cold_start_ms"])
            if slot_acc == 1 and strict_ok == 1:
                acc_next_5s_all += 1
                if nxt["is_cold"] == 1:
                    acc_next_5s_cold += 1
                    if raw_ready == 1:
                        acc_next_5s_ready_cold += 1
            if strict_ok == 1:
                elig_by_req.setdefault(nxt_idx, []).append((raw_ready, slot_acc))

        for r_rec in s_reqs:
            if r_rec["is_cold"] != 1:
                continue
            elig_list = elig_by_req.get(r_rec["req_idx"], [])
            full_req_rows.append(
                {
                    "participant_code": p_code,
                    "session_id": sid,
                    "trial_id": r_rec["trial_id"],
                    "in_fixed_218": int((sid, r_rec["trial_id"]) in fixed_218_keys),
                    "has_raw_elig": int(len(elig_list) > 0),
                    "has_raw_ready": int(any(rr == 1 for rr, _ in elig_list)),
                    "has_acc_elig": int(any(sa == 1 for _, sa in elig_list)),
                    "has_acc_ready": int(any(rr == 1 and sa == 1 for rr, sa in elig_list)),
                }
            )

    cov_df = pd.DataFrame(full_req_rows)
    cov_fixed = cov_df[cov_df["in_fixed_218"] == 1]
    return {
        "slot_totals": slot_totals,
        "acc_eval_5s": acc_eval_5s,
        "acc_cens_5s": acc_cens_5s,
        "acc_next_5s_all": acc_next_5s_all,
        "acc_next_5s_cold": acc_next_5s_cold,
        "acc_next_5s_ready_cold": acc_next_5s_ready_cold,
        "cov_full": cov_df,
        "cov_fixed": cov_fixed,
    }


def compute_view_metrics(
    method: str,
    ka_s: int,
    view: str,
    sim_res: Dict,
    s5_pack: Dict,
    has_raw_cands: bool,
    participants: List[str],
) -> Tuple[Dict, pd.DataFrame]:
    hits_df = sim_res["hits"]
    issues_df = sim_res["issues"]
    cold_all = hits_df[hits_df["already_warm"] == 0].copy()

    if view == "fixed_218_cohort":
        cov_sub = s5_pack["cov_fixed"]
        keep_keys = set(zip(cov_sub["session_id"], cov_sub["trial_id"]))
        cold_mask = [((sid, tid) in keep_keys) for sid, tid in zip(cold_all["session_id"], cold_all["trial_id"])]
        cold_df = cold_all[cold_mask].copy()
        assert len(cold_df) == 218 and len(cov_sub) == 218
    else:
        cov_sub = s5_pack["cov_full"]
        cold_df = cold_all.copy()

    n_total_reqs = int(len(hits_df))
    n_cold = int(len(cold_df))
    n_warm = int(len(hits_df) - len(cold_all)) if view == "full_replay" else np.nan

    full_h = int((cold_df["hit_type"] == "full").sum())
    part_h = int((cold_df["hit_type"] == "partial").sum())
    miss_n = int((cold_df["hit_type"] == "miss").sum())
    assert full_h + part_h + miss_n == n_cold

    hit_rows = cold_df[cold_df["hit_type"].isin(["full", "partial"])]
    le5 = hit_rows[hit_rows["lead_ms"] <= 5000.0]
    gt5 = hit_rows[hit_rows["lead_ms"] > 5000.0]
    le5_full = int((le5["hit_type"] == "full").sum())
    le5_part = int((le5["hit_type"] == "partial").sum())
    gt5_full = int((gt5["hit_type"] == "full").sum())
    gt5_part = int((gt5["hit_type"] == "partial").sum())
    assert len(le5) + len(gt5) == full_h + part_h

    slots = s5_pack["slot_totals"]
    itot = int(len(issues_df))
    ihit = int((issues_df["hit"] == 1).sum()) if itot else 0
    iwst = int((issues_df["wasted"] == 1).sum()) if itot else 0
    w_mbs = round(float(issues_df["wasted_mb_s"].sum()), 1) if itot else 0.0
    t_mbs = round(float(issues_df["total_prewarm_mb_s"].sum()), 1) if itot else 0.0
    c_mbs = round(float(issues_df.loc[issues_df["hit"] == 1, "total_prewarm_mb_s"].sum()), 1) if itot else 0.0
    assert abs((w_mbs + c_mbs) - t_mbs) <= 0.3

    raw_cov_n = int(cov_sub["has_raw_elig"].sum())
    acc_cov_n = int(cov_sub["has_acc_elig"].sum())
    acc_rdy_n = int(cov_sub["has_acc_ready"].sum())

    tot_saved = round(float(cold_df["saved_ms"].sum()), 1)
    mean_saved = round(tot_saved / n_cold, 1) if n_cold else 0.0
    p95_lat = q_lin(cold_df["policy_latency_ms"].to_numpy(float), 0.95)
    r_p95 = q_lin(cold_df["reactive_latency_ms"].to_numpy(float), 0.95)
    p95_saved_req = q_lin(cold_df["saved_ms"].to_numpy(float), 0.95)
    med_lead = round(float(hit_rows["lead_ms"].median()), 1) if len(hit_rows) else np.nan

    sup_tot = int(slots["sup_pw"] + slots["sup_real"] + slots["sup_cap"]) if has_raw_cands else np.nan

    # Per-participant breakdown
    p_rows = []
    for p_code in participants:
        pc_cold = cold_df[cold_df["participant_code"] == p_code]
        pc_cov = cov_sub[cov_sub["participant_code"] == p_code]
        pc_iss = issues_df[issues_df["participant_code"] == p_code] if itot else pd.DataFrame()
        pn_c = int(len(pc_cold))
        pf = int((pc_cold["hit_type"] == "full").sum())
        pp = int((pc_cold["hit_type"] == "partial").sum())
        pm = int((pc_cold["hit_type"] == "miss").sum())
        assert pf + pp + pm == pn_c
        ph_rows = pc_cold[pc_cold["hit_type"].isin(["full", "partial"])]
        ple5 = int((ph_rows["lead_ms"] <= 5000.0).sum())
        pgt5 = int((ph_rows["lead_ms"] > 5000.0).sum())
        pit = int(len(pc_iss))
        pih = int((pc_iss["hit"] == 1).sum()) if pit else 0
        piw = int((pc_iss["wasted"] == 1).sum()) if pit else 0
        pwm = round(float(pc_iss["wasted_mb_s"].sum()), 1) if pit else 0.0
        ptm = round(float(pc_iss["total_prewarm_mb_s"].sum()), 1) if pit else 0.0
        p_acc_cov = int(pc_cov["has_acc_elig"].sum()) if len(pc_cov) else 0
        p_acc_rdy = int(pc_cov["has_acc_ready"].sum()) if len(pc_cov) else 0

        p_rows.append(
            {
                "view": view,
                "keep_alive_s": ka_s,
                "method": method,
                "participant_code": p_code,
                "cold_requests": pn_c,
                "full_hits": pf,
                "partial_hits": pp,
                "misses": pm,
                "hits_total": pf + pp,
                "same_fn_le_5s_hits": ple5,
                "retention_gt_5s_hits": pgt5,
                "cold_recall_pct": pct(pf + pp, pn_c),
                "strict_5s_acc_cov_n": p_acc_cov,
                "strict_5s_acc_cov_pct": pct(p_acc_cov, pn_c),
                "strict_5s_acc_ready_n": p_acc_rdy,
                "strict_5s_acc_ready_pct": pct(p_acc_rdy, pn_c),
                "issues_total": pit,
                "issues_hit": pih,
                "issues_wasted": piw,
                "precision_pct": pct(pih, pit),
                "mean_saved_ms": round(float(pc_cold["saved_ms"].mean()), 2) if pn_c else 0.0,
                "p95_latency_ms": q_lin(pc_cold["policy_latency_ms"].to_numpy(float), 0.95) if pn_c else 0.0,
                "p95_saved_ms": q_lin(pc_cold["saved_ms"].to_numpy(float), 0.95) if pn_c else 0.0,
                "wasted_mb_s": pwm,
                "total_prewarm_mb_s": ptm,
            }
        )
    p_df = pd.DataFrame(p_rows)

    agg_row = {
        "view": view,
        "keep_alive_s": ka_s,
        "method": method,
        "total_requests": n_total_reqs,
        "no_prewarm_warm_requests": n_warm,
        "cold_requests": n_cold,
        "raw_candidates_total": int(slots["raw"]) if has_raw_cands else np.nan,
        "accepted_prewarms": itot,
        "suppressed_total": sup_tot,
        "suppressed_already_prewarmed": int(slots["sup_pw"]) if has_raw_cands else np.nan,
        "suppressed_already_real_warm": int(slots["sup_real"]) if has_raw_cands else np.nan,
        "suppressed_max_warm_cap": int(slots["sup_cap"]) if has_raw_cands else np.nan,
        "hits_full": full_h,
        "hits_partial": part_h,
        "hits_total": full_h + part_h,
        "misses": miss_n,
        "wasted_prewarms": iwst,
        "op_recall_pct": pct(full_h + part_h, n_cold),
        "op_precision_pct": pct(ihit, itot),
        "strict_5s_raw_cov_pct": pct(raw_cov_n, n_cold) if has_raw_cands else np.nan,
        "strict_5s_acc_cov_n": acc_cov_n,
        "strict_5s_acc_cov_pct": pct(acc_cov_n, n_cold),
        "strict_5s_acc_ready_n": acc_rdy_n,
        "strict_5s_acc_ready_pct": pct(acc_rdy_n, n_cold),
        "strict_5s_acc_next_cold_prec_pct": pct(s5_pack["acc_next_5s_cold"], s5_pack["acc_eval_5s"]) if view == "full_replay" else np.nan,
        "same_fn_le_5s_hits": int(len(le5)),
        "same_fn_le_5s_full": le5_full,
        "same_fn_le_5s_partial": le5_part,
        "retention_gt_5s_hits": int(len(gt5)),
        "retention_gt_5s_full": gt5_full,
        "retention_gt_5s_partial": gt5_part,
        "pct_hits_from_retention_gt_5s": pct(len(gt5), full_h + part_h),
        "median_hit_lead_ms": med_lead,
        "mean_saved_per_cold_ms": mean_saved,
        "p95_latency_ms": p95_lat,
        "reactive_p95_ms": r_p95,
        "tail_p95_reduction_ms": round(r_p95 - p95_lat, 1),
        "p95_request_saved_ms": p95_saved_req,
        "wasted_mb_s": w_mbs,
        "consumed_mb_s": c_mbs,
        "total_prewarm_mb_s": t_mbs,
        "pmean_saved_ms": round(float(p_df["mean_saved_ms"].mean()), 2),
        "psd_saved_ms": round(float(p_df["mean_saved_ms"].std(ddof=1)), 2),
        "pmean_recall_pct": round(float(p_df["cold_recall_pct"].mean()), 2),
        "psd_recall_pct": round(float(p_df["cold_recall_pct"].std(ddof=1)), 2),
    }
    return agg_row, p_df


def add_deltas_vs_90s(agg_df: pd.DataFrame) -> pd.DataFrame:
    df = agg_df.copy()
    ref90 = df[df["keep_alive_s"] == 90].set_index("method")
    for col in [
        "op_recall_pct",
        "op_precision_pct",
        "wasted_prewarms",
        "strict_5s_acc_cov_pct",
        "mean_saved_per_cold_ms",
        "p95_latency_ms",
        "total_prewarm_mb_s",
    ]:
        df[f"delta_vs_90s_{col}"] = [
            round(float(val - ref90.loc[m, col]), 2) if pd.notna(val) else np.nan
            for val, m in zip(df[col], df["method"])
        ]
    return df


def main() -> None:
    t0 = time.time()
    assert sklearn.__version__ == "1.6.1", f"Expected sklearn==1.6.1, got {sklearn.__version__}"

    ro_dir = os.environ.get("VERIFY_READONLY_DIR", "")
    ta_before = count_files_under(ro_dir) if ro_dir else 0
    abl_before = count_files_under(ABL_DIR)
    dom_manifest_before = sha256_file(os.path.join(DOM_DIR, "SHA256_MANIFEST.json"))

    per_run_dir = os.path.join(EXP_DIR, "per_run_outputs")
    os.makedirs(per_run_dir, exist_ok=True)

    # 1. Load canonical boundary-clean dataset
    data = load_boundary_clean_dataset()
    df = data["df"]
    reqs_df = data["reqs_df"]
    sessions_df = data["sessions_df"]
    end_t_map = data["end_t_map"]
    participants = sorted(df["participant_code"].astype(str).unique().tolist())
    all_sids = sorted(reqs_df["session_id"].astype(str).unique().tolist())
    assert len(participants) == 22 and len(reqs_df) == 691

    ev_raw = pd.read_csv(os.path.join(OUT_REMOTE, "events.csv"))
    ev_raw["_sid"] = ev_raw["session_id"].astype(str)
    ev_raw["_t"] = pd.to_numeric(ev_raw["t_ms"], errors="coerce")
    events_clean = ev_raw[ev_raw["_t"] <= ev_raw["_sid"].map(end_t_map)].drop(columns=["_sid", "_t"]).reset_index(drop=True)

    # 2. Compute Fixed-218 Cohort from No-Prewarm KA=90s reference
    sim_np_90 = simulate_prewarms(reqs_df, {}, sessions_df=sessions_df, keep_alive_ms=90000.0, max_warm=2)
    h90 = sim_np_90["hits"]
    c90 = h90[h90["already_warm"] == 0]
    fixed_218_keys = set(zip(c90["session_id"].astype(str), c90["trial_id"].astype(str)))
    assert len(fixed_218_keys) == 218

    # 3. Load frozen candidates for ML, DOM-Hover, Markov, and ASIP
    off_fp = pd.read_csv(os.path.join(OFF_EVAL_DIR, "nested_fold_hyperparams.csv"))
    page_entries = extract_page_entries(events_clean, df)
    mk_pws, as_pws = {}, {}
    for _, r in off_fp.iterrows():
        p_test = str(r["participant"])
        tr_reqs = reqs_df[reqs_df["participant_code"].astype(str) != p_test]
        te_reqs = reqs_df[reqs_df["participant_code"].astype(str) == p_test]
        te_sids = te_reqs["session_id"].astype(str).unique().tolist()
        mk_pws.update(predict_markov_prewarms(te_reqs, fit_markov_transitions(tr_reqs), float(r["markov_th"])))
        as_pws.update(predict_asip_prewarms(te_sids, page_entries, fit_asip_page_probs(tr_reqs, page_entries), float(r["asip_th"])))

    frozen_streams = {
        "Full_99_RF": load_frozen_checkpoint_candidates("Full_99", "pws_selected"),
        "NoKinematics_RF": load_frozen_checkpoint_candidates("NoKinematics", "pws_selected"),
        "ContextOnly_SelectedML": load_frozen_checkpoint_candidates("ContextOnly", "pws_selected"),
        "ContextOnly_RF_Only": load_frozen_checkpoint_candidates("ContextOnly", "pws_rf"),
        "DOM_Hover_Only": load_frozen_dom_hover_candidates(all_sids),
        "Markov_Nested": mk_pws,
        "ASIP_Nested": as_pws,
    }

    # Verify same candidate counts across runs before starting
    fixed_cand_counts = {k: sum(len(v) for v in d.values()) for k, d in frozen_streams.items()}
    print("[Frozen Candidate Counts]", fixed_cand_counts)

    # 4. Run full sensitivity sweep across KA in {15, 30, 60, 90}s
    agg_full_rows, agg_fixed_rows = [], []
    p_full_dfs, p_fixed_dfs = [], []
    no_prewarm_summary = []

    for ka_ms in CFG["protocol"]["keep_alive_grid_ms"]:
        ka_s = int(ka_ms // 1000)
        sim_np = simulate_prewarms(reqs_df, {}, sessions_df=sessions_df, keep_alive_ms=float(ka_ms), max_warm=2)
        np_s = sim_np["summary"]
        np_cold_keys = set(zip(sim_np["hits"].loc[sim_np["hits"]["already_warm"] == 0, "session_id"], sim_np["hits"].loc[sim_np["hits"]["already_warm"] == 0, "trial_id"]))
        assert fixed_218_keys.issubset(np_cold_keys), f"Fixed 218 subset violation at KA={ka_s}s"
        no_prewarm_summary.append(
            {
                "keep_alive_s": ka_s,
                "total_requests": np_s["total_requests"],
                "no_prewarm_warm_requests": np_s["already_warm_requests"],
                "no_prewarm_cold_requests": np_s["cold_requests"],
                "reactive_median_ms": np_s["reactive_median_ms"],
                "reactive_p95_ms": np_s["reactive_p95_ms"],
            }
        )

        # Load native Rule Baseline for this KA (boundary-clean truncated)
        r_iss_raw = pd.read_csv(os.path.join(EXP_DIR, "rule_native_ka", f"rule_issues_{ka_s}s.csv"))
        r_iss_clean = r_iss_raw[pd.to_numeric(r_iss_raw["t_ms"]) <= r_iss_raw["session_id"].astype(str).map(end_t_map)]
        r_pws = {sid: [] for sid in all_sids}
        for sid, g in r_iss_clean.groupby("session_id"):
            r_pws[str(sid)] = list(zip(pd.to_numeric(g["t_ms"]).to_numpy(float), g["fn"].astype(str).to_numpy(), pd.to_numeric(g["score"]).fillna(0.5).to_numpy(float)))

        method_specs = [(m, frozen_streams[m], True, True) for m in [
            "Full_99_RF", "NoKinematics_RF", "ContextOnly_SelectedML",
            "ContextOnly_RF_Only", "DOM_Hover_Only", "Markov_Nested", "ASIP_Nested",
        ]] + [("Rule_Baseline", r_pws, False, False)]

        for method, pws_dict, enforce_slots, has_raw in method_specs:
            sim_res = simulate_prewarms(
                reqs_df,
                pws_dict,
                sessions_df=sessions_df,
                keep_alive_ms=float(ka_ms),
                cold_scale=1.0,
                rtt_ms=0.0,
                enforce_slots=enforce_slots,
                max_warm=2,
            )
            sim_res["hits"].to_csv(os.path.join(per_run_dir, f"{method}_ka{ka_s}s_hits.csv"), index=False)
            sim_res["issues"].to_csv(os.path.join(per_run_dir, f"{method}_ka{ka_s}s_issues.csv"), index=False)

            s5_pack = evaluate_strict_5s_and_slots(
                pws_dict,
                sim_res,
                reqs_df,
                end_t_map,
                keep_alive_ms=float(ka_ms),
                fixed_218_keys=fixed_218_keys,
                enforce_slots=enforce_slots,
            )

            a_full, pf = compute_view_metrics(method, ka_s, "full_replay", sim_res, s5_pack, has_raw, participants)
            a_fix, px = compute_view_metrics(method, ka_s, "fixed_218_cohort", sim_res, s5_pack, has_raw, participants)
            agg_full_rows.append(a_full)
            agg_fixed_rows.append(a_fix)
            p_full_dfs.append(pf)
            p_fixed_dfs.append(px)

    pd.DataFrame(no_prewarm_summary).to_csv(os.path.join(EXP_DIR, "no_prewarm_reference.csv"), index=False)
    agg_full_df = add_deltas_vs_90s(pd.DataFrame(agg_full_rows))
    agg_fixed_df = add_deltas_vs_90s(pd.DataFrame(agg_fixed_rows))
    p_full_df = pd.concat(p_full_dfs, ignore_index=True)
    p_fixed_df = pd.concat(p_fixed_dfs, ignore_index=True)

    # 5. Mandatory 90-Second Parity Gate against Frozen References
    abl_agg = pd.read_csv(os.path.join(ABL_DIR, "aggregate_metrics.csv"))
    dom_agg = pd.read_csv(os.path.join(DOM_DIR, "aggregate_comparison.csv"))
    off_cmp = pd.read_csv(os.path.join(OFF_EVAL_DIR, "nested_lopo_comparison.csv"))

    parity_specs = [
        ("Full_99_RF", abl_agg[(abl_agg["subset"] == "Full_99") & (abl_agg["variant"] == "SelectedML")].iloc[0],
         {"recall": "op90_overall_recall_pct", "prec": "op90_precision_pct", "wasted": "op90_issues_wasted", "saved": "op90_mean_saved_per_cold_ms", "p95": "op90_p95_latency_ms", "s5cov": "s5_cold_reqs_accepted_5s_coverage_pct"}),
        ("NoKinematics_RF", abl_agg[(abl_agg["subset"] == "NoKinematics") & (abl_agg["variant"] == "SelectedML")].iloc[0],
         {"recall": "op90_overall_recall_pct", "prec": "op90_precision_pct", "wasted": "op90_issues_wasted", "saved": "op90_mean_saved_per_cold_ms", "p95": "op90_p95_latency_ms", "s5cov": "s5_cold_reqs_accepted_5s_coverage_pct"}),
        ("ContextOnly_SelectedML", abl_agg[(abl_agg["subset"] == "ContextOnly") & (abl_agg["variant"] == "SelectedML")].iloc[0],
         {"recall": "op90_overall_recall_pct", "prec": "op90_precision_pct", "wasted": "op90_issues_wasted", "saved": "op90_mean_saved_per_cold_ms", "p95": "op90_p95_latency_ms", "s5cov": "s5_cold_reqs_accepted_5s_coverage_pct"}),
        ("ContextOnly_RF_Only", abl_agg[(abl_agg["subset"] == "ContextOnly") & (abl_agg["variant"] == "RF_Only")].iloc[0],
         {"recall": "op90_overall_recall_pct", "prec": "op90_precision_pct", "wasted": "op90_issues_wasted", "saved": "op90_mean_saved_per_cold_ms", "p95": "op90_p95_latency_ms", "s5cov": "s5_cold_reqs_accepted_5s_coverage_pct"}),
        ("DOM_Hover_Only", dom_agg[dom_agg["method"] == "DOM_Hover_Only"].iloc[0],
         {"recall": "op_90s_recall_pct", "prec": "op_90s_precision_pct", "wasted": "wasted_prewarms", "saved": "mean_saved_per_cold_ms", "p95": "p95_latency_ms", "s5cov": "strict_5s_acc_cov_pct"}),
        ("Rule_Baseline", off_cmp[off_cmp["method"] == "Rule Baseline"].iloc[0],
         {"recall": "overall_recall_pct", "prec": "precision_pct", "wasted": "issues_wasted", "saved": "mean_saved_per_cold_ms", "p95": "p95_latency_ms", "s5cov": None}),
        ("Markov_Nested", off_cmp[off_cmp["method"] == "Server-Side Markov (Nested)"].iloc[0],
         {"recall": "overall_recall_pct", "prec": "precision_pct", "wasted": "issues_wasted", "saved": "mean_saved_per_cold_ms", "p95": "p95_latency_ms", "s5cov": None}),
        ("ASIP_Nested", off_cmp[off_cmp["method"] == "Page-Level ASIP (Nested)"].iloc[0],
         {"recall": "overall_recall_pct", "prec": "precision_pct", "wasted": "issues_wasted", "saved": "mean_saved_per_cold_ms", "p95": "p95_latency_ms", "s5cov": None}),
    ]

    parity_rows = []
    parity_all_ok = True
    f90 = agg_full_df[agg_full_df["keep_alive_s"] == 90].set_index("method")
    for m_name, ref_r, cmap in parity_specs:
        got_r = f90.loc[m_name]
        for k_name, got_col in [("recall", "op_recall_pct"), ("prec", "op_precision_pct"), ("wasted", "wasted_prewarms"), ("saved", "mean_saved_per_cold_ms"), ("p95", "p95_latency_ms"), ("s5cov", "strict_5s_acc_cov_pct")]:
            if cmap[k_name] is None:
                continue
            rv, gv = float(ref_r[cmap[k_name]]), float(got_r[got_col])
            delta = gv - rv
            ok = abs(delta) <= 0.1 + 1e-9
            if not ok:
                parity_all_ok = False
            parity_rows.append({"method": m_name, "metric": k_name, "ref_90s": rv, "got_90s": gv, "delta": round(delta, 4), "status": "PASS" if ok else "FAIL"})
    parity_df = pd.DataFrame(parity_rows)
    parity_df.to_csv(os.path.join(EXP_DIR, "parity_90s_check.csv"), index=False)
    assert parity_all_ok, "90s Parity Gate FAILED!"

    # Save aggregate & per-participant tables
    agg_full_df.to_csv(os.path.join(EXP_DIR, "aggregate_full_replay.csv"), index=False)
    agg_fixed_df.to_csv(os.path.join(EXP_DIR, "aggregate_fixed_218.csv"), index=False)
    p_full_df.to_csv(os.path.join(EXP_DIR, "per_participant_full_replay.csv"), index=False)
    p_fixed_df.to_csv(os.path.join(EXP_DIR, "per_participant_fixed_218.csv"), index=False)

    # 6. Paired Participant-Level Statistical Comparisons (N=22, 5,000-Resample Bootstrap)
    rng = np.random.default_rng(CFG["statistical_design"]["bootstrap_seed"])
    principal_b = [
        ("Principal_m4", "Full_99_RF", "DOM_Hover_Only"),
        ("Principal_m4", "Full_99_RF", "NoKinematics_RF"),
        ("Principal_m4", "Full_99_RF", "Markov_Nested"),
        ("Principal_m4", "Full_99_RF", "Rule_Baseline"),
    ]
    secondary_b = [
        ("Secondary_m3", "Full_99_RF", "ContextOnly_SelectedML"),
        ("Secondary_m3", "Full_99_RF", "ContextOnly_RF_Only"),
        ("Secondary_m3", "Full_99_RF", "ASIP_Nested"),
    ]
    endpoints = [
        ("mean_saved_ms", "ms", "higher_better"),
        ("cold_recall_pct", "pp", "higher_better"),
        ("precision_pct", "pp", "higher_better"),
        ("issues_wasted", "count", "lower_better"),
        ("strict_5s_acc_cov_pct", "pp", "higher_better"),
        ("total_prewarm_mb_s", "MB*s", "lower_better"),
    ]

    between_rows = []
    for view_name, p_src in [("full_replay", p_full_df), ("fixed_218_cohort", p_fixed_df)]:
        for ka_ms in CFG["protocol"]["keep_alive_grid_ms"]:
            ka_s = int(ka_ms // 1000)
            vka = p_src[p_src["keep_alive_s"] == ka_s]
            for fam_name, comps in [("Principal_m4", principal_b), ("Secondary_m3", secondary_b)]:
                m_comp = len(comps)
                for mcol, unit, direction in endpoints:
                    fam_tmp, raw_ps = [], []
                    for _, ma, mb in comps:
                        sa = vka[vka["method"] == ma].set_index("participant_code")[mcol]
                        sb = vka[vka["method"] == mb].set_index("participant_code")[mcol]
                        diff = (sa.loc[participants] - sb.loc[participants]).to_numpy(float)
                        p2 = 1.0 if np.all(diff == 0.0) else float(wilcoxon(diff, alternative="two-sided")[1])
                        boots = [rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(5000)]
                        ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
                        r_rb, d_z = compute_rank_biserial_and_dz(diff)
                        na = int((diff > 0).sum()) if direction == "higher_better" else int((diff < 0).sum())
                        nb = int((diff < 0).sum()) if direction == "higher_better" else int((diff > 0).sum())
                        nt = int((diff == 0).sum())
                        raw_ps.append(p2)
                        fam_tmp.append(
                            {
                                "view": view_name,
                                "keep_alive_s": ka_s,
                                "family": fam_name,
                                "comparison": f"{ma} minus {mb}",
                                "method_A": ma,
                                "method_B": mb,
                                "metric": mcol,
                                "unit": unit,
                                "direction": direction,
                                "n_participants": 22,
                                "A_better_count": na,
                                "tied_count": nt,
                                "B_better_count": nb,
                                "mean_diff_A_minus_B": round(float(diff.mean()), 4),
                                "sd_diff": round(float(diff.std(ddof=1)), 4),
                                "median_diff_A_minus_B": round(float(np.median(diff)), 4),
                                "ci95_lo": round(float(ci_lo), 4),
                                "ci95_hi": round(float(ci_hi), 4),
                                "rank_biserial_r": round(r_rb, 4),
                                "cohens_dz": round(d_z, 4),
                                "wilcoxon_2sided_p": round(p2, 6),
                                "m_comparisons": m_comp,
                                "bonferroni_p": round(min(1.0, p2 * m_comp), 6),
                            }
                        )
                    holm_ps = holm_bonferroni(raw_ps)
                    for row, hp in zip(fam_tmp, holm_ps):
                        row["holm_bonferroni_p"] = round(float(hp), 6)
                        row["sig_raw_0_05"] = bool(row["wilcoxon_2sided_p"] < 0.05)
                        row["sig_holm_0_05"] = bool(row["holm_bonferroni_p"] < 0.05)
                        row["sig_bonferroni_0_05"] = bool(row["bonferroni_p"] < 0.05)
                        between_rows.append(row)

    between_df = pd.DataFrame(between_rows)
    between_df.to_csv(os.path.join(EXP_DIR, "statistical_comparisons_between_methods.csv"), index=False)

    # Within-method contrasts across keep-alive settings (15s, 30s, 60s vs 90s; m=3)
    within_rows = []
    within_endpoints = [
        ("mean_saved_ms", "ms", "higher_better"),
        ("cold_recall_pct", "pp", "higher_better"),
        ("issues_wasted", "count", "lower_better"),
        ("total_prewarm_mb_s", "MB*s", "lower_better"),
        ("strict_5s_acc_cov_pct", "pp", "higher_better"),
    ]
    for view_name, p_src in [("full_replay", p_full_df), ("fixed_218_cohort", p_fixed_df)]:
        for method in CFG["methods"]:
            pm = p_src[p_src["method"] == method]
            for mcol, unit, direction in within_endpoints:
                tmp_rows, raw_ps = [], []
                sb90 = pm[pm["keep_alive_s"] == 90].set_index("participant_code")[mcol]
                for ka_s in [15, 30, 60]:
                    sa = pm[pm["keep_alive_s"] == ka_s].set_index("participant_code")[mcol]
                    diff = (sa.loc[participants] - sb90.loc[participants]).to_numpy(float)
                    p2 = 1.0 if np.all(diff == 0.0) else float(wilcoxon(diff, alternative="two-sided")[1])
                    boots = [rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(5000)]
                    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
                    r_rb, d_z = compute_rank_biserial_and_dz(diff)
                    raw_ps.append(p2)
                    tmp_rows.append(
                        {
                            "view": view_name,
                            "method": method,
                            "comparison": f"{ka_s}s minus 90s",
                            "ka_A_s": ka_s,
                            "ka_B_s": 90,
                            "metric": mcol,
                            "unit": unit,
                            "n_participants": 22,
                            "mean_diff": round(float(diff.mean()), 4),
                            "sd_diff": round(float(diff.std(ddof=1)), 4),
                            "median_diff": round(float(np.median(diff)), 4),
                            "ci95_lo": round(float(ci_lo), 4),
                            "ci95_hi": round(float(ci_hi), 4),
                            "rank_biserial_r": round(r_rb, 4),
                            "cohens_dz": round(d_z, 4),
                            "wilcoxon_2sided_p": round(p2, 6),
                            "m_comparisons": 3,
                            "bonferroni_p": round(min(1.0, p2 * 3), 6),
                        }
                    )
                holm_ps = holm_bonferroni(raw_ps)
                for row, hp in zip(tmp_rows, holm_ps):
                    row["holm_bonferroni_p"] = round(float(hp), 6)
                    row["sig_holm_0_05"] = bool(row["holm_bonferroni_p"] < 0.05)
                    within_rows.append(row)

    within_df = pd.DataFrame(within_rows)
    within_df.to_csv(os.path.join(EXP_DIR, "statistical_comparisons_within_method.csv"), index=False)

    # 7. Validation Checks & Manifest
    ta_after = count_files_under(ro_dir) if ro_dir else 0
    abl_after = count_files_under(ABL_DIR)
    dom_manifest_after = sha256_file(os.path.join(DOM_DIR, "SHA256_MANIFEST.json"))
    if ro_dir:
        assert ta_after == ta_before
    assert abl_after == abl_before == 357
    assert dom_manifest_after == dom_manifest_before

    val_checks = {
        "keep_alive_settings_completed": sorted(agg_full_df["keep_alive_s"].unique().tolist()),
        "methods_completed": sorted(agg_full_df["method"].unique().tolist()),
        "participants_in_full_replay": int(p_full_df["participant_code"].nunique()),
        "participants_in_fixed_218": int(p_fixed_df["participant_code"].nunique()),
        "no_prewarm_cold_denominators": {str(r["keep_alive_s"]): int(r["no_prewarm_cold_requests"]) for r in no_prewarm_summary},
        "fixed_218_denominator_all_ka": sorted(agg_fixed_df["cold_requests"].unique().tolist()),
        "parity_90s_checks_total": int(len(parity_df)),
        "parity_90s_all_pass": bool(parity_all_ok),
        "frozen_candidate_counts_invariant": fixed_cand_counts,
        "protected_dirs_untouched": {
            "protected_readonly_files": ta_after,
            "ablation_audit_sk161_files": abl_after,
            "dom_hover_only_manifest_unchanged": dom_manifest_after == dom_manifest_before,
        },
        "elapsed_s": round(time.time() - t0, 2),
        "verdict": "PASS",
    }
    with open(os.path.join(EXP_DIR, "validation_checks.json"), "w", encoding="utf-8") as f:
        json.dump(val_checks, f, indent=2)

    manifest = {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": {
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "output_sha256": {
            fn: sha256_file(os.path.join(EXP_DIR, fn))
            for fn in sorted(os.listdir(EXP_DIR))
            if os.path.isfile(os.path.join(EXP_DIR, fn)) and fn != "SHA256_MANIFEST.json"
        },
    }
    with open(os.path.join(EXP_DIR, "SHA256_MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\n=== NO-PREWARM REFERENCE DENOMINATORS ===")
    print(pd.DataFrame(no_prewarm_summary).to_string(index=False))
    print("\n=== 90s PARITY GATE ===")
    print(f"Checks={len(parity_df)}, all_pass={parity_all_ok}, max_abs_delta={parity_df['delta'].abs().max()}")
    print("\n=== VIEW B (FULL REPLAY) SUMMARY ===")
    cols_show = ["keep_alive_s", "method", "cold_requests", "accepted_prewarms", "wasted_prewarms", "op_recall_pct", "op_precision_pct", "strict_5s_acc_cov_pct", "same_fn_le_5s_hits", "retention_gt_5s_hits", "mean_saved_per_cold_ms", "p95_latency_ms", "total_prewarm_mb_s"]
    print(agg_full_df[cols_show].to_string(index=False))
    print("\n=== VIEW A (FIXED 218 COHORT) MEAN SAVED & RECALL ===")
    print(agg_fixed_df[["keep_alive_s", "method", "hits_full", "hits_partial", "misses", "op_recall_pct", "strict_5s_acc_cov_pct", "mean_saved_per_cold_ms", "p95_latency_ms", "delta_vs_90s_mean_saved_per_cold_ms"]].to_string(index=False))
    print("\n=== PRINCIPAL STATS (mean_saved_ms, full_replay) ===")
    sb_sub = between_df[(between_df["view"] == "full_replay") & (between_df["family"] == "Principal_m4") & (between_df["metric"] == "mean_saved_ms")]
    print(sb_sub[["keep_alive_s", "comparison", "mean_diff_A_minus_B", "ci95_lo", "ci95_hi", "wilcoxon_2sided_p", "holm_bonferroni_p", "sig_holm_0_05"]].to_string(index=False))
    print(f"\n[DONE] Verdict={val_checks['verdict']} ({val_checks['elapsed_s']}s)")


if __name__ == "__main__":
    main()
