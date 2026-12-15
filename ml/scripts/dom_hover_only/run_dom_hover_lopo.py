#!/usr/bin/env python3
"""Stage 1 Step 3: DOM-Hover-Only Baseline Nested LOPO Evaluation Driver.

Evaluates a strictly causal deterministic DOM-Hover-Only heuristic under the exact
22-fold Nested LOPO protocol (3-fold GroupKFold inner CV, W=4.0, keep_alive=90s,
maxWarm=2, H=5000ms) using the frozen canonical baseline in STAGE_1_BASELINE_MANIFEST.md.

Strictly read-only with respect to protected reference artifacts and manuscript files.
Outputs are written to the configured DOM-Hover output directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata, wilcoxon
import sklearn

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

REPO_ROOT = os.path.abspath(os.path.join(EXP_DIR, "..", "..", ".."))
CFG_PATH = os.environ.get("DOM_HOVER_CONFIG", os.path.join(REPO_ROOT, "ml", "configs", "dom_hover_config.json"))
with open(CFG_PATH, "r", encoding="utf-8") as _f:
    CFG = json.load(_f)
for _k, _v in list(CFG.get("canonical_paths", {}).items()):
    if isinstance(_v, str) and _v.startswith("../"):
        CFG["canonical_paths"][_k] = os.path.abspath(os.path.join(REPO_ROOT, "ml", _v))

OUT_REMOTE = os.environ.get("PROCESSED_DATA_DIR", CFG["canonical_paths"]["out_remote_dir"])
ML_ROOT = os.environ.get("ML_ROOT", CFG["canonical_paths"]["ml_root"])
ABL_DIR = os.environ.get("ABLATION_OUT_DIR", CFG["canonical_paths"]["ablation_audit_dir"])
OFF_EVAL_DIR = os.environ.get("BASELINE_EXP_DIR", CFG["canonical_paths"]["official_eval_dir"])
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
from ml.config import DEFAULT_KEEP_ALIVE_MS, DEFAULT_MAX_WARM, FUNCTIONS  # noqa: E402
from ml.simulator import simulate_prewarms  # noqa: E402
from run_ablation_sk161 import (  # noqa: E402
    evaluate_strict_5s_v21,
    holm_bonferroni,
    load_boundary_clean_dataset,
)
from dom_hover_baseline import (  # noqa: E402
    build_causal_dom_hover_series,
    generate_dom_hover_prewarms,
    select_t_hover_inner_cv,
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


def build_per_participant_summary(
    method_label: str,
    sim_res: Dict,
    s5_pack: Tuple,
    data: Dict,
    fold_th_map: Dict[str, float] | None = None,
) -> pd.DataFrame:
    """Compute per-participant operational + strict-5s metrics matching run_ablation_sk161.py."""
    _, req_cov_df, p_acc_counts = s5_pack
    hits_df = sim_res["hits"]
    issues_df = sim_res["issues"]
    participants = sorted(data["df"]["participant_code"].astype(str).unique())
    rows = []

    for p_code in participants:
        p_hits = hits_df[hits_df["participant_code"] == p_code]
        p_cold = p_hits[p_hits["already_warm"] == 0].copy()
        p_cold["lead_le_5s"] = (p_cold["hit_type"].isin(["full", "partial"])) & (p_cold["lead_ms"] <= 5000.0)
        p_cold["lead_gt_5s"] = (p_cold["hit_type"].isin(["full", "partial"])) & (p_cold["lead_ms"] > 5000.0)
        p_iss = issues_df[issues_df["participant_code"] == p_code] if len(issues_df) > 0 else pd.DataFrame()
        p_cov = req_cov_df[req_cov_df["participant_code"] == p_code]

        n_c = int(len(p_cold))
        n_full = int((p_cold["hit_type"] == "full").sum())
        n_part = int((p_cold["hit_type"] == "partial").sum())
        n_hits = n_full + n_part
        n_itot = int(len(p_iss))
        n_ihit = int((p_iss["hit"] == 1).sum()) if n_itot else 0
        n_iwst = int((p_iss["wasted"] == 1).sum()) if n_itot else 0
        raw_5s_c = int(p_cov["has_raw_elig"].sum()) if len(p_cov) else 0
        raw_5s_r = int(p_cov["has_raw_ready"].sum()) if len(p_cov) else 0
        acc_p = p_acc_counts[p_code]
        w_mbs = round(float(p_iss["wasted_mb_s"].sum()), 1) if n_itot else 0.0
        t_mbs = round(float(p_iss["total_prewarm_mb_s"].sum()), 1) if n_itot else 0.0

        rows.append(
            {
                "method": method_label,
                "participant_code": p_code,
                "selected_threshold": fold_th_map[p_code] if fold_th_map is not None else np.nan,
                "cold_requests": n_c,
                "raw_5s_cold_covered": raw_5s_c,
                "raw_5s_cold_coverage_pct": pct(raw_5s_c, n_c),
                "raw_5s_cold_ready": raw_5s_r,
                "raw_5s_cold_ready_pct": pct(raw_5s_r, n_c),
                "acc_evaluable_5s": acc_p["acc_eval"],
                "acc_strict_next_5s_cold_hits": acc_p["acc_next_5s_cold"],
                "acc_strict_next_5s_cold_recall_pct": pct(acc_p["acc_next_5s_cold"], n_c),
                "acc_strict_next_5s_ready_cold": acc_p["acc_next_5s_ready_cold"],
                "acc_strict_next_5s_ready_cold_recall_pct": pct(acc_p["acc_next_5s_ready_cold"], n_c),
                "acc_same_fn_5s_cold_hits": int(p_cold["lead_le_5s"].sum()),
                "late_gt5s_cold_hits": int(p_cold["lead_gt_5s"].sum()),
                "op_90s_full_hits": n_full,
                "op_90s_partial_hits": n_part,
                "op_90s_cold_hits": n_hits,
                "op_90s_cold_recall_pct": pct(n_hits, n_c),
                "op_90s_issues_total": n_itot,
                "op_90s_issues_hit": n_ihit,
                "op_90s_issues_wasted": n_iwst,
                "op_90s_precision_pct": pct(n_ihit, n_itot),
                "op_90s_mean_saved_ms": round(float(p_cold["saved_ms"].mean()), 2) if n_c else 0.0,
                "op_90s_p95_latency_ms": round(float(np.quantile(np.sort(p_cold["policy_latency_ms"].to_numpy(float)), 0.95)), 1) if n_c else 0.0,
                "wasted_mb_s": w_mbs,
                "total_prewarm_mb_s": t_mbs,
            }
        )
    return pd.DataFrame(rows)


def build_aggregate_row(
    method_label: str,
    sim_res: Dict,
    s5_m: Dict,
    p_df: pd.DataFrame,
    raw_cand_override: int | None = None,
) -> Dict:
    op = sim_res["summary"]
    raw_cands = int(raw_cand_override) if raw_cand_override is not None else int(s5_m["raw_cands_total"])
    return {
        "method": method_label,
        "raw_candidates_total": raw_cands,
        "accepted_prewarms": op["issues_total"],
        "hits_full": op["full_hits"],
        "hits_partial": op["partial_hits"],
        "hits_total": op["full_hits"] + op["partial_hits"],
        "misses": op["misses"],
        "wasted_prewarms": op["issues_wasted"],
        "op_90s_recall_pct": op["overall_recall_pct"],
        "op_90s_motion_recall_pct": op["motion_recall_pct"],
        "op_90s_precision_pct": op["precision_pct"],
        "strict_5s_raw_cov_pct": s5_m["cold_reqs_raw_5s_coverage_pct"],
        "strict_5s_acc_cov_pct": s5_m["cold_reqs_accepted_5s_coverage_pct"],
        "strict_5s_acc_ready_pct": s5_m["cold_reqs_accepted_5s_ready_pct"],
        "strict_5s_acc_prec_cold_pct": s5_m["acc_strict_next_5s_prec_cold_evaluable_pct"],
        "op_hits_gt_5s": s5_m["acc_warm_pool_only_hits_gt_5s"],
        "mean_saved_per_cold_ms": op["mean_saved_per_cold_ms"],
        "p95_latency_ms": op["p95_latency_ms"],
        "mean_p95_saved_note_reactive_p95_ms": op["reactive_p95_ms"],
        "p95_latency_reduction_ms": round(float(op["reactive_p95_ms"] - op["p95_latency_ms"]), 1),
        "wasted_mb_s": op["wasted_mb_s"],
        "total_prewarm_mb_s": op["total_prewarm_mb_s"],
        "pmean_saved_ms": round(float(p_df["op_90s_mean_saved_ms"].mean()), 2),
        "psd_saved_ms": round(float(p_df["op_90s_mean_saved_ms"].std(ddof=1)), 2),
        "pmean_recall_pct": round(float(p_df["op_90s_cold_recall_pct"].mean()), 2),
        "psd_recall_pct": round(float(p_df["op_90s_cold_recall_pct"].std(ddof=1)), 2),
    }


def compute_rank_biserial_and_dz(diff: np.ndarray) -> Tuple[float, float]:
    """Matched-pairs rank-biserial correlation r_rb and paired Cohen's d_z."""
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


def run_dom_hover_lopo_core(
    data: Dict,
    dom_hover_fn: np.ndarray,
    dom_hover_ms: np.ndarray,
    dom_hover_id: np.ndarray,
    t_hover_grid: List[int],
    inner_folds: int,
    primary_w: float,
    keep_alive_ms: float,
    max_warm: int,
    edge_only: bool = False,
) -> Tuple[List[Dict], List[Dict], Dict[str, List[Tuple[float, str, float]]], List[Dict]]:
    df = data["df"]
    tui_arr = data["is_tui_now_arr"]
    hid_arr = data["is_hid_now_arr"]
    vis_arr = data["has_vis_arr"]
    reqs_df = data["reqs_df"]
    sessions_df = data["sessions_df"]
    sid_to_pid = data["sid_to_pid"]
    end_t_map = data["end_t_map"]

    p_col = df["participant_code"].astype(str).to_numpy()
    participants = sorted(np.unique(p_col).tolist())
    assert len(participants) == 22

    fold_rows: List[Dict] = []
    grid_rows_all: List[Dict] = []
    pws_all: Dict[str, List[Tuple[float, str, float]]] = {}
    cand_traces_all: List[Dict] = []

    for f_idx, p_test in enumerate(participants, 1):
        te_mask = p_col == p_test
        tr_mask = ~te_mask

        tr_df = df.loc[tr_mask].reset_index(drop=True)
        te_df = df.loc[te_mask].reset_index(drop=True)

        # Leak guard: disjoint participant sets
        tr_parts_set = set(tr_df["participant_code"].astype(str).unique())
        te_parts_set = set(te_df["participant_code"].astype(str).unique())
        assert te_parts_set == {p_test} and p_test not in tr_parts_set and len(tr_parts_set) == 21

        tr_reqs = reqs_df[reqs_df["participant_code"].astype(str) != p_test].reset_index(drop=True)
        tr_sessions = sessions_df[sessions_df["participant_code"].astype(str) != p_test].copy()

        best_th, grid_recs = select_t_hover_inner_cv(
            outer_fold_idx=f_idx,
            p_test=p_test,
            tr_df=tr_df,
            tr_dom_fn=dom_hover_fn[tr_mask],
            tr_dom_ms=dom_hover_ms[tr_mask],
            tr_dom_id=dom_hover_id[tr_mask],
            tr_tui=tui_arr[tr_mask],
            tr_hid=hid_arr[tr_mask],
            tr_vis=vis_arr[tr_mask],
            tr_reqs=tr_reqs,
            tr_sessions=tr_sessions,
            t_hover_grid=t_hover_grid,
            inner_folds=inner_folds,
            w=primary_w,
            keep_alive_ms=keep_alive_ms,
            max_warm=max_warm,
            edge_only=edge_only,
        )
        grid_rows_all.extend(grid_recs)

        te_pws, te_traces = generate_dom_hover_prewarms(
            te_df,
            dom_hover_fn[te_mask],
            dom_hover_ms[te_mask],
            dom_hover_id[te_mask],
            tui_arr[te_mask],
            hid_arr[te_mask],
            vis_arr[te_mask],
            t_hover_ms=best_th,
            edge_only=edge_only,
        )

        # Strict causal gate + session boundary assertions on held-out test fold
        blocked_ts_by_sid = {}
        for sid_v, g_te in te_df.groupby("session_id", sort=False):
            idxs_te = g_te.index.to_numpy()
            blk = (tui_arr[te_mask][idxs_te] == 1) | (hid_arr[te_mask][idxs_te] == 1) | (vis_arr[te_mask][idxs_te] == 0)
            blocked_ts_by_sid[str(sid_v)] = set(g_te["t_ms"].to_numpy(float)[blk])

        for sid_k, pw_lst in te_pws.items():
            assert sid_to_pid[str(sid_k)] == p_test
            for t_pw, fn_pw, _ in pw_lst:
                assert fn_pw in FUNCTIONS
                assert t_pw <= end_t_map[str(sid_k)]
                assert t_pw not in blocked_ts_by_sid.get(str(sid_k), set())

        sel_rec = [r for r in grid_recs if r["selected"] == 1][0]
        pws_all.update(te_pws)
        for tr_r in te_traces:
            tr_r["outer_fold"] = int(f_idx)
            tr_r["selected_t_hover_ms"] = int(best_th)
        cand_traces_all.extend(te_traces)

        fold_rows.append(
            {
                "outer_fold": int(f_idx),
                "participant_code": str(p_test),
                "n_train_participants": len(tr_parts_set),
                "selected_t_hover_ms": int(best_th),
                "inner_score_w4": sel_rec["score_w4"],
                "inner_mean_saved_ms": sel_rec["mean_saved_per_cold_ms"],
                "inner_issues_wasted": sel_rec["issues_wasted"],
                "test_raw_candidates": int(sum(len(v) for v in te_pws.values())),
            }
        )

    assert len(fold_rows) == 22
    assert set(pws_all.keys()) == set(reqs_df["session_id"].astype(str).unique())
    return fold_rows, grid_rows_all, pws_all, cand_traces_all


def main() -> None:
    t_start = time.time()
    assert sklearn.__version__ == "1.6.1", f"Expected sklearn==1.6.1, got {sklearn.__version__}"

    ro_dir = os.environ.get("VERIFY_READONLY_DIR", "")
    ta_count_before = count_files_under(ro_dir) if ro_dir else 0
    abl_count_before = count_files_under(ABL_DIR)

    os.makedirs(EXP_DIR, exist_ok=True)
    trace_dir = os.path.join(EXP_DIR, "decision_traces")
    fold_sim_dir = os.path.join(EXP_DIR, "per_fold_sim")
    os.makedirs(trace_dir, exist_ok=True)
    os.makedirs(fold_sim_dir, exist_ok=True)

    # 1. Load canonical boundary-clean dataset + truncated events/target_map
    data = load_boundary_clean_dataset()
    df = data["df"]
    reqs_df = data["reqs_df"]
    sessions_df = data["sessions_df"]
    end_t_map = data["end_t_map"]

    ev_raw = pd.read_csv(os.path.join(OUT_REMOTE, "events.csv"))
    ev_raw["_sid"] = ev_raw["session_id"].astype(str)
    ev_raw["_t"] = pd.to_numeric(ev_raw["t_ms"], errors="coerce")
    events_clean = ev_raw[ev_raw["_t"] <= ev_raw["_sid"].map(end_t_map)].drop(columns=["_sid", "_t"]).reset_index(drop=True)

    tmap_raw = pd.read_csv(os.path.join(OUT_REMOTE, "target_map.csv"))
    tmap_raw["session_id"] = tmap_raw["session_id"].astype(str)
    tmap_raw["t_ms"] = pd.to_numeric(tmap_raw["t_ms"], errors="coerce")
    tmap_clean = tmap_raw[tmap_raw["t_ms"] <= tmap_raw["session_id"].map(end_t_map)].reset_index(drop=True)

    # 2. Build strictly causal DOM-hover signals (reloading dom_hover_id/dom_hover_ms from labeled.csv aligned to df)
    lab_raw = pd.read_csv(os.path.join(OUT_REMOTE, "labeled.csv"))
    lab_raw["session_id"] = lab_raw["session_id"].astype(str)
    lab_raw["t_ms"] = pd.to_numeric(lab_raw["t_ms"], errors="coerce")
    lab_raw = lab_raw.sort_values(["session_id", "t_ms"], kind="mergesort").reset_index(drop=True)
    s_valid_mask = pd.to_numeric(lab_raw["session_valid"], errors="coerce").fillna(1) == 1
    lab_clean = lab_raw.loc[s_valid_mask].reset_index(drop=True)
    assert (lab_clean["session_id"].astype(str).values == df["session_id"].astype(str).values).all()
    assert np.allclose(lab_clean["t_ms"].to_numpy(float), df["t_ms"].to_numpy(float))

    dom_fn, dom_ms, dom_id, hover_audit = build_causal_dom_hover_series(lab_clean, tmap_clean, FUNCTIONS)
    print(f"[Causal Hover Audit] {hover_audit}")

    # 3. Run primary 22-fold Nested LOPO DOM-Hover-Only
    proto = CFG["protocol"]
    fold_rows, grid_rows, pws_dom, traces_dom = run_dom_hover_lopo_core(
        data=data,
        dom_hover_fn=dom_fn,
        dom_hover_ms=dom_ms,
        dom_hover_id=dom_id,
        t_hover_grid=proto["t_hover_grid_ms"],
        inner_folds=proto["inner_folds"],
        primary_w=proto["primary_w"],
        keep_alive_ms=proto["keep_alive_ms"],
        max_warm=proto["max_warm"],
        edge_only=False,
    )

    # Determinism check: repeat exact pipeline in-memory and assert identical output
    fold_rows_2, _, pws_dom_2, _ = run_dom_hover_lopo_core(
        data=data,
        dom_hover_fn=dom_fn,
        dom_hover_ms=dom_ms,
        dom_hover_id=dom_id,
        t_hover_grid=proto["t_hover_grid_ms"],
        inner_folds=proto["inner_folds"],
        primary_w=proto["primary_w"],
        keep_alive_ms=proto["keep_alive_ms"],
        max_warm=proto["max_warm"],
        edge_only=False,
    )
    assert fold_rows == fold_rows_2 and pws_dom == pws_dom_2, "Determinism check failed!"

    sim_dom = simulate_prewarms(reqs_df, pws_dom, sessions_df=sessions_df, keep_alive_ms=proto["keep_alive_ms"], max_warm=proto["max_warm"])
    s5_dom = evaluate_strict_5s_v21(pws_dom, sim_dom, data)
    fold_th_map = {r["participant_code"]: r["selected_t_hover_ms"] for r in fold_rows}
    p_dom = build_per_participant_summary("DOM_Hover_Only", sim_dom, s5_dom, data, fold_th_map=fold_th_map)

    # Secondary diagnostic check: edge_only=True (1 candidate per hover episode crossing T_hover)
    fold_rows_edge, _, pws_dom_edge, _ = run_dom_hover_lopo_core(
        data=data,
        dom_hover_fn=dom_fn,
        dom_hover_ms=dom_ms,
        dom_hover_id=dom_id,
        t_hover_grid=proto["t_hover_grid_ms"],
        inner_folds=proto["inner_folds"],
        primary_w=proto["primary_w"],
        keep_alive_ms=proto["keep_alive_ms"],
        max_warm=proto["max_warm"],
        edge_only=True,
    )
    sim_edge = simulate_prewarms(reqs_df, pws_dom_edge, sessions_df=sessions_df, keep_alive_ms=proto["keep_alive_ms"], max_warm=proto["max_warm"])
    s5_edge = evaluate_strict_5s_v21(pws_dom_edge, sim_edge, data)
    p_edge = build_per_participant_summary("DOM_Hover_Only_EdgeDiag", sim_edge, s5_edge, data, fold_th_map={r["participant_code"]: r["selected_t_hover_ms"] for r in fold_rows_edge})

    # Save per-fold DOM-Hover-Only simulation outputs & decision traces
    fold_df = pd.DataFrame(fold_rows)
    # Attach held-out test metrics onto fold_threshold_selection.csv
    fold_df = fold_df.merge(
        p_dom[
            [
                "participant_code",
                "cold_requests",
                "op_90s_issues_total",
                "op_90s_issues_hit",
                "op_90s_issues_wasted",
                "op_90s_cold_recall_pct",
                "op_90s_precision_pct",
                "op_90s_mean_saved_ms",
                "acc_strict_next_5s_cold_recall_pct",
                "acc_strict_next_5s_ready_cold_recall_pct",
                "wasted_mb_s",
                "total_prewarm_mb_s",
            ]
        ],
        on="participant_code",
        how="left",
    )
    fold_df.to_csv(os.path.join(EXP_DIR, "fold_threshold_selection.csv"), index=False)
    pd.DataFrame(grid_rows).to_csv(os.path.join(EXP_DIR, "inner_cv_grid_scores.csv"), index=False)

    traces_df = pd.DataFrame(traces_dom)
    hits_dom_df, iss_dom_df = sim_dom["hits"], sim_dom["issues"]
    for p_code in sorted(fold_th_map.keys()):
        t_sub = traces_df[traces_df["participant_code"] == p_code] if len(traces_df) else traces_df
        t_sub.to_csv(os.path.join(trace_dir, f"fold_{p_code}_candidates.csv"), index=False)
        hits_dom_df[hits_dom_df["participant_code"] == p_code].to_csv(os.path.join(fold_sim_dir, f"fold_{p_code}_hits.csv"), index=False)
        iss_dom_df[iss_dom_df["participant_code"] == p_code].to_csv(os.path.join(fold_sim_dir, f"fold_{p_code}_issues.csv"), index=False)

    hits_dom_df.to_csv(os.path.join(EXP_DIR, "dom_hover_hits_all.csv"), index=False)
    iss_dom_df.to_csv(os.path.join(EXP_DIR, "dom_hover_issues_all.csv"), index=False)

    # 4. Load & Verify All 5 Comparison Methods Read-Only
    # 4a. Full_99 RF & NoKinematics RF from frozen ablation_audit_sk161
    abl_agg = pd.read_csv(os.path.join(ABL_DIR, "aggregate_metrics.csv"))
    abl_part = pd.read_csv(os.path.join(ABL_DIR, "per_participant_metrics.csv"))
    off_cmp = pd.read_csv(os.path.join(OFF_EVAL_DIR, "nested_lopo_comparison.csv"))
    off_fp = pd.read_csv(os.path.join(OFF_EVAL_DIR, "nested_fold_hyperparams.csv"))

    def load_frozen_ml_method(subset_name: str, label: str) -> Tuple[Dict, pd.DataFrame]:
        hits_df = pd.read_csv(os.path.join(ABL_DIR, "predictions", f"hits_{subset_name}.csv"))
        iss_df = pd.read_csv(os.path.join(ABL_DIR, "predictions", f"issues_{subset_name}.csv"))
        sim_fake = {"hits": hits_df, "issues": iss_df, "summary": pd.read_csv}
        # Compute exact summary from simulator helper
        from ml.simulator import summarize_simulation
        sim_obj = {"hits": hits_df, "issues": iss_df, "summary": summarize_simulation(hits_df, iss_df)}
        ar = abl_agg[(abl_agg["subset"] == subset_name) & (abl_agg["variant"] == "SelectedML")].iloc[0]
        assert np.isclose(sim_obj["summary"]["overall_recall_pct"], float(ar["op90_overall_recall_pct"]), atol=0.1)
        assert np.isclose(sim_obj["summary"]["mean_saved_per_cold_ms"], float(ar["op90_mean_saved_per_cold_ms"]), atol=0.1)

        s5_m_frozen = {
            "raw_cands_total": int(ar["s5_raw_cands_total"]),
            "cold_reqs_raw_5s_coverage_pct": float(ar["s5_cold_reqs_raw_5s_coverage_pct"]),
            "cold_reqs_accepted_5s_coverage_pct": float(ar["s5_cold_reqs_accepted_5s_coverage_pct"]),
            "cold_reqs_accepted_5s_ready_pct": float(ar["s5_cold_reqs_accepted_5s_ready_pct"]),
            "acc_strict_next_5s_prec_cold_evaluable_pct": float(ar["s5_acc_strict_next_5s_prec_cold_evaluable_pct"]),
            "acc_warm_pool_only_hits_gt_5s": int(ar["s5_acc_warm_pool_only_hits_gt_5s"]),
        }
        p_sub = abl_part[(abl_part["subset"] == subset_name) & (abl_part["variant"] == "SelectedML")].copy()
        # Attach per-participant mb_s and ready recall from iss_df / checkpoint strict 5s
        with open(os.path.join(ABL_DIR, "predictions", f"fold_selection_{subset_name}.csv"), "r", encoding="utf-8") as _:
            pass
        # Compute per-participant wasted_mb_s & total_prewarm_mb_s directly from iss_df
        mbs_map = iss_df.groupby("participant_code")[["wasted_mb_s", "total_prewarm_mb_s"]].sum().to_dict("index")
        p_sub["wasted_mb_s"] = [round(float(mbs_map.get(pc, {}).get("wasted_mb_s", 0.0)), 1) for pc in p_sub["participant_code"]]
        p_sub["total_prewarm_mb_s"] = [round(float(mbs_map.get(pc, {}).get("total_prewarm_mb_s", 0.0)), 1) for pc in p_sub["participant_code"]]
        p_sub["method"] = label
        p_sub["selected_threshold"] = p_sub["ml_fixed_th"]
        p_sub["acc_strict_next_5s_ready_cold_recall_pct"] = [
            pct(int(r["acc_strict_next_5s_ready_cold"]), int(r["cold_requests"])) for _, r in p_sub.iterrows()
        ]
        # Realign columns to match p_dom
        p_sub = p_sub[list(p_dom.columns)]
        agg_r = build_aggregate_row(label, sim_obj, s5_m_frozen, p_sub)
        return agg_r, p_sub

    agg_full, p_full = load_frozen_ml_method("Full_99", "Full_99_RF")
    agg_nokin, p_nokin = load_frozen_ml_method("NoKinematics", "NoKinematics_RF")

    # 4b. Rule Baseline (boundary-clean truncated)
    r_iss_raw = pd.read_csv(os.path.join(OUT_REMOTE, "rule_baseline_issues.csv"))
    r_iss_clean = r_iss_raw[pd.to_numeric(r_iss_raw["t_ms"]) <= r_iss_raw["session_id"].astype(str).map(end_t_map)]
    r_pws = {
        str(sid): list(zip(pd.to_numeric(g["t_ms"]), g["fn"].astype(str), pd.to_numeric(g["score"]).fillna(0.5)))
        for sid, g in r_iss_clean.groupby("session_id")
    }
    sim_rule = simulate_prewarms(reqs_df, r_pws, sessions_df=sessions_df, enforce_slots=False)
    s5_rule = evaluate_strict_5s_v21(r_pws, sim_rule, data)
    p_rule = build_per_participant_summary("Rule_Baseline", sim_rule, s5_rule, data)
    agg_rule = build_aggregate_row("Rule_Baseline", sim_rule, s5_rule[0], p_rule)
    agg_rule["raw_candidates_total"] = np.nan  # Browser logs only post-slot accepted Rule candidates

    # 4c. Markov & ASIP (Nested LOPO reconstruction from ml/baselines.py + official thresholds)
    page_entries = extract_page_entries(events_clean, df)
    mk_pws, as_pws = {}, {}
    mk_th_map, as_th_map = {}, {}
    for _, r in off_fp.iterrows():
        p_test = str(r["participant"])
        tr_reqs = reqs_df[reqs_df["participant_code"].astype(str) != p_test]
        te_reqs = reqs_df[reqs_df["participant_code"].astype(str) == p_test]
        te_sids = te_reqs["session_id"].astype(str).unique().tolist()
        mk_th_map[p_test] = float(r["markov_th"])
        as_th_map[p_test] = float(r["asip_th"])
        mk_pws.update(predict_markov_prewarms(te_reqs, fit_markov_transitions(tr_reqs), float(r["markov_th"])))
        as_pws.update(predict_asip_prewarms(te_sids, page_entries, fit_asip_page_probs(tr_reqs, page_entries), float(r["asip_th"])))

    sim_mk = simulate_prewarms(reqs_df, mk_pws, sessions_df=sessions_df, keep_alive_ms=proto["keep_alive_ms"], max_warm=proto["max_warm"])
    s5_mk = evaluate_strict_5s_v21(mk_pws, sim_mk, data)
    p_mk = build_per_participant_summary("Markov_Nested", sim_mk, s5_mk, data, fold_th_map=mk_th_map)
    agg_mk = build_aggregate_row("Markov_Nested", sim_mk, s5_mk[0], p_mk)

    sim_as = simulate_prewarms(reqs_df, as_pws, sessions_df=sessions_df, keep_alive_ms=proto["keep_alive_ms"], max_warm=proto["max_warm"])
    s5_as = evaluate_strict_5s_v21(as_pws, sim_as, data)
    p_as = build_per_participant_summary("ASIP_Nested", sim_as, s5_as, data, fold_th_map=as_th_map)
    agg_as = build_aggregate_row("ASIP_Nested", sim_as, s5_as[0], p_as)

    # Assert exact parity of reconstructed baselines against official nested_lopo_comparison.csv
    parity_targets = [
        ("Rule Baseline", agg_rule),
        ("Server-Side Markov (Nested)", agg_mk),
        ("Page-Level ASIP (Nested)", agg_as),
    ]
    for off_name, got_agg in parity_targets:
        ref = off_cmp[off_cmp["method"] == off_name].iloc[0]
        assert abs(got_agg["op_90s_recall_pct"] - float(ref["overall_recall_pct"])) <= 0.05, f"Recall parity fail {off_name}"
        assert abs(got_agg["mean_saved_per_cold_ms"] - float(ref["mean_saved_per_cold_ms"])) <= 0.1, f"Saved parity fail {off_name}"
        assert int(got_agg["wasted_prewarms"]) == int(ref["issues_wasted"]), f"Wasted parity fail {off_name}"

    agg_dom = build_aggregate_row("DOM_Hover_Only", sim_dom, s5_dom[0], p_dom)
    agg_edge = build_aggregate_row("DOM_Hover_Only_EdgeDiag", sim_edge, s5_edge[0], p_edge)

    agg_df = pd.DataFrame([agg_dom, agg_full, agg_nokin, agg_rule, agg_mk, agg_as, agg_edge])
    agg_df.to_csv(os.path.join(EXP_DIR, "aggregate_comparison.csv"), index=False)

    # Combine per-participant results + diff columns vs DOM-Hover-Only
    all_p_df = pd.concat([p_dom, p_full, p_nokin, p_rule, p_mk, p_as], ignore_index=True)
    dom_saved_map = p_dom.set_index("participant_code")["op_90s_mean_saved_ms"].to_dict()
    dom_rec_map = p_dom.set_index("participant_code")["op_90s_cold_recall_pct"].to_dict()
    all_p_df["diff_saved_ms_dom_minus_method"] = [
        round(float(dom_saved_map[pc] - sv), 4)
        for pc, sv in zip(all_p_df["participant_code"], all_p_df["op_90s_mean_saved_ms"])
    ]
    all_p_df["diff_recall_pp_dom_minus_method"] = [
        round(float(dom_rec_map[pc] - rc), 2)
        for pc, rc in zip(all_p_df["participant_code"], all_p_df["op_90s_cold_recall_pct"])
    ]
    all_p_df.to_csv(os.path.join(EXP_DIR, "per_participant_results.csv"), index=False)

    # 5. Paired Participant-Level Statistical Comparisons (N=22)
    rng = np.random.default_rng(CFG["statistical_design"]["bootstrap_seed"])
    principal = [
        ("Principal_m3", "DOM_Hover_Only", "Full_99_RF"),
        ("Principal_m3", "DOM_Hover_Only", "Rule_Baseline"),
        ("Principal_m3", "DOM_Hover_Only", "Markov_Nested"),
    ]
    secondary = [
        ("Secondary_m2", "DOM_Hover_Only", "NoKinematics_RF"),
        ("Secondary_m2", "DOM_Hover_Only", "ASIP_Nested"),
    ]
    metrics_spec = [
        ("op_90s_mean_saved_ms", "ms", "higher_better"),
        ("op_90s_cold_recall_pct", "pp", "higher_better"),
        ("op_90s_precision_pct", "pp", "higher_better"),
        ("op_90s_issues_wasted", "count", "lower_better"),
        ("acc_strict_next_5s_cold_recall_pct", "pp", "higher_better"),
        ("acc_strict_next_5s_ready_cold_recall_pct", "pp", "higher_better"),
    ]

    stat_rows = []
    for fam_name, comps in [("Principal_m3", principal), ("Secondary_m2", secondary)]:
        m_comp = len(comps)
        for mcol, unit, direction in metrics_spec:
            fam_tmp, raw_ps = [], []
            for _, ma, mb in comps:
                sa = all_p_df[all_p_df["method"] == ma].set_index("participant_code")[mcol]
                sb = all_p_df[all_p_df["method"] == mb].set_index("participant_code")[mcol]
                users = sorted(sa.index)
                assert len(users) == 22 and sorted(sb.index) == users
                diff = (sa.loc[users] - sb.loc[users]).to_numpy(float)
                p2 = 1.0 if np.all(diff == 0.0) else float(wilcoxon(diff, alternative="two-sided")[1])
                boots = [rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(5000)]
                ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
                r_rb, d_z = compute_rank_biserial_and_dz(diff)
                if direction == "higher_better":
                    na, nb = int((diff > 0).sum()), int((diff < 0).sum())
                else:
                    na, nb = int((diff < 0).sum()), int((diff > 0).sum())
                ntie = int((diff == 0).sum())
                raw_ps.append(p2)
                fam_tmp.append(
                    {
                        "family": fam_name,
                        "comparison": f"{ma} minus {mb}",
                        "method_A": ma,
                        "method_B": mb,
                        "metric": mcol,
                        "unit": unit,
                        "direction": direction,
                        "n_participants": len(users),
                        "A_better_count": na,
                        "tied_count": ntie,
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
                stat_rows.append(row)

    stats_df = pd.DataFrame(stat_rows)
    stats_df.to_csv(os.path.join(EXP_DIR, "statistical_comparisons.csv"), index=False)

    # 6. Validation Checks & SHA-256 Manifest
    ta_count_after = count_files_under(ro_dir) if ro_dir else 0
    abl_count_after = count_files_under(ABL_DIR)
    if ro_dir:
        assert ta_count_after == ta_count_before, "Protected directory modified!"
    assert abl_count_after == abl_count_before == 357, "ablation_audit_sk161 modified!"

    val_checks = {
        "outer_folds_completed": int(len(fold_df)),
        "unique_held_out_participants": int(fold_df["participant_code"].nunique()),
        "each_fold_train_participants": sorted(fold_df["n_train_participants"].unique().tolist()),
        "causal_target_map_misses": hover_audit["causal_misses"],
        "causal_target_map_mismatches": hover_audit["causal_mismatches"],
        "determinism_verified": True,
        "baseline_parity_full99_nokin_rule_markov_asip": True,
        "ta_delivery_files_untouched": {"before": ta_count_before, "after": ta_count_after},
        "ablation_audit_files_untouched": {"before": abl_count_before, "after": abl_count_after},
        "edge_only_diagnostic_parity": {
            "primary_accepted": agg_dom["accepted_prewarms"],
            "edge_only_accepted": agg_edge["accepted_prewarms"],
            "primary_recall_pct": agg_dom["op_90s_recall_pct"],
            "edge_only_recall_pct": agg_edge["op_90s_recall_pct"],
            "primary_saved_ms": agg_dom["mean_saved_per_cold_ms"],
            "edge_only_saved_ms": agg_edge["mean_saved_per_cold_ms"],
        },
        "elapsed_s": round(time.time() - t_start, 2),
        "verdict": "PASS",
    }
    with open(os.path.join(EXP_DIR, "validation_checks.json"), "w", encoding="utf-8") as f:
        json.dump(val_checks, f, indent=2)

    # Hash inputs and outputs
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
        "input_sha256": {
            "sessions.csv": sha256_file(os.path.join(OUT_REMOTE, "sessions.csv")),
            "labeled.csv": sha256_file(os.path.join(OUT_REMOTE, "labeled.csv")),
            "target_map.csv": sha256_file(os.path.join(OUT_REMOTE, "target_map.csv")),
            "events.csv": sha256_file(os.path.join(OUT_REMOTE, "events.csv")),
            "fn_calls.csv": sha256_file(os.path.join(OUT_REMOTE, "fn_calls.csv")),
            "rule_baseline_hits.csv": sha256_file(os.path.join(OUT_REMOTE, "rule_baseline_hits.csv")),
            "rule_baseline_issues.csv": sha256_file(os.path.join(OUT_REMOTE, "rule_baseline_issues.csv")),
        },
        "output_sha256": {},
    }
    for fn in sorted(os.listdir(EXP_DIR)):
        fp = os.path.join(EXP_DIR, fn)
        if os.path.isfile(fp) and fn != "SHA256_MANIFEST.json":
            manifest["output_sha256"][fn] = sha256_file(fp)
    with open(os.path.join(EXP_DIR, "SHA256_MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\n=== SELECTED T_HOVER DISTRIBUTION (22 FOLDS) ===")
    print(fold_df["selected_t_hover_ms"].value_counts().sort_index().to_string())
    print("\n=== AGGREGATE COMPARISON ===")
    cols_show = ["method", "raw_candidates_total", "accepted_prewarms", "wasted_prewarms", "op_90s_recall_pct", "op_90s_precision_pct", "strict_5s_acc_cov_pct", "strict_5s_acc_ready_pct", "mean_saved_per_cold_ms", "p95_latency_ms", "total_prewarm_mb_s"]
    print(agg_df[cols_show].to_string(index=False))
    print("\n=== STATISTICAL COMPARISONS (PRIMARY ENDPOINT: op_90s_mean_saved_ms) ===")
    s_sub = stats_df[stats_df["metric"] == "op_90s_mean_saved_ms"]
    print(s_sub[["family", "comparison", "A_better_count", "tied_count", "B_better_count", "mean_diff_A_minus_B", "ci95_lo", "ci95_hi", "rank_biserial_r", "cohens_dz", "wilcoxon_2sided_p", "holm_bonferroni_p", "bonferroni_p"]].to_string(index=False))
    print(f"\n[DONE] Validation verdict: {val_checks['verdict']} ({val_checks['elapsed_s']}s)")


if __name__ == "__main__":
    main()
