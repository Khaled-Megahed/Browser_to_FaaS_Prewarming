#!/usr/bin/env python3
"""Stage 1 Step 6: Targeted DOM and Hover Feature Decomposition (88-Fold Nested LOPO).

Runs the 4 documented subsets x 22 outer folds under exact Cell 13 / ablation_audit_sk161
protocol (scikit-learn==1.6.1, SEED=42, GroupKFold(3), TH_GRID, LAM_GRID, PRIMARY_W=4.0):
  1. DOM_Static_Only_19
  2. Hover_Dwell_Union_18
  3. Pure_DOM_Hover_ML_17
  4. DOM_Static_Plus_Hover_37

Strictly read-only with respect to protected reference artifacts and upstream experiments.
keep_alive_sensitivity/, feature_mechanism_analysis/, bookstore/, and main.tex.
Outputs are written to the configured feature-decomposition output directory.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata, wilcoxon
import sklearn
from sklearn.base import clone
from sklearn.metrics import log_loss

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
OUT_REMOTE = os.environ.get("PROCESSED_DATA_DIR", os.path.join(REPO_ROOT, "data", "processed_dataset"))
ML_ROOT = os.environ.get("ML_ROOT", os.path.join(REPO_ROOT, "ml", "source"))
ABL_SCRIPT_DIR = os.path.join(REPO_ROOT, "ml", "scripts", "ablation")
ABL_DIR = os.environ.get("ABLATION_OUT_DIR", os.path.join(REPO_ROOT, "experiments", "feature_ablation"))
DOM_DIR = os.environ.get("DOM_HOVER_EXP_DIR", os.path.join(REPO_ROOT, "experiments", "dom_hover"))
KA_DIR = os.environ.get("KEEP_ALIVE_EXP_DIR", os.path.join(REPO_ROOT, "experiments", "keep_alive"))
OUT_DIR = os.environ.get("DECOMP_OUT_DIR", os.path.join(REPO_ROOT, "experiments", "feature_ablation"))
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
PRED_DIR = os.path.join(OUT_DIR, "predictions")

for _p in (ML_ROOT, ABL_SCRIPT_DIR, ABL_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ml.config import CLASSES, DEFAULT_KEEP_ALIVE_MS, DEFAULT_MAX_WARM, FUNCTIONS  # noqa: E402
from ml.features import _map_id_to_fn, build_target_fn_lookup  # noqa: E402
from ml.simulator import simulate_prewarms  # noqa: E402
from ml.train_eval import CLS_TO_IDX, build_models  # noqa: E402
from run_ablation_sk161 import (  # noqa: E402
    ALL_LABELS,
    HORIZON_MS_EXPECTED,
    INNER_FOLDS,
    LAM_GRID,
    PRIMARY_W,
    SEED,
    TH_GRID,
    align_proba,
    build_feature_groups,
    compute_prob_metrics,
    evaluate_strict_5s_v21,
    holm_bonferroni,
    js_floor_quantile,
    load_boundary_clean_dataset,
    probs_to_prewarms_causal,
    score_summary,
)

TARGET_SUBSETS = [
    "DOM_Static_Only_19",
    "Hover_Dwell_Union_18",
    "Pure_DOM_Hover_ML_17",
    "DOM_Static_Plus_Hover_37",
]

FROZEN_ML_CONTROLS = [
    "Full_99",
    "NoKinematics",
    "Pointer_DOM_Hover_NoContext",
    "ContextOnly",
    "PurePointerKinematics_Position",
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def count_files_under(path: str) -> int:
    total = 0
    for _, _, fns in os.walk(path):
        total += len(fns)
    return total


def pct(num: float, den: float) -> float:
    return round(100.0 * float(num) / float(den), 1) if den else 0.0


def build_extended_dataset() -> Dict:
    """Load canonical boundary-clean dataset and attach Pure_DOM_Hover_ML_17 features."""
    data = load_boundary_clean_dataset()
    df = data["df"].copy()
    fcols = list(data["fcols"])
    elig = data["elig"]
    end_t_map = data["end_t_map"]

    # Attach exact pure browser dom_hover_id & dom_hover_ms from labeled.csv (1-to-1 on session_id, t_ms)
    lab = pd.read_csv(os.path.join(OUT_REMOTE, "labeled.csv"))
    lab["session_id"] = lab["session_id"].astype(str)
    lab["t_ms"] = pd.to_numeric(lab["t_ms"], errors="coerce")
    df["session_id"] = df["session_id"].astype(str)
    df["t_ms"] = pd.to_numeric(df["t_ms"], errors="coerce")

    s_valid_mask = pd.to_numeric(lab["session_valid"], errors="coerce").fillna(0) == 1
    lab_v = lab.loc[s_valid_mask, ["session_id", "t_ms", "dom_hover_id", "dom_hover_ms"]].copy()
    assert len(lab_v) == len(df) == 81228

    merged = df[["session_id", "t_ms"]].merge(
        lab_v,
        on=["session_id", "t_ms"],
        how="left",
        validate="one_to_one",
    )
    assert len(merged) == 81228
    assert not merged["dom_hover_ms"].isna().any()

    # Load clean target_map truncated at session_end (exact match to ml/features.py + run_ablation_sk161.py L176)
    tmap_raw = pd.read_csv(os.path.join(OUT_REMOTE, "target_map.csv"))
    tmap_raw["session_id"] = tmap_raw["session_id"].astype(str)
    tmap_raw["t_ms"] = pd.to_numeric(tmap_raw["t_ms"], errors="coerce")
    tmap_clean = tmap_raw[tmap_raw["t_ms"] <= tmap_raw["session_id"].map(end_t_map)].reset_index(drop=True)
    smap, gmap = build_target_fn_lookup(tmap_clean)

    dom_hover_ms = pd.to_numeric(merged["dom_hover_ms"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(float)
    dom_hover_ms_log_check = np.log1p(dom_hover_ms)
    max_log_diff = float(np.max(np.abs(dom_hover_ms_log_check - df["dom_hover_ms_log"].to_numpy(float))))
    assert max_log_diff < 1e-12, f"dom_hover_ms_log alignment mismatch: {max_log_diff}"

    dh_fn = _map_id_to_fn(merged["session_id"], merged["dom_hover_id"], smap, gmap)

    pure_cols: List[str] = ["dom_hover_ms_log"]
    pure_flag_cols: List[str] = []
    for fn in FUNCTIONS:
        sh = fn.replace("fn-", "")
        ind = (dh_fn == fn).astype(float)
        dur = np.where(ind > 0.5, np.log1p(dom_hover_ms), 0.0)
        c_flag = f"pure_dom_hover_{sh}"
        c_dur = f"pure_dom_hover_ms_{sh}"
        df[c_flag] = ind
        df[c_dur] = dur
        pure_cols.extend([c_flag, c_dur])
        pure_flag_cols.append(c_flag)

    n_elig_mapped = int((df.loc[elig, pure_flag_cols].sum(axis=1) > 0.5).sum())
    assert n_elig_mapped == 24905, f"Expected 24905 mapped pure DOM hover eligible rows, got {n_elig_mapped}"

    atomic_groups, _ = build_feature_groups(fcols)
    dom_static_cols = list(atomic_groups["dom_static_geometry"])
    hover_union_cols = list(atomic_groups["hover_dwell"])

    subsets = {
        "DOM_Static_Only_19": dom_static_cols,
        "Hover_Dwell_Union_18": hover_union_cols,
        "Pure_DOM_Hover_ML_17": pure_cols,
        "DOM_Static_Plus_Hover_37": dom_static_cols + hover_union_cols,
    }
    assert len(subsets["DOM_Static_Only_19"]) == 19
    assert len(subsets["Hover_Dwell_Union_18"]) == 18
    assert len(subsets["Pure_DOM_Hover_ML_17"]) == 17
    assert len(subsets["DOM_Static_Plus_Hover_37"]) == 37

    all_ext_fcols = list(fcols) + [c for c in pure_cols if c not in fcols]

    data["df"] = df
    data["ext_fcols"] = all_ext_fcols
    data["subsets"] = subsets
    data["pure_dom_hover_mapped_elig"] = n_elig_mapped
    data["dom_hover_ms_log_max_diff"] = max_log_diff
    return data


def save_subset_definitions(data: Dict) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    subsets = data["subsets"]
    payload = {
        "stage": "Stage 1 - Step 6",
        "pure_dom_hover_mapped_eligible_samples": data["pure_dom_hover_mapped_elig"],
        "dom_hover_ms_log_max_diff": data["dom_hover_ms_log_max_diff"],
        "subsets": {
            k: {
                "n_features": len(v),
                "features": v,
            }
            for k, v in subsets.items()
        },
    }
    with open(os.path.join(OUT_DIR, "subset_definitions.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    all_cols = []
    for k in TARGET_SUBSETS:
        for c in subsets[k]:
            if c not in all_cols:
                all_cols.append(c)
    rows = []
    for c in all_cols:
        source_group = (
            "dom_static_geometry"
            if c in subsets["DOM_Static_Only_19"]
            else ("hover_dwell_union" if c in subsets["Hover_Dwell_Union_18"] else "pure_dom_hover_new")
        )
        r = {"feature_name": c, "source_group": source_group}
        for k in TARGET_SUBSETS:
            r[k] = int(c in subsets[k])
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "subset_definitions.csv"), index=False)


# Global worker state for fast fork/spawn reuse inside a single subset
_G_WORKER: Dict = {}


def _init_fold_worker(subset_name: str, scols: List[str], rf_n_jobs: int) -> None:
    """Initialize dataset once per worker process for a subset."""
    data = build_extended_dataset()
    df = data["df"]
    ext_fcols = data["ext_fcols"]
    cidx = [ext_fcols.index(c) for c in scols]
    _G_WORKER.clear()
    _G_WORKER.update(
        {
            "subset_name": subset_name,
            "df": df,
            "X_sub": df[ext_fcols].to_numpy(float)[:, cidx],
            "y": df["next_target_fn"].astype(str).map(CLS_TO_IDX).fillna(-1).to_numpy(dtype=int),
            "elig": data["elig"],
            "is_tui_now_arr": data["is_tui_now_arr"],
            "is_hid_now_arr": data["is_hid_now_arr"],
            "has_vis_arr": data["has_vis_arr"],
            "reqs_df": data["reqs_df"],
            "sessions_df": data["sessions_df"],
            "sid_to_pid": data["sid_to_pid"],
            "rf_n_jobs": rf_n_jobs,
        }
    )


def _run_single_fold_core(
    subset_name: str,
    p_test: str,
    X_sub: np.ndarray,
    y: np.ndarray,
    elig: np.ndarray,
    df: pd.DataFrame,
    is_tui_now_arr: np.ndarray,
    is_hid_now_arr: np.ndarray,
    has_vis_arr: np.ndarray,
    reqs_df: pd.DataFrame,
    sessions_df: pd.DataFrame,
    sid_to_pid: Dict[str, str],
    rf_n_jobs: Optional[int] = None,
) -> Dict:
    from sklearn.model_selection import GroupKFold

    t0 = time.time()
    g_samples = df["participant_code"].astype(str).to_numpy()
    te_mask = g_samples == p_test
    tr_mask = ~te_mask

    tr_df = df.loc[tr_mask].reset_index(drop=True)
    te_df = df.loc[te_mask].reset_index(drop=True)
    tr_tui_now, te_tui_now = is_tui_now_arr[tr_mask], is_tui_now_arr[te_mask]
    tr_hid_now, te_hid_now = is_hid_now_arr[tr_mask], is_hid_now_arr[te_mask]
    tr_vis_ok, te_vis_ok = has_vis_arr[tr_mask], has_vis_arr[te_mask]

    tr_reqs = reqs_df[reqs_df["participant_code"].astype(str) != p_test].reset_index(drop=True)
    outer_train_sessions = sessions_df[sessions_df["participant_code"].astype(str) != p_test].copy()

    tr_parts = np.array(sorted(tr_df["participant_code"].astype(str).unique()))
    assert p_test not in tr_parts and len(tr_parts) == 21
    inner_part_folds = [
        (set(tr_parts[itr]), set(tr_parts[ite]))
        for itr, ite in GroupKFold(n_splits=INNER_FOLDS).split(tr_parts, groups=tr_parts)
    ]

    all_models = build_models(SEED)
    if rf_n_jobs is not None:
        all_models["RandomForest"].set_params(clf__n_jobs=rf_n_jobs)

    X_tr, y_tr, elig_tr = X_sub[tr_mask], y[tr_mask], elig[tr_mask]
    p_tr_arr = tr_df["participant_code"].astype(str).to_numpy()
    inner_oofs, inner_ll = {}, {}
    for m_name, m_base in all_models.items():
        in_oof = np.zeros((len(tr_df), len(CLASSES)), dtype=float)
        for tr_ps, te_ps in inner_part_folds:
            itr_m = np.isin(p_tr_arr, list(tr_ps)) & elig_tr
            ite_m = np.isin(p_tr_arr, list(te_ps))
            clf = clone(m_base).fit(X_tr[itr_m], y_tr[itr_m])
            in_oof[ite_m] = align_proba(clf, X_tr[ite_m])
        pe_in = np.clip(in_oof[elig_tr], 1e-6, 1.0)
        pe_in /= pe_in.sum(axis=1, keepdims=True)
        inner_oofs[m_name] = in_oof
        inner_ll[m_name] = float(log_loss(y_tr[elig_tr], pe_in, labels=ALL_LABELS))

    sel_model = min(inner_ll.keys(), key=lambda k: inner_ll[k])
    sel_in_oof = inner_oofs[sel_model]

    th_summaries = {
        th: simulate_prewarms(
            tr_reqs,
            probs_to_prewarms_causal(tr_df, sel_in_oof, tr_tui_now, tr_hid_now, tr_vis_ok, "fixed", threshold=th),
            sessions_df=outer_train_sessions,
        )["summary"]
        for th in TH_GRID
    }
    best_th = max(TH_GRID, key=lambda th: score_summary(th_summaries[th], PRIMARY_W))

    lam_summaries = {
        lam: simulate_prewarms(
            tr_reqs,
            probs_to_prewarms_causal(tr_df, sel_in_oof, tr_tui_now, tr_hid_now, tr_vis_ok, "cost_aware", cost_lambda=lam),
            sessions_df=outer_train_sessions,
        )["summary"]
        for lam in LAM_GRID
    }
    best_lam = max(LAM_GRID, key=lambda l: score_summary(lam_summaries[l], PRIMARY_W))

    if sel_model == "RandomForest":
        best_th_rf = best_th
    else:
        rf_th_summaries = {
            th: simulate_prewarms(
                tr_reqs,
                probs_to_prewarms_causal(tr_df, inner_oofs["RandomForest"], tr_tui_now, tr_hid_now, tr_vis_ok, "fixed", threshold=th),
                sessions_df=outer_train_sessions,
            )["summary"]
            for th in TH_GRID
        }
        best_th_rf = max(TH_GRID, key=lambda th: score_summary(rf_th_summaries[th], PRIMARY_W))

    out_clf = clone(all_models[sel_model]).fit(X_tr[elig_tr], y_tr[elig_tr])
    te_probs = align_proba(out_clf, X_sub[te_mask])

    if sel_model == "RandomForest":
        te_probs_rf = te_probs
    else:
        rf_clf = clone(all_models["RandomForest"]).fit(X_tr[elig_tr], y_tr[elig_tr])
        te_probs_rf = align_proba(rf_clf, X_sub[te_mask])

    f_sel_pw = probs_to_prewarms_causal(te_df, te_probs, te_tui_now, te_hid_now, te_vis_ok, "fixed", threshold=best_th)
    f_ca_pw = probs_to_prewarms_causal(te_df, te_probs, te_tui_now, te_hid_now, te_vis_ok, "cost_aware", cost_lambda=best_lam)
    f_rf_pw = (
        f_sel_pw
        if sel_model == "RandomForest"
        else probs_to_prewarms_causal(te_df, te_probs_rf, te_tui_now, te_hid_now, te_vis_ok, "fixed", threshold=best_th_rf)
    )

    blocked_ts_by_sid = {}
    for sid_v, g_te in te_df.groupby("session_id", sort=False):
        idxs_te = g_te.index.to_numpy()
        blk = (te_tui_now[idxs_te] == 1) | (te_hid_now[idxs_te] == 1) | (te_vis_ok[idxs_te] == 0)
        blocked_ts_by_sid[str(sid_v)] = set(g_te["t_ms"].to_numpy(float)[blk])

    for d_pw in (f_sel_pw, f_ca_pw, f_rf_pw):
        for sid_k, pw_lst in d_pw.items():
            assert sid_to_pid[str(sid_k)] == p_test
            assert all(t_pw not in blocked_ts_by_sid.get(str(sid_k), set()) for t_pw, _, _ in pw_lst)

    elapsed_fold = round(time.time() - t0, 2)
    params = {
        "subset": subset_name,
        "participant": p_test,
        "selected_model": sel_model,
        "inner_logloss": {k: round(v, 4) for k, v in inner_ll.items()},
        "ml_fixed_th": best_th,
        "ml_ca_lam": best_lam,
        "rf_fixed_th": best_th_rf,
        "elapsed_s": elapsed_fold,
    }
    return {
        "params": params,
        "te_probs": te_probs,
        "te_probs_rf": te_probs_rf,
        "pws_selected": {sid: [list(x) for x in lst] for sid, lst in f_sel_pw.items()},
        "pws_ca": {sid: [list(x) for x in lst] for sid, lst in f_ca_pw.items()},
        "pws_rf": {sid: [list(x) for x in lst] for sid, lst in f_rf_pw.items()},
    }


def _worker_run_and_save_fold(p_test: str) -> Dict:
    w = _G_WORKER
    subset_name = w["subset_name"]
    sub_ckpt_dir = os.path.join(CKPT_DIR, subset_name)
    os.makedirs(sub_ckpt_dir, exist_ok=True)
    ckpt_npz = os.path.join(sub_ckpt_dir, f"fold_{p_test}.npz")
    ckpt_json = os.path.join(sub_ckpt_dir, f"fold_{p_test}.json")

    if os.path.exists(ckpt_npz) and os.path.exists(ckpt_json):
        with open(ckpt_json, "r", encoding="utf-8") as f:
            rec = json.load(f)
        if rec.get("subset") == subset_name and rec.get("participant") == p_test and rec.get("sklearn_version") == sklearn.__version__:
            return {"status": "resumed", "params": rec["params"]}

    res = _run_single_fold_core(
        subset_name=subset_name,
        p_test=p_test,
        X_sub=w["X_sub"],
        y=w["y"],
        elig=w["elig"],
        df=w["df"],
        is_tui_now_arr=w["is_tui_now_arr"],
        is_hid_now_arr=w["is_hid_now_arr"],
        has_vis_arr=w["has_vis_arr"],
        reqs_df=w["reqs_df"],
        sessions_df=w["sessions_df"],
        sid_to_pid=w["sid_to_pid"],
        rf_n_jobs=w["rf_n_jobs"],
    )

    tmp_npz = ckpt_npz + f".tmp.{os.getpid()}.npz"
    np.savez_compressed(tmp_npz, te_probs=res["te_probs"], te_probs_rf=res["te_probs_rf"])
    os.replace(tmp_npz, ckpt_npz)

    tmp_json = ckpt_json + f".tmp.{os.getpid()}"
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "subset": subset_name,
                "participant": p_test,
                "sklearn_version": sklearn.__version__,
                "params": res["params"],
                "pws_selected": res["pws_selected"],
                "pws_ca": res["pws_ca"],
                "pws_rf": res["pws_rf"],
            },
            f,
        )
    os.replace(tmp_json, ckpt_json)
    return {"status": "computed", "params": res["params"]}


def run_parity_check(rf_n_jobs: int = 2) -> None:
    """Verify exact reproducibility of a single frozen ContextOnly fold."""
    data = build_extended_dataset()
    df = data["df"]
    fcols = data["fcols"]
    _, frozen_subsets = build_feature_groups(fcols)
    ctx_cols = frozen_subsets["ContextOnly"]
    cidx = [fcols.index(c) for c in ctx_cols]
    X_sub = df[fcols].to_numpy(float)[:, cidx]
    y = df["next_target_fn"].astype(str).map(CLS_TO_IDX).fillna(-1).to_numpy(dtype=int)

    parity_pid = os.environ.get("PARITY_FOLD_ID") or sorted(data["sessions_df"]["participant_code"].astype(str).unique())[0]
    res = _run_single_fold_core(
        subset_name="ContextOnly_ParityCheck",
        p_test=parity_pid,
        X_sub=X_sub,
        y=y,
        elig=data["elig"],
        df=df,
        is_tui_now_arr=data["is_tui_now_arr"],
        is_hid_now_arr=data["is_hid_now_arr"],
        has_vis_arr=data["has_vis_arr"],
        reqs_df=data["reqs_df"],
        sessions_df=data["sessions_df"],
        sid_to_pid=data["sid_to_pid"],
        rf_n_jobs=rf_n_jobs,
    )

    ref_json = json.load(open(os.path.join(ABL_DIR, "checkpoints", "ContextOnly", f"fold_{parity_pid}.json"), "r", encoding="utf-8"))
    ref_npz = np.load(os.path.join(ABL_DIR, "checkpoints", "ContextOnly", f"fold_{parity_pid}.npz"))

    diff_sel = float(np.max(np.abs(res["te_probs"] - ref_npz["te_probs"])))
    diff_rf = float(np.max(np.abs(res["te_probs_rf"] - ref_npz["te_probs_rf"])))
    p_new, p_ref = res["params"], ref_json["params"]
    ll_diffs = {k: round(abs(p_new["inner_logloss"][k] - p_ref["inner_logloss"][k]), 6) for k in p_ref["inner_logloss"]}

    report = {
        "rf_n_jobs": rf_n_jobs,
        "selected_model_match": p_new["selected_model"] == p_ref["selected_model"],
        "selected_model_new": p_new["selected_model"],
        "selected_model_ref": p_ref["selected_model"],
        "ml_fixed_th_match": p_new["ml_fixed_th"] == p_ref["ml_fixed_th"],
        "rf_fixed_th_match": p_new["rf_fixed_th"] == p_ref["rf_fixed_th"],
        "max_abs_te_probs_diff": diff_sel,
        "max_abs_te_probs_rf_diff": diff_rf,
        "inner_logloss_abs_diffs": ll_diffs,
        "elapsed_s": p_new["elapsed_s"],
        "status": "PASS" if (p_new["selected_model"] == p_ref["selected_model"] and diff_sel < 1e-5 and diff_rf < 1e-5) else "WARN",
    }
    print("[Parity Check]", json.dumps(report, indent=2))
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "parity_check.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


def assemble_subset_predictions(subset_name: str, data: Dict, ckpt_base: str) -> Dict:
    df = data["df"]
    elig = data["elig"]
    y = df["next_target_fn"].astype(str).map(CLS_TO_IDX).fillna(-1).to_numpy(dtype=int)
    g_samples = df["participant_code"].astype(str).to_numpy()
    participants = sorted(df["participant_code"].astype(str).unique())
    sub_ckpt_dir = os.path.join(ckpt_base, subset_name)

    oof_selected = np.zeros((len(df), len(CLASSES)), dtype=float)
    oof_rf_ref = np.zeros((len(df), len(CLASSES)), dtype=float)
    pws_selected, pws_ca, pws_rf = {}, {}, {}
    fold_rows = []

    for p_test in participants:
        ckpt_npz = os.path.join(sub_ckpt_dir, f"fold_{p_test}.npz")
        ckpt_json = os.path.join(sub_ckpt_dir, f"fold_{p_test}.json")
        assert os.path.exists(ckpt_npz) and os.path.exists(ckpt_json), f"Missing checkpoint {subset_name} {p_test}"
        with open(ckpt_json, "r", encoding="utf-8") as f:
            rec = json.load(f)
        npz = np.load(ckpt_npz)
        te_mask = g_samples == p_test
        oof_selected[te_mask] = npz["te_probs"]
        oof_rf_ref[te_mask] = npz["te_probs_rf"]
        for sid, lst in rec["pws_selected"].items():
            pws_selected[str(sid)] = [tuple(x) for x in lst]
        for sid, lst in rec.get("pws_ca", {}).items():
            pws_ca[str(sid)] = [tuple(x) for x in lst]
        for sid, lst in rec["pws_rf"].items():
            pws_rf[str(sid)] = [tuple(x) for x in lst]

        r = rec["params"]
        ll_d = r["inner_logloss"]
        fold_rows.append(
            {
                "subset": subset_name,
                "participant": r["participant"],
                "selected_model": r["selected_model"],
                "inner_ll_LogisticRegression": ll_d["LogisticRegression"],
                "inner_ll_RandomForest": ll_d["RandomForest"],
                "inner_ll_HistGradientBoosting": ll_d["HistGradientBoosting"],
                "inner_ll_MLP": ll_d["MLP"],
                "ml_fixed_th": r["ml_fixed_th"],
                "ml_ca_lam": r.get("ml_ca_lam", np.nan),
                "rf_fixed_th": r["rf_fixed_th"],
                "elapsed_s": r.get("elapsed_s", np.nan),
            }
        )

    expected_sids = set(data["reqs_df"]["session_id"].astype(str).unique())
    assert set(pws_selected) == expected_sids
    assert set(pws_rf) == expected_sids
    return {
        "oof_selected": oof_selected,
        "oof_rf_ref": oof_rf_ref,
        "pws_selected": pws_selected,
        "pws_ca": pws_ca,
        "pws_rf": pws_rf,
        "fold_df": pd.DataFrame(fold_rows),
        "elig": elig,
        "y": y,
    }


def run_subset(subset_name: str, workers: int = 4, rf_n_jobs: int = 2) -> None:
    assert sklearn.__version__ == "1.6.1"
    data = build_extended_dataset()
    save_subset_definitions(data)
    df = data["df"]
    participants = sorted(df["participant_code"].astype(str).unique())
    scols = data["subsets"][subset_name]

    os.makedirs(os.path.join(CKPT_DIR, subset_name), exist_ok=True)
    os.makedirs(PRED_DIR, exist_ok=True)

    print(f"=== Running {subset_name} ({len(scols)} features) | 22 folds | workers={workers}, rf_n_jobs={rf_n_jobs} ===", flush=True)
    t0 = time.time()
    if workers <= 1:
        _init_fold_worker(subset_name, scols, rf_n_jobs)
        for i, p in enumerate(participants, 1):
            out = _worker_run_and_save_fold(p)
            pr = out["params"]
            print(
                f"  [{i:2d}/22] {p} | {out['status']:8s} | sel={pr['selected_model']:20s} | "
                f"th={pr['ml_fixed_th']:.2f} | rf_th={pr['rf_fixed_th']:.2f} | {pr['elapsed_s']:.1f}s",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_fold_worker, initargs=(subset_name, scols, rf_n_jobs)) as ex:
            fut_map = {ex.submit(_worker_run_and_save_fold, p): p for p in participants}
            done_cnt = 0
            for fut in as_completed(fut_map):
                p = fut_map[fut]
                out = fut.result()
                done_cnt += 1
                pr = out["params"]
                print(
                    f"  [{done_cnt:2d}/22] {p} | {out['status']:8s} | sel={pr['selected_model']:20s} | "
                    f"th={pr['ml_fixed_th']:.2f} | rf_th={pr['rf_fixed_th']:.2f} | {pr['elapsed_s']:.1f}s",
                    flush=True,
                )

    loaded = assemble_subset_predictions(subset_name, data, CKPT_DIR)
    oof_out = os.path.join(PRED_DIR, f"oof_{subset_name}.npz")
    np.savez_compressed(
        oof_out,
        oof_selected=loaded["oof_selected"],
        oof_rf_ref=loaded["oof_rf_ref"],
        elig_mask=loaded["elig"],
        y_true=loaded["y"],
        participant_code=df["participant_code"].astype(str).to_numpy(),
        session_id=df["session_id"].astype(str).to_numpy(),
        t_ms=df["t_ms"].to_numpy(float),
    )
    loaded["fold_df"].to_csv(os.path.join(PRED_DIR, f"fold_selection_{subset_name}.csv"), index=False)
    print(f"[DONE] {subset_name} finished in {time.time() - t0:.1f}s", flush=True)


def evaluate_method_all_layers(
    method_name: str,
    variant_label: str,
    n_features: int,
    pws_by_sid: Dict[str, List[Tuple[float, str, float]]],
    oof_probs: Optional[np.ndarray],
    fold_df: Optional[pd.DataFrame],
    data: Dict,
    save_artifacts: bool = True,
) -> Tuple[Dict, pd.DataFrame]:
    """Evaluate OOF probabilistic, Strict-5s, Operational 90s, and Operational 15s (Full Replay)."""
    df = data["df"]
    elig = data["elig"]
    reqs_df = data["reqs_df"]
    sessions_df = data["sessions_df"]
    y = df["next_target_fn"].astype(str).map(CLS_TO_IDX).fillna(-1).to_numpy(dtype=int)
    g_samples = df["participant_code"].astype(str).to_numpy()
    participants = sorted(df["participant_code"].astype(str).unique())

    has_prob = oof_probs is not None
    prob_m = compute_prob_metrics(y, oof_probs, elig) if has_prob else {
        "n_elig": int(elig.sum()), "top1_acc": np.nan, "macro_f1_9cls": np.nan, "macro_f1_8fns": np.nan,
        "macro_ovr_ap_9cls": np.nan, "macro_ovr_ap_8fns": np.nan, "log_loss_clip1e6": np.nan, "log_loss_raw": np.nan,
        "n_exact_zero_p_true": np.nan, "multiclass_brier": np.nan, "multiclass_brier_raw": np.nan,
        "top_label_ece_15bins": np.nan, "mean_8fn_ovr_ece_15bins": np.nan,
    }

    sim90 = simulate_prewarms(reqs_df, pws_by_sid, sessions_df=sessions_df, keep_alive_ms=90000.0, enforce_slots=True, max_warm=2)
    sim15 = simulate_prewarms(reqs_df, pws_by_sid, sessions_df=sessions_df, keep_alive_ms=15000.0, enforce_slots=True, max_warm=2)

    if save_artifacts:
        os.makedirs(PRED_DIR, exist_ok=True)
        tag = f"{method_name}_{variant_label}"
        sim90["hits"].to_csv(os.path.join(PRED_DIR, f"hits_{tag}_ka90s.csv"), index=False)
        sim90["issues"].to_csv(os.path.join(PRED_DIR, f"issues_{tag}_ka90s.csv"), index=False)
        sim15["hits"].to_csv(os.path.join(PRED_DIR, f"hits_{tag}_ka15s.csv"), index=False)
        sim15["issues"].to_csv(os.path.join(PRED_DIR, f"issues_{tag}_ka15s.csv"), index=False)

    s5_m, req_cov_df, p_acc_counts = evaluate_strict_5s_v21(pws_by_sid, sim90, data)

    def summarize_ka(sim_res: Dict) -> Tuple[Dict, pd.DataFrame]:
        op_m = dict(sim_res["summary"])
        hits_df = sim_res["hits"]
        cold_df = hits_df[hits_df["already_warm"] == 0]
        cold_hits = cold_df[cold_df["hit_type"].isin(["full", "partial"])]
        op_m["p95_js_floor_ms"] = js_floor_quantile(cold_df["policy_latency_ms"], 0.95)
        op_m["median_hit_lead_ms"] = round(float(cold_hits["lead_ms"].median()), 1) if len(cold_hits) else np.nan
        return op_m, cold_df

    op90, cold90 = summarize_ka(sim90)
    op15, cold15 = summarize_ka(sim15)

    first_smp_by_sid = df.groupby("session_id")["t_ms"].min().to_dict()
    cold90_no_smp = np.array([int(rt < first_smp_by_sid[str(sid)]) for sid, rt in zip(cold90["session_id"], cold90["request_t_ms"])])

    p_rows = []
    fold_lookup = fold_df.set_index("participant").to_dict("index") if fold_df is not None else {}
    for p_code in participants:
        if has_prob:
            pm_elig = (g_samples == p_code) & elig
            p_prob = compute_prob_metrics(y, oof_probs, pm_elig)
        else:
            p_prob = {"n_elig": int(((g_samples == p_code) & elig).sum()), "top1_acc": np.nan, "macro_f1_8fns": np.nan, "log_loss_clip1e6": np.nan}

        pc90 = cold90[cold90["participant_code"].astype(str) == p_code]
        pi90 = sim90["issues"][sim90["issues"]["participant_code"].astype(str) == p_code] if len(sim90["issues"]) else sim90["issues"]
        pc15 = cold15[cold15["participant_code"].astype(str) == p_code]
        pi15 = sim15["issues"][sim15["issues"]["participant_code"].astype(str) == p_code] if len(sim15["issues"]) else sim15["issues"]
        p_cov = req_cov_df[req_cov_df["participant_code"].astype(str) == p_code]
        acc_p = p_acc_counts[p_code]

        n90, n15 = len(pc90), len(pc15)
        h90 = int(pc90["hit_type"].isin(["full", "partial"]).sum())
        h15 = int(pc15["hit_type"].isin(["full", "partial"]).sum())
        it90, it15 = len(pi90), len(pi15)
        ih90 = int((pi90["hit"] == 1).sum()) if it90 else 0
        ih15 = int((pi15["hit"] == 1).sum()) if it15 else 0
        iw90 = int((pi90["wasted"] == 1).sum()) if it90 else 0
        iw15 = int((pi15["wasted"] == 1).sum()) if it15 else 0

        fr = fold_lookup.get(p_code, {})
        sel_m = "DOM_Hover_Heuristic" if method_name == "DOM_Hover_Only" else ("RandomForest" if variant_label == "RF_Only" else fr.get("selected_model", ""))
        th_val = fr.get("selected_t_hover_ms", 0.0) if method_name == "DOM_Hover_Only" else (fr.get("rf_fixed_th", np.nan) if variant_label == "RF_Only" else fr.get("ml_fixed_th", np.nan))

        p_rows.append(
            {
                "subset": method_name,
                "variant": variant_label,
                "participant_code": p_code,
                "n_elig": p_prob["n_elig"],
                "selected_model": sel_m,
                "threshold": th_val,
                "top1_acc": p_prob["top1_acc"],
                "macro_f1_8fns": p_prob["macro_f1_8fns"],
                "log_loss_clip1e6": p_prob["log_loss_clip1e6"],
                "raw_5s_cold_coverage_pct": pct(int(p_cov["has_raw_elig"].sum()) if len(p_cov) else 0, n90),
                "acc_strict_next_5s_cold_recall_pct": pct(acc_p["acc_next_5s_cold"], n90),
                "op_90s_cold_requests": n90,
                "op_90s_cold_hits": h90,
                "op_90s_full_hits": int((pc90["hit_type"] == "full").sum()),
                "op_90s_partial_hits": int((pc90["hit_type"] == "partial").sum()),
                "op_90s_cold_recall_pct": pct(h90, n90),
                "op_90s_issues_total": it90,
                "op_90s_issues_wasted": iw90,
                "op_90s_precision_pct": pct(ih90, it90),
                "op_90s_mean_saved_ms": round(float(pc90["saved_ms"].mean()), 2) if n90 else 0.0,
                "op_90s_total_prewarm_mb_s": round(float(pi90["total_prewarm_mb_s"].sum()), 1) if it90 else 0.0,
                "op_15s_cold_requests": n15,
                "op_15s_cold_hits": h15,
                "op_15s_full_hits": int((pc15["hit_type"] == "full").sum()),
                "op_15s_partial_hits": int((pc15["hit_type"] == "partial").sum()),
                "op_15s_cold_recall_pct": pct(h15, n15),
                "op_15s_issues_total": it15,
                "op_15s_issues_wasted": iw15,
                "op_15s_precision_pct": pct(ih15, it15),
                "op_15s_mean_saved_ms": round(float(pc15["saved_ms"].mean()), 2) if n15 else 0.0,
                "op_15s_total_prewarm_mb_s": round(float(pi15["total_prewarm_mb_s"].sum()), 1) if it15 else 0.0,
            }
        )
    p_df = pd.DataFrame(p_rows)

    if method_name == "DOM_Hover_Only":
        model_counts = {"DOM_Hover_Heuristic_T0": 22}
        th_med = 0.0
    elif variant_label == "RF_Only":
        model_counts = {"RandomForest": 22}
        th_med = round(float(fold_df["rf_fixed_th"].median()), 3)
    else:
        model_counts = fold_df["selected_model"].value_counts().to_dict()
        th_med = round(float(fold_df["ml_fixed_th"].median()), 3)

    agg_row = {
        "subset": method_name,
        "variant": variant_label,
        "is_frozen_control": int(method_name not in TARGET_SUBSETS),
        "n_features": n_features,
        "selected_models_22folds": json.dumps(model_counts),
        "th_median": th_med,
        **{f"prob_{k}": v for k, v in prob_m.items()},
        **{f"s5_{k}": v for k, v in s5_m.items()},
        **{f"op90_{k}": v for k, v in op90.items()},
        **{f"op15_{k}": v for k, v in op15.items()},
    }
    return agg_row, p_df


def run_paired_stats_table(p_df: pd.DataFrame, variant_label: str) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    metrics_spec_all = [
        ("log_loss_clip1e6", "nats", "lower_better"),
        ("macro_f1_8fns", "score", "higher_better"),
        ("acc_strict_next_5s_cold_recall_pct", "pp", "higher_better"),
        ("op_90s_mean_saved_ms", "ms", "higher_better"),
        ("op_90s_cold_recall_pct", "pp", "higher_better"),
        ("op_15s_mean_saved_ms", "ms", "higher_better"),
        ("op_15s_cold_recall_pct", "pp", "higher_better"),
    ]

    with open(os.path.join(OUT_DIR, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    families = cfg["statistical_design"]["families"]

    sub_df = p_df[(p_df["variant"] == variant_label) | (p_df["subset"] == "DOM_Hover_Only")].copy()
    rows = []

    for fam_name, pairs in families.items():
        m_comp = len(pairs)
        for metric_col, unit, direction in metrics_spec_all:
            fam_rows = []
            raw_ps = []
            for sub_a, sub_b in pairs:
                if "DOM_Hover_Only" in (sub_a, sub_b) and metric_col in ("log_loss_clip1e6", "macro_f1_8fns"):
                    continue
                sa = sub_df[sub_df["subset"] == sub_a].set_index("participant_code")[metric_col]
                sb = sub_df[sub_df["subset"] == sub_b].set_index("participant_code")[metric_col]
                users = sorted(sa.index)
                assert len(users) == 22
                diff = (sa.loc[users] - sb.loc[users]).to_numpy(float)
                p2 = 1.0 if np.all(diff == 0.0) else float(wilcoxon(diff, alternative="two-sided")[1])
                boots = [rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(5000)]
                ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
                nz = diff[diff != 0.0]
                if len(nz):
                    ranks = rankdata(np.abs(nz))
                    w_pos = float(np.sum(ranks[nz > 0]))
                    w_neg = float(np.sum(ranks[nz < 0]))
                    r_rb = (w_pos - w_neg) / (w_pos + w_neg)
                else:
                    r_rb = 0.0
                sd = float(np.std(diff, ddof=1))
                d_z = float(np.mean(diff) / sd) if sd > 0 else 0.0

                n_a = int((diff > 0).sum()) if direction == "higher_better" else int((diff < 0).sum())
                n_b = int((diff < 0).sum()) if direction == "higher_better" else int((diff > 0).sum())
                n_t = int((diff == 0).sum())

                raw_ps.append(p2)
                fam_rows.append(
                    {
                        "variant_family": variant_label,
                        "family": fam_name,
                        "comparison": f"{sub_a} minus {sub_b}",
                        "subset_A": sub_a,
                        "subset_B": sub_b,
                        "metric": metric_col,
                        "unit": unit,
                        "direction": direction,
                        "n_participants": 22,
                        "A_better_count": n_a,
                        "tied_count": n_t,
                        "B_better_count": n_b,
                        "mean_diff_A_minus_B": round(float(diff.mean()), 4),
                        "sd_diff": round(sd, 4),
                        "median_diff_A_minus_B": round(float(np.median(diff)), 4),
                        "ci95_lo": round(float(ci_lo), 4),
                        "ci95_hi": round(float(ci_hi), 4),
                        "rank_biserial_r": round(float(r_rb), 4),
                        "cohens_dz": round(float(d_z), 4),
                        "wilcoxon_2sided_p": round(p2, 6),
                    }
                )
            if fam_rows:
                # Adjust within this metric & family using exact evaluated comparison count m_eff
                m_eff = len(raw_ps)
                holm_ps = holm_bonferroni(np.asarray(raw_ps, dtype=float))
                for idx_r, r in enumerate(fam_rows):
                    r["m_comparisons"] = m_eff
                    r["bonferroni_p"] = round(min(1.0, float(raw_ps[idx_r]) * m_eff), 6)
                    r["holm_bonferroni_p"] = round(float(holm_ps[idx_r]), 6)
                    r["sig_raw_0_05"] = bool(r["wilcoxon_2sided_p"] < 0.05)
                    r["sig_holm_0_05"] = bool(r["holm_bonferroni_p"] < 0.05)
                    rows.append(r)

    return pd.DataFrame(rows)


def finalize_all() -> None:
    assert sklearn.__version__ == "1.6.1"
    ro_dir = os.environ.get("VERIFY_READONLY_DIR", "")
    ta_before = count_files_under(ro_dir) if ro_dir else 0
    abl_before = count_files_under(ABL_DIR)
    dom_man_before = sha256_file(os.path.join(DOM_DIR, "SHA256_MANIFEST.json"))
    ka_man_before = sha256_file(os.path.join(KA_DIR, "SHA256_MANIFEST.json"))

    data = build_extended_dataset()
    save_subset_definitions(data)
    all_sids = sorted(data["reqs_df"]["session_id"].astype(str).unique().tolist())

    agg_rows, p_dfs, per_fold_list = [], [], []

    # 1. Load 4 newly executed subsets (88 outer folds)
    for sub in TARGET_SUBSETS:
        loaded = assemble_subset_predictions(sub, data, CKPT_DIR)
        assert len(loaded["fold_df"]) == 22
        per_fold_list.append(loaded["fold_df"])
        nf = len(data["subsets"][sub])

        for variant_label, oof_arr, pws_dict in [
            ("SelectedML", loaded["oof_selected"], loaded["pws_selected"]),
            ("RF_Only", loaded["oof_rf_ref"], loaded["pws_rf"]),
        ]:
            agg_r, p_d = evaluate_method_all_layers(sub, variant_label, nf, pws_dict, oof_arr, loaded["fold_df"], data, save_artifacts=True)
            agg_rows.append(agg_r)
            p_dfs.append(p_d)

    # 2. Load frozen ML controls from ablation_audit_sk161 (read-only)
    _, frozen_subsets = build_feature_groups(data["fcols"])
    for ctrl in FROZEN_ML_CONTROLS:
        loaded = assemble_subset_predictions(ctrl, data, os.path.join(ABL_DIR, "checkpoints"))
        nf = len(frozen_subsets[ctrl])
        agg_r, p_d = evaluate_method_all_layers(ctrl, "SelectedML", nf, loaded["pws_selected"], loaded["oof_selected"], loaded["fold_df"], data, save_artifacts=False)
        agg_rows.append(agg_r)
        p_dfs.append(p_d)

        has_diff = not np.allclose(loaded["oof_rf_ref"], loaded["oof_selected"]) or (loaded["fold_df"]["selected_model"] != "RandomForest").any()
        if has_diff:
            agg_r2, p_d2 = evaluate_method_all_layers(ctrl, "RF_Only", nf, loaded["pws_rf"], loaded["oof_rf_ref"], loaded["fold_df"], data, save_artifacts=False)
            agg_rows.append(agg_r2)
            p_dfs.append(p_d2)
        else:
            # Copy identical RF rows cleanly with variant="RF_Only" for clean RF_Only statistical table slicing
            agg_copy = dict(agg_r)
            agg_copy["variant"] = "RF_Only"
            p_copy = p_d.copy()
            p_copy["variant"] = "RF_Only"
            agg_rows.append(agg_copy)
            p_dfs.append(p_copy)

    # 3. Load frozen DOM_Hover_Only heuristic (Stage 1 Step 3)
    import glob
    dh_pws: Dict[str, List[Tuple[float, str, float]]] = {sid: [] for sid in all_sids}
    for cf in sorted(glob.glob(os.path.join(DOM_DIR, "decision_traces", "fold_*_candidates.csv"))):
        cdf = pd.read_csv(cf)
        for sid, g in cdf.groupby("session_id", sort=False):
            dh_pws[str(sid)] = list(zip(pd.to_numeric(g["t_ms"]).to_numpy(float), g["fn"].astype(str).to_numpy(), pd.to_numeric(g["dom_hover_ms"]).to_numpy(float)))
    dh_agg, dh_p = evaluate_method_all_layers("DOM_Hover_Only", "Heuristic", 1, dh_pws, None, None, data, save_artifacts=False)
    agg_rows.append(dh_agg)
    p_dfs.append(dh_p)

    per_fold_df = pd.concat(per_fold_list, ignore_index=True)
    assert len(per_fold_df) == 88
    per_fold_df.to_csv(os.path.join(OUT_DIR, "per_fold_selected_models.csv"), index=False)

    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(os.path.join(OUT_DIR, "aggregate_metrics.csv"), index=False)

    p_all_df = pd.concat(p_dfs, ignore_index=True)
    p_all_df.to_csv(os.path.join(OUT_DIR, "per_participant_metrics.csv"), index=False)

    stats_sel = run_paired_stats_table(p_all_df, "SelectedML")
    stats_rf = run_paired_stats_table(p_all_df, "RF_Only")
    stats_sel.to_csv(os.path.join(OUT_DIR, "statistical_comparisons_selected_ml.csv"), index=False)
    stats_rf.to_csv(os.path.join(OUT_DIR, "statistical_comparisons_rf_only.csv"), index=False)

    # Parity assertion vs ablation_audit_sk161 Full_99 & KA Step 4 15s/90s
    ka_ref_full = pd.read_csv(os.path.join(KA_DIR, "aggregate_full_replay.csv"))
    f99_90_ref = float(ka_ref_full[(ka_ref_full["keep_alive_s"] == 90) & (ka_ref_full["method"] == "Full_99_RF")].iloc[0]["mean_saved_per_cold_ms"])
    f99_15_ref = float(ka_ref_full[(ka_ref_full["keep_alive_s"] == 15) & (ka_ref_full["method"] == "Full_99_RF")].iloc[0]["mean_saved_per_cold_ms"])
    f99_row = agg_df[(agg_df["subset"] == "Full_99") & (agg_df["variant"] == "SelectedML")].iloc[0]
    assert abs(float(f99_row["op90_mean_saved_per_cold_ms"]) - f99_90_ref) <= 0.1
    assert abs(float(f99_row["op15_mean_saved_per_cold_ms"]) - f99_15_ref) <= 0.1

    ta_after = count_files_under(ro_dir) if ro_dir else 0
    abl_after = count_files_under(ABL_DIR)
    if ro_dir:
        assert ta_before == ta_after
    assert abl_before == abl_after == 357
    assert sha256_file(os.path.join(DOM_DIR, "SHA256_MANIFEST.json")) == dom_man_before
    assert sha256_file(os.path.join(KA_DIR, "SHA256_MANIFEST.json")) == ka_man_before

    checks = {
        "python_version": sys.version.split()[0],
        "sklearn_version": sklearn.__version__,
        "n_eligible_samples": int(data["elig"].sum()),
        "n_requests": int(len(data["reqs_df"])),
        "pure_dom_hover_mapped_eligible_samples": data["pure_dom_hover_mapped_elig"],
        "dom_hover_ms_log_max_diff": data["dom_hover_ms_log_max_diff"],
        "outer_folds_completed": int(len(per_fold_df)),
        "expected_outer_folds": 88,
        "full99_ka90_parity_diff_ms": round(abs(float(f99_row["op90_mean_saved_per_cold_ms"]) - f99_90_ref), 4),
        "full99_ka15_parity_diff_ms": round(abs(float(f99_row["op15_mean_saved_per_cold_ms"]) - f99_15_ref), 4),
        "protected_ta_delivery_files": ta_after,
        "protected_ablation_sk161_files": abl_after,
        "prior_manifests_unchanged": True,
        "verdict": "PASS",
    }
    with open(os.path.join(OUT_DIR, "validation_checks.json"), "w", encoding="utf-8") as f:
        json.dump(checks, f, indent=2)
    print("[FINALIZE OK]", json.dumps(checks, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--parity-check", action="store_true")
    parser.add_argument("--subset", type=str, choices=TARGET_SUBSETS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rf-n-jobs", type=int, default=2)
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()

    if args.prepare:
        data = build_extended_dataset()
        save_subset_definitions(data)
        print("[PREPARE OK] subsets:", {k: len(v) for k, v in data["subsets"].items()})
    if args.parity_check:
        run_parity_check(rf_n_jobs=args.rf_n_jobs)
    if args.subset:
        run_subset(args.subset, workers=args.workers, rf_n_jobs=args.rf_n_jobs)
    if args.finalize:
        finalize_all()


if __name__ == "__main__":
    main()
