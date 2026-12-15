#!/usr/bin/env python3
"""
Independent End-to-End Feature-Group Ablation Rerun (scikit-learn==1.6.1 Parity)
Exact replication of Untitled1.ipynb Cell 13 (v3.4.1-boundary-clean) + v2.1 strict-5s separation.
Strictly read-only with respect to original data, code, and manuscript.
Outputs are written to ABLATION_OUT_DIR (default: ../../experiments/feature_ablation).
"""

import argparse
from bisect import bisect_right
import hashlib
import json
import os
import platform
import re
import shlex
import sys
import time
import warnings
import zipfile

import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon
import sklearn
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
)
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore", category=UserWarning)

# ==============================================================================
# 0. PATHS & IMMUTABLE CONFIGURATION
# ==============================================================================
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
OUT_DIR = os.environ.get("PROCESSED_DATA_DIR", os.path.join(REPO_ROOT, "data", "processed_dataset"))
ML_ROOT = os.environ.get("ML_ROOT", os.path.join(REPO_ROOT, "ml", "source"))
AUDIT_DIR = os.environ.get("ABLATION_OUT_DIR", os.path.join(REPO_ROOT, "experiments", "feature_ablation"))
CKPT_DIR = os.path.join(AUDIT_DIR, "checkpoints")
PRED_DIR = os.path.join(AUDIT_DIR, "predictions")
OFFICIAL_ZIP = os.environ.get("OFFICIAL_ZIP", "")
SOURCE_ZIP = os.environ.get("SOURCE_ZIP", "")
PRIOR_SK180_JSON = os.environ.get("PRIOR_SK180_JSON", "")

if ML_ROOT not in sys.path:
    sys.path.insert(0, ML_ROOT)

from ml.config import (  # noqa: E402
    CLASSES,
    COLD_START_MS,
    DEFAULT_KEEP_ALIVE_MS,
    DEFAULT_MAX_WARM,
    FUNCTION_MEMORY_MB,
    FUNCTIONS,
)
from ml.features import build_feature_matrix  # noqa: E402
from ml.simulator import (  # noqa: E402
    apply_slot_constraints,
    load_requests_from_out,
    simulate_prewarms,
    summarize_simulation,
)
from ml.train_eval import CLS_TO_IDX, build_models  # noqa: E402

TASK_UI_IDS = {"task-done", "free-go", "free-skip", "free-end"}
TASKBAR_BANNER_ID = "taskbar-banner"
DEDUP_WINDOW_MS = 300.0
HORIZON_MS_EXPECTED = 5000.0
STRICT_FUTURE_GT = True
INNER_FOLDS = 3
PRIMARY_W = 4.0
TH_GRID = [0.05, 0.08, 0.12, 0.18, 0.25, 0.30, 0.35, 0.42, 0.50]
LAM_GRID = [0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.045, 0.06, 0.08, 0.12]
ALL_LABELS = list(range(len(CLASSES)))
SEED = 42

SUBSET_ORDER = [
    "Full_99",
    "NoKinematics",
    "Pointer_DOM_Hover_NoContext",
    "AllPointer_DOM_Hover_NoContext",
    "ContextOnly",
    "RouteAppOnly",
    "PurePointerKinematics_Position",
]

PRIOR_SK180_ALIASES = {
    "Full_99": "Full_99",
    "NoKinematics": "Static_Pos_DOM_Hover_Context_NoKinematics_60",
    "Pointer_DOM_Hover_NoContext": "Pointer_DOM_Static_Hover_NoKinematics_NoContext_39",
    "AllPointer_DOM_Hover_NoContext": "Pointer_DOM_NoContext_78",
    "ContextOnly": "Context_Only_21",
    "RouteAppOnly": "Route_App_Only_16",
    "PurePointerKinematics_Position": "Pure_Pointer_Kinematics_Pos_14",
}

SUBSET_DESCRIPTIONS = {
    "Full_99": "Complete 99-feature control configuration (all pointer kinematics, static DOM geometry, hover/dwell, and application/route/scroll/device context).",
    "NoKinematics": "Static position + static DOM geometry + hover/dwell + all context (60 features; excludes all 12 pointer-kinematics and 27 dynamic DOM-motion/approach features).",
    "Pointer_DOM_Hover_NoContext": "Static pointer position + static DOM geometry + hover/dwell only (39 features; removes both kinematics and context).",
    "AllPointer_DOM_Hover_NoContext": "All pointer kinematics, DOM geometry/motion, and hover/dwell features without application/route/scroll/device context (78 features).",
    "ContextOnly": "Route one-hot + app state (cart/form/search) + scroll + declared device only (21 features; no x/y, kinematics, DOM targets, or hover).",
    "RouteAppOnly": "Route one-hot + app state (cart/form/search) only (16 features; also removes scroll and device context).",
    "PurePointerKinematics_Position": "Raw pointer position (x_norm, y_norm) + pointer kinematics (14 features; no DOM target layout, hover, or context).",
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ==============================================================================
# 1. BOUNDARY-CLEAN DATASET & CAUSAL GATE RECONSTRUCTION (CELL 13 VERBATIM)
# ==============================================================================
def load_boundary_clean_dataset():
    sessions_df = pd.read_csv(os.path.join(OUT_DIR, "sessions.csv"))
    labeled_orig = pd.read_csv(os.path.join(OUT_DIR, "labeled.csv"))
    tmap_raw = pd.read_csv(os.path.join(OUT_DIR, "target_map.csv"))
    events_raw = pd.read_csv(os.path.join(OUT_DIR, "events.csv"))
    reqs_loaded_raw = load_requests_from_out(OUT_DIR)

    assert sessions_df["session_id"].astype(str).is_unique, "Duplicate session_id!"
    end_t_map = dict(
        zip(
            sessions_df["session_id"].astype(str),
            pd.to_numeric(sessions_df["duration_ms"], errors="coerce").astype(float),
        )
    )
    sid_to_pid = dict(
        zip(
            sessions_df["session_id"].astype(str),
            sessions_df["participant_code"].astype(str),
        )
    )

    # 1a. Verify 1-to-1 session_end
    se_ev = events_raw[events_raw["type"].astype(str) == "session_end"].copy()
    se_ev["session_id"] = se_ev["session_id"].astype(str)
    se_counts = se_ev.groupby("session_id").size()
    se_map = {str(s): float(g["t_ms"].iloc[0]) for s, g in se_ev.groupby("session_id", sort=False)}
    end_mismatches = [
        s for s in end_t_map
        if s not in se_map or not np.isclose(end_t_map[s], se_map[s], rtol=0.0, atol=1e-6)
    ]
    assert set(end_t_map) == set(se_map), "Session coverage mismatch with session_end!"
    assert (se_counts == 1).all(), "Expected exactly one session_end per session!"
    assert not end_mismatches, f"session_end mismatch: {end_mismatches}"

    # 1b. Strictly truncate events & target_map at t <= session_end
    events_raw["_sid"] = events_raw["session_id"].astype(str)
    events_raw["_t"] = pd.to_numeric(events_raw["t_ms"], errors="coerce")
    post_ev_cnt = int((events_raw["_t"] > events_raw["_sid"].map(end_t_map)).sum())
    events_clean = (
        events_raw[events_raw["_t"] <= events_raw["_sid"].map(end_t_map)]
        .drop(columns=["_sid", "_t"])
        .reset_index(drop=True)
    )
    assert post_ev_cnt == 209, f"Expected 209 post-session events removed, got {post_ev_cnt}"

    tmap_raw["session_id"] = tmap_raw["session_id"].astype(str)
    tmap_raw["t_ms"] = pd.to_numeric(tmap_raw["t_ms"], errors="coerce")
    tmap_clean = tmap_raw[tmap_raw["t_ms"] <= tmap_raw["session_id"].map(end_t_map)].reset_index(drop=True)

    # 1c. Reconstruct deduped fn_calls strictly from events_clean (expect 691)
    ev_fn = events_clean[events_clean["type"].astype(str) == "fn_call"].copy()
    ev_fn["_t_num"] = pd.to_numeric(ev_fn["t_ms"], errors="coerce")
    ev_fn["_seq_num"] = pd.to_numeric(ev_fn["seq"], errors="coerce")
    ev_fn["_fn_str"] = ev_fn["target_fn"].fillna("").astype(str).str.strip()
    ev_fn = ev_fn.sort_values(["session_id", "_t_num", "_seq_num"], kind="mergesort")

    recon_dedup_rows = []
    for sid, g in ev_fn.groupby("session_id", sort=False):
        sid_s = str(sid)
        prefix = sid_s[:8]
        last_by_fn, idx = {}, 0
        for pcode, t_val, fn_s in zip(
            g["participant_code"].astype(str),
            g["_t_num"].to_numpy(float),
            g["_fn_str"].to_numpy(),
        ):
            prev = last_by_fn.get(fn_s)
            if prev is not None and (t_val - prev[0]) <= DEDUP_WINDOW_MS:
                continue
            idx += 1
            tid = f"{prefix}-T{idx:03d}"
            last_by_fn[fn_s] = (t_val, tid)
            recon_dedup_rows.append(
                {
                    "session_id": sid_s,
                    "participant_code": pcode,
                    "trial_id": tid,
                    "request_t_ms": float(t_val),
                    "fn": fn_s,
                    "_trial_num": idx,
                }
            )
    recon_dedup_df = pd.DataFrame(recon_dedup_rows)
    assert len(recon_dedup_df) == 691, f"Expected 691 requests, got {len(recon_dedup_df)}"

    reqs_df = (
        reqs_loaded_raw[
            reqs_loaded_raw["request_t_ms"] <= reqs_loaded_raw["session_id"].astype(str).map(end_t_map)
        ]
        .sort_values(["session_id", "request_t_ms", "trial_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    assert len(reqs_df) == 691
    assert set(
        zip(recon_dedup_df["session_id"], recon_dedup_df["trial_id"], recon_dedup_df["request_t_ms"], recon_dedup_df["fn"])
    ) == set(
        zip(reqs_df["session_id"].astype(str), reqs_df["trial_id"].astype(str), reqs_df["request_t_ms"].astype(float), reqs_df["fn"].astype(str))
    ), "Truncated reqs_df does not match events_clean reconstruction!"

    # 1d. Per-session horizon & boundary-clean visibility intervals
    with open(os.path.join(BOOKSTORE_DIR, "export_command.txt"), "r", encoding="utf-8") as f:
        cmd_tokens = shlex.split(f.read().strip())
    ignore_snapshot_cli = "--current-config" in cmd_tokens
    cli_horizon_ms = float(cmd_tokens[cmd_tokens.index("--horizon") + 1]) if "--horizon" in cmd_tokens else None
    with open(os.path.join(BOOKSTORE_DIR, "public/js/config.js"), "r", encoding="utf-8") as f:
        m_h = re.search(r"\bhorizonMs\s*:\s*([0-9]+(?:\.[0-9]+)?)", f.read())
    config_horizon_ms = float(m_h.group(1))
    fallback_horizon_ms = cli_horizon_ms if cli_horizon_ms is not None else config_horizon_ms

    horizon_by_sid = {}
    ss_by_sid = {
        str(sid): g
        for sid, g in events_clean[events_clean["type"].astype(str) == "session_start"].groupby("session_id", sort=False)
    }
    for sid in sessions_df["session_id"].astype(str).unique():
        g = ss_by_sid.get(sid)
        snap_h = None
        if g is not None and len(g) and isinstance(g.iloc[0]["extra"], str):
            cfg_obj = json.loads(g.iloc[0]["extra"]).get("cfg")
            if isinstance(cfg_obj, dict) and cfg_obj.get("horizonMs") is not None:
                snap_h = float(cfg_obj["horizonMs"])
        horizon_by_sid[sid] = fallback_horizon_ms if (ignore_snapshot_cli or snap_h is None) else snap_h
    assert set(horizon_by_sid.values()) == {HORIZON_MS_EXPECTED}

    vis_by_sid = {}
    vis_ev = events_clean[events_clean["type"].astype(str) == "visibility"].copy()
    vis_ev["_t_num"] = pd.to_numeric(vis_ev["t_ms"], errors="coerce")
    vis_ev["_seq_num"] = pd.to_numeric(vis_ev["seq"], errors="coerce")
    vis_ev = vis_ev.sort_values(["session_id", "_t_num", "_seq_num"], kind="mergesort")
    vis_stats = {"events_ok": 0, "sessions_closed": 0, "fail": 0, "unclosed_hidden": 0}
    for sid, g in vis_ev.groupby("session_id", sort=False):
        sid_s = str(sid)
        end_t = float(end_t_map[sid_s])
        g_in = g[g["_t_num"] <= end_t + 1e-6]
        h_starts, h_spans, h_open = [], [], None
        failed = False
        for t_val, ex in zip(g_in["_t_num"], g_in["extra"]):
            v_state = json.loads(ex).get("v") if isinstance(ex, str) and ex.strip() else None
            if v_state not in ("hidden", "visible") or pd.isna(t_val):
                failed = True
                break
            vis_stats["events_ok"] += 1
            t_f = float(t_val)
            if v_state == "hidden":
                if h_open is not None:
                    failed = True
                    break
                h_starts.append(t_f)
                h_open = t_f
            elif v_state == "visible":
                if h_open is None:
                    continue
                h_spans.append((h_open, t_f))
                h_open = None
        if failed:
            vis_stats["fail"] += 1
            continue
        if h_open is not None:
            h_spans.append((h_open, end_t))
            vis_stats["unclosed_hidden"] += 1
        else:
            vis_stats["sessions_closed"] += 1
        vis_by_sid[sid_s] = (h_starts, h_spans)
    assert vis_stats["fail"] == 0

    # 1e. Sort samples & reconstruct causal runtime gates + labels
    labeled_orig_s = labeled_orig.copy()
    labeled_orig_s["session_id"] = labeled_orig_s["session_id"].astype(str)
    labeled_orig_s["t_ms"] = pd.to_numeric(labeled_orig_s["t_ms"], errors="coerce")
    labeled_orig_s = labeled_orig_s.sort_values(["session_id", "t_ms"], kind="mergesort").reset_index(drop=True)
    assert len(labeled_orig_s) == 81228
    assert not (labeled_orig_s["t_ms"] > labeled_orig_s["session_id"].map(end_t_map)).any()

    proto_by_sid = {
        str(sid): str(pv) if pd.notna(pv) and str(pv).strip() else "v1_manual"
        for sid, pv in zip(sessions_df["session_id"].astype(str), sessions_df["protocol_version"])
    }
    lay_ev = events_clean[events_clean["type"].astype(str) == "layout"].copy()
    lay_ev["_t_num"] = pd.to_numeric(lay_ev["t_ms"], errors="coerce")
    lay_ev["_seq_num"] = pd.to_numeric(lay_ev["seq"], errors="coerce")
    lay_ev = lay_ev.sort_values(["session_id", "_t_num", "_seq_num"], kind="mergesort")
    assert int(lay_ev.duplicated(subset=["session_id", "_t_num"], keep=False).sum()) == 0
    tmap_grouped = {(str(sid), float(t_l)): g_l for (sid, t_l), g_l in tmap_clean.groupby(["session_id", "t_ms"], sort=False)}
    smp_t_sy_by_sid = {
        sid: (g["t_ms"].to_numpy(float), pd.to_numeric(g["scroll_y"], errors="coerce").fillna(0.0).to_numpy(float))
        for sid, g in labeled_orig_s.groupby("session_id", sort=False)
    }

    layouts_by_sid = {}
    for sid, g_ev in lay_ev.groupby("session_id", sort=False):
        sid_s = str(sid)
        s_ts, s_sys = smp_t_sy_by_sid.get(sid_s, (np.array([]), np.array([])))
        s_ptr, lay_times, lay_meta = 0, [], []
        for t_lay in g_ev["_t_num"]:
            t_f = float(t_lay)
            while s_ptr + 1 < len(s_ts) and abs(s_ts[s_ptr + 1] - t_f) <= abs(s_ts[s_ptr] - t_f):
                s_ptr += 1
            sy_at_lay = float(s_sys[s_ptr]) if len(s_sys) else 0.0
            g_t = tmap_grouped.get((sid_s, t_f))
            if g_t is None or len(g_t) == 0:
                lay_times.append(t_f)
                lay_meta.append((None, False, False, None, sy_at_lay, []))
                continue
            by_id, min_tui_top = {}, np.inf
            for tid, tfn, l, tp, r, b, fx, dis in zip(
                g_t["target_id"].astype(str),
                g_t["target_fn"].fillna("").astype(str),
                pd.to_numeric(g_t["left"], errors="coerce"),
                pd.to_numeric(g_t["top"], errors="coerce"),
                pd.to_numeric(g_t["right"], errors="coerce"),
                pd.to_numeric(g_t["bottom"], errors="coerce"),
                pd.to_numeric(g_t["is_fixed"], errors="coerce").fillna(0).astype(int),
                pd.to_numeric(g_t["disabled"], errors="coerce").fillna(0).astype(int),
            ):
                by_id[tid] = (tid, tfn, float(l), float(tp), float(r), float(b), int(bool(fx)), int(bool(dis)))
                if tid in TASK_UI_IDS and np.isfinite(tp) and tp < min_tui_top:
                    min_tui_top = float(tp)
            b_obj = by_id.get(TASKBAR_BANNER_ID)
            b_exists = b_obj is not None
            b_valid = bool(b_exists and np.all(np.isfinite([b_obj[2], b_obj[3], b_obj[4], b_obj[5]])))
            b_rect = (b_obj[2], b_obj[3], b_obj[4], b_obj[5]) if b_valid else None
            tb_top = max(0.0, min_tui_top - 10.0) if np.isfinite(min_tui_top) else None
            act_targets = [
                row for row in by_id.values()
                if row[0] not in TASK_UI_IDS and row[0] != TASKBAR_BANNER_ID and not row[7] and bool(row[1])
            ]
            lay_times.append(t_f)
            lay_meta.append((tb_top, b_exists, b_valid, b_rect, sy_at_lay, act_targets))
        layouts_by_sid[sid_s] = (np.asarray(lay_times, dtype=float), lay_meta)

    def has_any_visible_target(lay_entry, sy_val, is_v2):
        tb_top, b_exists, b_valid, b_rect, sy_lay, act_targets = lay_entry
        if not act_targets:
            return False
        d_sy = sy_val - sy_lay
        for _, _, l, tp, r, b, is_fixed, _ in act_targets:
            t_a = tp if is_fixed else tp - d_sy
            b_a = b if is_fixed else b - d_sy
            if is_v2:
                if b_valid and (not is_fixed) and (l < b_rect[2]) and (r > b_rect[0]) and (b_a > b_rect[1]) and (t_a < b_rect[3]):
                    if t_a >= b_rect[1] or min(b_a, b_rect[1]) <= t_a:
                        continue
                return True
            elif (tb_top is not None) and (not is_fixed):
                if t_a >= tb_top or min(b_a, tb_top) <= t_a:
                    continue
                return True
            else:
                return True
        return False

    clean_reqs_by_sid = {
        str(sid): (g["request_t_ms"].to_numpy(float), g["fn"].astype(str).to_numpy())
        for sid, g in recon_dedup_df.sort_values(["session_id", "request_t_ms", "_trial_num"], kind="mergesort").groupby("session_id", sort=False)
    }

    n_all = len(labeled_orig_s)
    is_tui_now_all = np.zeros(n_all, dtype=int)
    is_hid_now_all = np.zeros(n_all, dtype=int)
    has_vis_all = np.zeros(n_all, dtype=int)
    new_fn_list, new_lv_list = [], []

    for idx_r, (sid, t, x, y_px, sy_val, dom_h, stored_tui) in enumerate(
        zip(
            labeled_orig_s["session_id"].astype(str),
            labeled_orig_s["t_ms"].to_numpy(float),
            pd.to_numeric(labeled_orig_s["x"], errors="coerce").to_numpy(float),
            pd.to_numeric(labeled_orig_s["y"], errors="coerce").to_numpy(float),
            pd.to_numeric(labeled_orig_s["scroll_y"], errors="coerce").fillna(0.0).to_numpy(float),
            labeled_orig_s["dom_hover_id"].fillna("").astype(str),
            pd.to_numeric(labeled_orig_s["is_task_ui"], errors="coerce").fillna(0).astype(int),
        )
    ):
        H = horizon_by_sid[sid]
        is_v2 = proto_by_sid.get(sid, "v1_manual") == "v2_auto"
        cond_hover = dom_h in TASK_UI_IDS
        over_taskbar, vis_ok = False, False
        lay_pair = layouts_by_sid.get(sid)
        if lay_pair is not None:
            lay_times, lay_meta = lay_pair
            l_idx = int(np.searchsorted(lay_times, t, side="right")) - 1
            if l_idx >= 0:
                lay_entry = lay_meta[l_idx]
                tb_top, b_exists, b_valid, b_rect = lay_entry[:4]
                if is_v2:
                    over_taskbar = (
                        bool(b_valid and (b_rect[0] <= x <= b_rect[2]) and (b_rect[1] <= y_px <= b_rect[3]))
                        if b_exists
                        else ((tb_top is not None) and (y_px >= tb_top))
                    )
                else:
                    over_taskbar = (tb_top is not None) and (y_px >= tb_top)
                vis_ok = has_any_visible_target(lay_entry, sy_val, is_v2)

        tui_now = 1 if (cond_hover or over_taskbar) else 0
        assert tui_now == stored_tui, f"is_task_ui mismatch at row {idx_r}!"
        h_starts, h_spans = vis_by_sid.get(sid, ([], []))
        hid_now = 1 if any((b > t - 1.0) and (a < t) for a, b in h_spans) else 0
        is_tui_now_all[idx_r], is_hid_now_all[idx_r], has_vis_all[idx_r] = tui_now, hid_now, int(vis_ok)

        pair = clean_reqs_by_sid.get(sid)
        exp_fn = "none"
        if pair is not None:
            times_arr, fns_arr = pair
            r_idx = int(np.searchsorted(times_arr, t, side="right" if STRICT_FUTURE_GT else "left"))
            if r_idx < len(times_arr) and float(times_arr[r_idx] - t) <= H:
                exp_fn = str(fns_arr[r_idx])

        if exp_fn != "none":
            exp_lv = 0 if tui_now else 1
        else:
            rc = (end_t_map[sid] - t) < H
            gc = any(t < ht <= t + H for ht in h_starts) or any(a <= t <= b for a, b in h_spans)
            exp_lv = 0 if (tui_now or rc or gc) else 1

        new_fn_list.append(exp_fn)
        new_lv_list.append(exp_lv)

    labeled_clean = labeled_orig_s.copy()
    labeled_clean["next_target_fn"] = new_fn_list
    labeled_clean["label_valid"] = new_lv_list

    s_valid_mask = pd.to_numeric(labeled_clean["session_valid"], errors="coerce").fillna(1) == 1
    tui_0_mask = pd.to_numeric(labeled_clean["is_task_ui"], errors="coerce").fillna(0) == 0
    old_lv_s = pd.to_numeric(labeled_orig_s["label_valid"], errors="coerce").fillna(0).astype(int)
    new_lv_s = pd.to_numeric(labeled_clean["label_valid"], errors="coerce").fillna(0).astype(int)
    old_elig = s_valid_mask & (old_lv_s == 1) & tui_0_mask & labeled_orig_s["next_target_fn"].astype(str).isin(CLASSES)
    new_elig = s_valid_mask & (new_lv_s == 1) & tui_0_mask & labeled_clean["next_target_fn"].astype(str).isin(CLASSES)

    assert len(labeled_clean) == 81228
    assert int(old_elig.sum()) == 74263 and int(new_elig.sum()) == 74226
    changed_mask = (labeled_clean["next_target_fn"] != labeled_orig_s["next_target_fn"].astype(str)) | (new_lv_s != old_lv_s)
    assert int(changed_mask.sum()) == 37
    assert set(labeled_clean.loc[changed_mask, "participant_code"].astype(str).unique()) == {"RZKY45UY"}

    sessions_for_feats = sessions_df.copy()
    if "declared_device" in sessions_for_feats.columns:
        sessions_for_feats["input_device"] = sessions_for_feats["declared_device"].fillna(sessions_for_feats["input_device"])

    enriched_df, fcols = build_feature_matrix(labeled_clean, sessions_for_feats, tmap_clean)
    enriched_raw_chk, fcols_raw_chk = build_feature_matrix(labeled_orig_s, sessions_for_feats, tmap_raw)
    assert fcols == fcols_raw_chk
    assert np.allclose(enriched_df[fcols].to_numpy(float), enriched_raw_chk[fcols].to_numpy(float), equal_nan=True)
    assert len(fcols) == 99, f"Expected 99 features, got {len(fcols)}"
    assert (enriched_df["session_id"].astype(str).values == labeled_clean["session_id"].astype(str).values).all()
    assert np.allclose(enriched_df["t_ms"].to_numpy(float), labeled_clean["t_ms"].to_numpy(float))

    # 1f. Verify JS-Python row-by-row parity on Study Default, Knative & OpenWhisk (691 boundary-clean reqs)
    def _norm_iss(df_iss):
        def _opt_r1(v):
            return None if pd.isna(v) else round(float(v), 1)
        return sorted([
            (str(s), str(tr), round(float(tm), 1), str(fn), round(float(sc), 3), int(ht), int(wst), _opt_r1(ld), round(float(sv), 1))
            for s, tr, tm, fn, sc, ht, wst, ld, sv in zip(
                df_iss["session_id"].astype(str), df_iss["trial_id"].fillna("").astype(str),
                pd.to_numeric(df_iss["t_ms"]), df_iss["fn"].astype(str), pd.to_numeric(df_iss["score"]),
                pd.to_numeric(df_iss["hit"]).astype(int), pd.to_numeric(df_iss["wasted"]).astype(int),
                pd.to_numeric(df_iss["lead_ms"]), pd.to_numeric(df_iss["saved_ms"]),
            )
        ], key=lambda x: (x[0], x[2], x[3], x[1]))

    for pkey, suffix, ka, cs in [
        ("study_default", "", 90000.0, 1.0),
        ("knative_like", "_knative", 60000.0, 1.15),
        ("openwhisk_like", "_openwhisk", 300000.0, 0.90),
    ]:
        jh = pd.read_csv(os.path.join(OUT_DIR, f"rule_baseline_hits{suffix}.csv"))
        ji = pd.read_csv(os.path.join(OUT_DIR, f"rule_baseline_issues{suffix}.csv"))
        assert int((pd.to_numeric(ji["t_ms"]) > ji["session_id"].astype(str).map(end_t_map)).sum()) == 0
        jh_post = jh[pd.to_numeric(jh["request_t_ms"]) > jh["session_id"].astype(str).map(end_t_map)]
        assert len(jh_post) == 3 and (pd.to_numeric(jh_post["already_warm"]) == 1).all()
        jh_tr = jh[pd.to_numeric(jh["request_t_ms"]) <= jh["session_id"].astype(str).map(end_t_map)].copy()
        pw_m = {str(s): list(zip(pd.to_numeric(g["t_ms"]), g["fn"].astype(str), pd.to_numeric(g["score"]).astype(float))) for s, g in ji.groupby("session_id")}
        psim = simulate_prewarms(reqs_df, pw_m, sessions_df=sessions_df, keep_alive_ms=ka, cold_scale=cs, enforce_slots=True)
        py_h = sorted((str(s), str(tr), round(float(rt), 1), str(fn), int(aw), str(ht), round(float(sv), 1), round(float(pl), 1))
                      for s, tr, rt, fn, aw, ht, sv, pl in zip(
                          psim["hits"]["session_id"], psim["hits"]["trial_id"].fillna("").astype(str), psim["hits"]["request_t_ms"],
                          psim["hits"]["fn"], psim["hits"]["already_warm"], psim["hits"]["hit_type"],
                          psim["hits"]["saved_ms"], psim["hits"]["policy_latency_ms"]))
        js_h = sorted((str(s), str(tr), round(float(rt), 1), str(fn), int(aw), str(ht), round(float(sv), 1), round(float(rl), 1))
                      for s, tr, rt, fn, aw, ht, sv, rl in zip(
                          jh_tr["session_id"], jh_tr["trial_id"].fillna("").astype(str), pd.to_numeric(jh_tr["request_t_ms"]),
                          jh_tr["fn"], pd.to_numeric(jh_tr["already_warm"]), jh_tr["hit_type"],
                          pd.to_numeric(jh_tr["saved_ms"]), pd.to_numeric(jh_tr["rule_latency_ms"])))
        assert py_h == js_h, f"{pkey} hits parity FAILED!"
        assert _norm_iss(psim["issues"]) == _norm_iss(ji), f"{pkey} issues parity FAILED!"

    valid_mask_all = s_valid_mask.to_numpy()
    df = enriched_df.loc[valid_mask_all].reset_index(drop=True)
    is_tui_now_arr = is_tui_now_all[valid_mask_all]
    is_hid_now_arr = is_hid_now_all[valid_mask_all]
    has_vis_arr = has_vis_all[valid_mask_all]

    y_str = df["next_target_fn"].astype(str)
    elig = (
        (pd.to_numeric(df["label_valid"], errors="coerce").fillna(0) == 1)
        & (pd.to_numeric(df["is_task_ui"], errors="coerce").fillna(0) == 0)
        & (y_str.isin(CLASSES))
    ).to_numpy()
    assert int(elig.sum()) == 74226

    print(
        f"[Data OK] rows={len(df)} | elig={int(elig.sum())} | reqs={len(reqs_df)} | "
        f"features={len(fcols)} | post_session_events_removed={post_ev_cnt}"
    )
    return {
        "df": df,
        "fcols": fcols,
        "elig": elig,
        "is_tui_now_arr": is_tui_now_arr,
        "is_hid_now_arr": is_hid_now_arr,
        "has_vis_arr": has_vis_arr,
        "reqs_df": reqs_df,
        "sessions_df": sessions_df,
        "end_t_map": end_t_map,
        "sid_to_pid": sid_to_pid,
    }


# ==============================================================================
# 2. EXACT 99-FEATURE PARTITION & 7 ABLATION SUBSETS
# ==============================================================================
def build_feature_groups(fcols):
    route_cols = [c for c in fcols if c.startswith("route_")]
    app_cols = ["cart_count", "cart_nonempty", "form_filled_missing", "form_filled_ratio", "search_len", "search_focused"]
    scroll_cols = ["scroll_v_norm", "abs_scroll_v_norm", "scroll_depth", "scroll_roll12_mean"]
    device_cols = ["is_mouse"]
    context_all_cols = route_cols + app_cols + scroll_cols + device_cols

    kinematics_motion_cols = [
        "vx_norm", "vy_norm", "speed_norm", "speed_log", "heading_sin", "heading_cos",
        "dt_ms_log", "is_moving", "speed_roll5_mean", "speed_roll12_mean", "speed_roll12_max", "accel_norm",
    ]
    pos_cols = ["x_norm", "y_norm"]
    dom_static_cols = ["d1_norm", "d2_norm", "d1_d2_gap"] + [c for c in fcols if c.startswith(("fn_min_dist_", "fn_in_top5_"))]
    hover_cols = ["hover_ms_log", "dom_hover_ms_log"] + [c for c in fcols if c.startswith(("fn_hover_", "fn_hover_ms_"))]
    dom_motion_cols = ["cos1", "cos2", "top1_approach"] + [c for c in fcols if c.startswith(("fn_max_cos_", "fn_approach_", "fn_dist_delta_"))]

    atomic_groups = {
        "route_one_hot": route_cols,
        "app_state": app_cols,
        "scroll": scroll_cols,
        "declared_device": device_cols,
        "pointer_position": pos_cols,
        "pointer_kinematics": kinematics_motion_cols,
        "dom_static_geometry": dom_static_cols,
        "hover_dwell": hover_cols,
        "dom_motion_alignment": dom_motion_cols,
    }

    # Verify mutually exclusive & collectively exhaustive partition of all 99 features
    all_assigned = []
    for gname, gcols in atomic_groups.items():
        all_assigned.extend(gcols)
    assert len(all_assigned) == len(set(all_assigned)) == 99, (
        f"Feature partition overlap or count error: total={len(all_assigned)}, unique={len(set(all_assigned))}"
    )
    assert set(all_assigned) == set(fcols), "Assigned features do not equal built fcols!"

    # Preserve exact column order from prior sklearn 1.8.0 ablation & Cell 13
    subsets = {
        "Full_99": list(fcols),
        "NoKinematics": context_all_cols + pos_cols + dom_static_cols + hover_cols,
        "Pointer_DOM_Hover_NoContext": pos_cols + dom_static_cols + hover_cols,
        "AllPointer_DOM_Hover_NoContext": [c for c in fcols if c not in context_all_cols],
        "ContextOnly": context_all_cols,
        "RouteAppOnly": route_cols + app_cols,
        "PurePointerKinematics_Position": kinematics_motion_cols + pos_cols,
    }
    expected_counts = {
        "Full_99": 99,
        "NoKinematics": 60,
        "Pointer_DOM_Hover_NoContext": 39,
        "AllPointer_DOM_Hover_NoContext": 78,
        "ContextOnly": 21,
        "RouteAppOnly": 16,
        "PurePointerKinematics_Position": 14,
    }
    for k, exp_n in expected_counts.items():
        assert len(subsets[k]) == exp_n and len(set(subsets[k])) == exp_n
        assert set(subsets[k]).issubset(set(fcols))

    return atomic_groups, subsets


def save_feature_group_artifacts(fcols, atomic_groups, subsets):
    feat_to_atomic = {}
    for gname, gcols in atomic_groups.items():
        for c in gcols:
            feat_to_atomic[c] = gname

    payload = {
        "total_features": len(fcols),
        "ordered_all_99_features": fcols,
        "atomic_groups": {
            k: {"count": len(v), "features": v}
            for k, v in atomic_groups.items()
        },
        "configurations": {
            s: {
                "n_features": len(subsets[s]),
                "prior_sk180_alias": PRIOR_SK180_ALIASES[s],
                "description": SUBSET_DESCRIPTIONS[s],
                "features": subsets[s],
            }
            for s in SUBSET_ORDER
        },
    }
    with open(os.path.join(AUDIT_DIR, "feature_groups.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    rows = []
    for idx, feat in enumerate(fcols, 1):
        row = {
            "fcols_index": idx - 1,
            "feature_name": feat,
            "atomic_group": feat_to_atomic[feat],
        }
        for s in SUBSET_ORDER:
            row[s] = int(feat in subsets[s])
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(AUDIT_DIR, "feature_groups.csv"), index=False)


# ==============================================================================
# 3. CELL 13 NESTED LOPO HELPERS
# ==============================================================================
def probs_to_prewarms_causal(
    meta_df,
    probs,
    tui_now_arr,
    hid_now_arr,
    has_vis_arr,
    mode="fixed",
    threshold=0.25,
    cost_lambda=0.02,
    ema_alpha=0.6,
    keep_alive_ms=DEFAULT_KEEP_ALIVE_MS,
    cold_scale=1.0,
):
    fn_idx = [CLASSES.index(fn) for fn in FUNCTIONS]
    l_cold = np.array([COLD_START_MS[fn] * cold_scale for fn in FUNCTIONS], dtype=float)
    c_waste = np.array([FUNCTION_MEMORY_MB[fn] * (keep_alive_ms / 1000.0) for fn in FUNCTIONS], dtype=float)
    ts = meta_df["t_ms"].to_numpy(float)
    out = {}
    for sid, idxs in meta_df.groupby("session_id", sort=False).indices.items():
        pws, ema = [], np.zeros(len(FUNCTIONS))
        for i in idxs:
            if tui_now_arr[i] == 1 or hid_now_arr[i] == 1 or has_vis_arr[i] == 0:
                ema *= 0.5
                continue
            ema = ema_alpha * probs[i, fn_idx] + (1.0 - ema_alpha) * ema
            if mode == "cost_aware":
                util = ema * l_cold - cost_lambda * (1.0 - ema) * c_waste
                j = int(np.argmax(util))
                if util[j] >= 0.0:
                    pws.append((float(ts[i]), FUNCTIONS[j], float(ema[j])))
            else:
                j = int(np.argmax(ema))
                if ema[j] >= threshold:
                    pws.append((float(ts[i]), FUNCTIONS[j], float(ema[j])))
        out[str(sid)] = pws
    return out


def align_proba(clf, X_eval):
    fp, cc = clf.predict_proba(X_eval), list(clf.classes_)
    al = np.zeros((len(X_eval), len(CLASSES)), dtype=float)
    for j, c in enumerate(cc):
        al[:, int(c)] = fp[:, j]
    return al


def score_summary(summary_dict, w=PRIMARY_W):
    return summary_dict["mean_saved_per_cold_ms"] - w * summary_dict["issues_wasted"]


def js_floor_quantile(vals, q):
    arr = np.sort(np.asarray(vals, dtype=float))
    if len(arr) == 0:
        return 0.0
    idx = min(len(arr) - 1, int(np.floor((len(arr) - 1) * q)))
    return round(float(arr[idx]), 1)


def run_subset_nested_lopo(subset_name, scols, data):
    df = data["df"]
    fcols = data["fcols"]
    elig = data["elig"]
    is_tui_now_arr = data["is_tui_now_arr"]
    is_hid_now_arr = data["is_hid_now_arr"]
    has_vis_arr = data["has_vis_arr"]
    reqs_df = data["reqs_df"]
    sessions_df = data["sessions_df"]
    sid_to_pid = data["sid_to_pid"]

    cidx = [fcols.index(c) for c in scols]
    X_sub = df[fcols].to_numpy(float)[:, cidx]
    y = df["next_target_fn"].astype(str).map(CLS_TO_IDX).fillna(-1).to_numpy(dtype=int)
    g_samples = df["participant_code"].astype(str).to_numpy()
    participants = sorted(df["participant_code"].astype(str).unique())

    sub_ckpt_dir = os.path.join(CKPT_DIR, subset_name)
    os.makedirs(sub_ckpt_dir, exist_ok=True)

    all_models = build_models(SEED)
    oof_selected = np.zeros((len(df), len(CLASSES)), dtype=float)
    oof_rf_ref = np.zeros((len(df), len(CLASSES)), dtype=float)
    pws_selected = {}
    pws_rf = {}
    pws_ca = {}
    fold_records = []

    t_sub_start = time.time()
    print(f"\n========================================================================")
    print(f"RUNNING SUBSET: {subset_name} ({len(scols)} features) | sklearn={sklearn.__version__}")
    print(f"========================================================================")

    for f_idx, p_test in enumerate(participants, 1):
        te_mask = g_samples == p_test
        tr_mask = ~te_mask
        ckpt_npz = os.path.join(sub_ckpt_dir, f"fold_{p_test}.npz")
        ckpt_json = os.path.join(sub_ckpt_dir, f"fold_{p_test}.json")

        if os.path.exists(ckpt_npz) and os.path.exists(ckpt_json):
            with open(ckpt_json, "r", encoding="utf-8") as f:
                rec = json.load(f)
            if (
                rec.get("subset") == subset_name
                and rec.get("participant") == p_test
                and rec.get("sklearn_version") == sklearn.__version__
            ):
                npz = np.load(ckpt_npz)
                oof_selected[te_mask] = npz["te_probs"]
                oof_rf_ref[te_mask] = npz["te_probs_rf"]
                for sid, lst in rec["pws_selected"].items():
                    pws_selected[str(sid)] = [tuple(x) for x in lst]
                for sid, lst in rec["pws_rf"].items():
                    pws_rf[str(sid)] = [tuple(x) for x in lst]
                for sid, lst in rec.get("pws_ca", {}).items():
                    pws_ca[str(sid)] = [tuple(x) for x in lst]
                fold_records.append(rec["params"])
                print(
                    f"  [Resumed] Fold {f_idx:2d}/22 ({p_test}) | sel={rec['params']['selected_model']:20s} | "
                    f"th={rec['params']['ml_fixed_th']:.2f} | th_rf={rec['params']['rf_fixed_th']:.2f}"
                )
                continue

        t0 = time.time()
        tr_df = df.loc[tr_mask].reset_index(drop=True)
        te_df = df.loc[te_mask].reset_index(drop=True)
        tr_tui_now, te_tui_now = is_tui_now_arr[tr_mask], is_tui_now_arr[te_mask]
        tr_hid_now, te_hid_now = is_hid_now_arr[tr_mask], is_hid_now_arr[te_mask]
        tr_vis_ok, te_vis_ok = has_vis_arr[tr_mask], has_vis_arr[te_mask]

        tr_reqs = reqs_df[reqs_df["participant_code"].astype(str) != p_test].reset_index(drop=True)
        outer_train_sessions = sessions_df[sessions_df["participant_code"].astype(str) != p_test].copy()

        tr_parts = np.array(sorted(tr_df["participant_code"].astype(str).unique()))
        inner_part_folds = [
            (set(tr_parts[itr]), set(tr_parts[ite]))
            for itr, ite in GroupKFold(n_splits=INNER_FOLDS).split(tr_parts, groups=tr_parts)
        ]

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
        oof_selected[te_mask] = te_probs

        if sel_model == "RandomForest":
            te_probs_rf = te_probs
        else:
            rf_clf = clone(all_models["RandomForest"]).fit(X_tr[elig_tr], y_tr[elig_tr])
            te_probs_rf = align_proba(rf_clf, X_sub[te_mask])
        oof_rf_ref[te_mask] = te_probs_rf

        f_sel_pw = probs_to_prewarms_causal(te_df, te_probs, te_tui_now, te_hid_now, te_vis_ok, "fixed", threshold=best_th)
        f_ca_pw = probs_to_prewarms_causal(te_df, te_probs, te_tui_now, te_hid_now, te_vis_ok, "cost_aware", cost_lambda=best_lam)
        f_rf_pw = (
            f_sel_pw
            if sel_model == "RandomForest"
            else probs_to_prewarms_causal(te_df, te_probs_rf, te_tui_now, te_hid_now, te_vis_ok, "fixed", threshold=best_th_rf)
        )

        # Verify strictly causal gate compliance & participant ownership
        blocked_ts_by_sid = {}
        for sid_v, g_te in te_df.groupby("session_id", sort=False):
            idxs_te = g_te.index.to_numpy()
            blk = (te_tui_now[idxs_te] == 1) | (te_hid_now[idxs_te] == 1) | (te_vis_ok[idxs_te] == 0)
            blocked_ts_by_sid[str(sid_v)] = set(g_te["t_ms"].to_numpy(float)[blk])

        for d_pw in (f_sel_pw, f_ca_pw, f_rf_pw):
            for sid_k, pw_lst in d_pw.items():
                assert sid_to_pid[str(sid_k)] == p_test
                assert all(t_pw not in blocked_ts_by_sid.get(str(sid_k), set()) for t_pw, _, _ in pw_lst)

        pws_selected.update(f_sel_pw)
        pws_ca.update(f_ca_pw)
        pws_rf.update(f_rf_pw)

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
        fold_records.append(params)

        tmp_npz = ckpt_npz + ".tmp.npz"
        np.savez_compressed(tmp_npz, te_probs=te_probs, te_probs_rf=te_probs_rf)
        os.replace(tmp_npz, ckpt_npz)

        tmp_json = ckpt_json + ".tmp"
        with open(tmp_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "subset": subset_name,
                    "participant": p_test,
                    "sklearn_version": sklearn.__version__,
                    "params": params,
                    "pws_selected": {sid: [list(x) for x in lst] for sid, lst in f_sel_pw.items()},
                    "pws_ca": {sid: [list(x) for x in lst] for sid, lst in f_ca_pw.items()},
                    "pws_rf": {sid: [list(x) for x in lst] for sid, lst in f_rf_pw.items()},
                },
                f,
            )
        os.replace(tmp_json, ckpt_json)

        print(
            f"  Fold {f_idx:2d}/22 ({p_test}) | sel={sel_model:20s} | ll_rf={inner_ll['RandomForest']:.4f} | "
            f"th={best_th:.2f} | lam={best_lam:.3f} | rf_th={best_th_rf:.2f} | {elapsed_fold:.1f}s"
        )

    expected_sids = set(reqs_df["session_id"].astype(str).unique())
    assert set(pws_selected) == expected_sids
    assert set(pws_rf) == expected_sids

    # Save subset-level OOF arrays & fold selection table
    oof_out_path = os.path.join(PRED_DIR, f"oof_{subset_name}.npz")
    np.savez_compressed(
        oof_out_path,
        oof_selected=oof_selected,
        oof_rf_ref=oof_rf_ref,
        elig_mask=elig,
        y_true=y,
        participant_code=g_samples,
        session_id=df["session_id"].astype(str).to_numpy(),
        t_ms=df["t_ms"].to_numpy(float),
    )

    fold_rows = []
    for r in fold_records:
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
                "ml_ca_lam": r["ml_ca_lam"],
                "rf_fixed_th": r["rf_fixed_th"],
                "elapsed_s": r["elapsed_s"],
            }
        )
    pd.DataFrame(fold_rows).to_csv(os.path.join(PRED_DIR, f"fold_selection_{subset_name}.csv"), index=False)

    print(f"[DONE] {subset_name} completed in {time.time() - t_sub_start:.1f}s")
    return {
        "oof_selected": oof_selected,
        "oof_rf_ref": oof_rf_ref,
        "pws_selected": pws_selected,
        "pws_ca": pws_ca,
        "pws_rf": pws_rf,
        "fold_df": pd.DataFrame(fold_rows),
    }


def load_subset_from_checkpoints(subset_name, data):
    df = data["df"]
    elig = data["elig"]
    y = df["next_target_fn"].astype(str).map(CLS_TO_IDX).fillna(-1).to_numpy(dtype=int)
    g_samples = df["participant_code"].astype(str).to_numpy()
    participants = sorted(df["participant_code"].astype(str).unique())
    sub_ckpt_dir = os.path.join(CKPT_DIR, subset_name)

    oof_selected = np.zeros((len(df), len(CLASSES)), dtype=float)
    oof_rf_ref = np.zeros((len(df), len(CLASSES)), dtype=float)
    pws_selected, pws_ca, pws_rf = {}, {}, {}
    fold_rows = []

    for p_test in participants:
        te_mask = g_samples == p_test
        ckpt_npz = os.path.join(sub_ckpt_dir, f"fold_{p_test}.npz")
        ckpt_json = os.path.join(sub_ckpt_dir, f"fold_{p_test}.json")
        if not (os.path.exists(ckpt_npz) and os.path.exists(ckpt_json)):
            return None
        with open(ckpt_json, "r", encoding="utf-8") as f:
            rec = json.load(f)
        npz = np.load(ckpt_npz)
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


# ==============================================================================
# 4. METRICS EVALUATION (3 SEPARATED LAYERS: OOF PROB, STRICT 5S, 90S OPERATIONAL)
# ==============================================================================
def compute_prob_metrics(y_true, probs, mask):
    yt = y_true[mask]
    p_raw = probs[mask]
    p_clip = np.clip(p_raw, 1e-6, 1.0)
    p_clip = p_clip / p_clip.sum(axis=1, keepdims=True)
    y_oh = np.eye(len(CLASSES))[yt]
    pred = np.argmax(p_clip, axis=1)

    n_exact_zero = int((p_raw[np.arange(len(yt)), yt] == 0.0).sum())
    acc = float(accuracy_score(yt, pred))
    mf1_9 = float(f1_score(yt, pred, labels=ALL_LABELS, average="macro", zero_division=0))
    mf1_8 = float(f1_score(yt, pred, labels=list(range(1, len(CLASSES))), average="macro", zero_division=0))
    ap_8 = float(np.mean([average_precision_score((yt == c).astype(int), p_clip[:, c]) for c in range(1, len(CLASSES))]))
    ap_9 = float(np.mean([average_precision_score((yt == c).astype(int), p_clip[:, c]) for c in ALL_LABELS]))
    ll_clip = float(log_loss(yt, p_clip, labels=ALL_LABELS))
    ll_raw = float(log_loss(yt, p_raw, labels=ALL_LABELS))
    brier_clip = float(np.mean(np.sum((p_clip - y_oh) ** 2, axis=1)))
    brier_raw = float(np.mean(np.sum((p_raw - y_oh) ** 2, axis=1)))

    bins = np.linspace(0.0, 1.0, 16)
    conf = np.max(p_clip, axis=1)
    corr = (pred == yt).astype(float)
    ece_top = sum(
        (m.sum() / len(yt)) * abs(corr[m].mean() - conf[m].mean())
        for lo, hi in zip(bins[:-1], bins[1:])
        for m in [((conf > lo) & (conf <= hi)) if lo > 0 else ((conf >= lo) & (conf <= hi))]
        if np.any(m)
    )
    fn_eces = [
        sum(
            (m.sum() / len(yt)) * abs((yt == c).astype(float)[m].mean() - p_clip[:, c][m].mean())
            for lo, hi in zip(bins[:-1], bins[1:])
            for m in [((p_clip[:, c] > lo) & (p_clip[:, c] <= hi)) if lo > 0 else ((p_clip[:, c] >= lo) & (p_clip[:, c] <= hi))]
            if np.any(m)
        )
        for c in range(1, len(CLASSES))
    ]
    return {
        "n_elig": int(len(yt)),
        "top1_acc": round(acc, 4),
        "macro_f1_9cls": round(mf1_9, 4),
        "macro_f1_8fns": round(mf1_8, 4),
        "macro_ovr_ap_9cls": round(ap_9, 4),
        "macro_ovr_ap_8fns": round(ap_8, 4),
        "log_loss_clip1e6": round(ll_clip, 4),
        "log_loss_raw": round(ll_raw, 4),
        "n_exact_zero_p_true": n_exact_zero,
        "multiclass_brier": round(brier_clip, 4),
        "multiclass_brier_raw": round(brier_raw, 4),
        "top_label_ece_15bins": round(float(ece_top), 4),
        "mean_8fn_ovr_ece_15bins": round(float(np.mean(fn_eces)), 4),
    }


def build_session_request_records(clean_reqs: pd.DataFrame, keep_alive_ms: float = DEFAULT_KEEP_ALIVE_MS):
    reqs_by_sid = {}
    for sid, g in clean_reqs.groupby("session_id", sort=False):
        sid = str(sid)
        gs = g.sort_values("request_t_ms", kind="mergesort").reset_index(drop=True)
        recs = []
        for idx, row in gs.iterrows():
            ct = float(row["request_t_ms"])
            cfn = str(row["fn"])
            already_warm = int(
                any(
                    recs[j]["fn"] == cfn and recs[j]["request_t_ms"] < ct and (ct - recs[j]["request_t_ms"]) <= keep_alive_ms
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
                    "fn": cfn,
                    "cold_start_ms": float(row["cold_start_ms"]),
                    "already_warm": already_warm,
                    "is_cold": 1 - already_warm,
                    "is_zero_motion_click": int(row["is_zero_motion_click"]),
                }
            )
        reqs_by_sid[sid] = recs
    return reqs_by_sid


def trace_slot_constraints_with_reasons(cands_sorted, reqs_simple, keep_alive_ms=DEFAULT_KEEP_ALIVE_MS, max_warm=DEFAULT_MAX_WARM):
    pw_slots, real_warm, accepted, flags = {}, {}, [], []
    ri, n = 0, len(reqs_simple)
    for t_ms, fn, score in cands_sorted:
        while ri < n and reqs_simple[ri][0] <= t_ms:
            rt, rfn = reqs_simple[ri]
            real_warm[rfn] = rt + keep_alive_ms
            pw_slots.pop(rfn, None)
            ri += 1
        for k in [k for k, e in pw_slots.items() if e <= t_ms]:
            del pw_slots[k]
        for k in [k for k, e in real_warm.items() if e <= t_ms]:
            del real_warm[k]
        if fn in pw_slots or fn in real_warm or len(pw_slots) >= max_warm:
            flags.append(0)
            continue
        pw_slots[fn] = t_ms + keep_alive_ms
        accepted.append((t_ms, fn, score))
        flags.append(1)
    return accepted, flags


def evaluate_strict_5s_v21(pws_by_sid, sim_res, data):
    reqs_df = data["reqs_df"]
    sessions_df = data["sessions_df"]
    end_t_map = data["end_t_map"]

    reqs_by_sid = build_session_request_records(reqs_df, keep_alive_ms=DEFAULT_KEEP_ALIVE_MS)
    all_req_rows = []
    raw_cands_total = 0
    raw_cands_eval = 0
    raw_cands_cens = 0
    raw_cands_no_inv = 0
    acc_total = 0
    acc_eval_5s = 0
    acc_cens_5s = 0
    acc_no_inv_5s = 0
    acc_next_5s_all = 0
    acc_next_5s_cold = 0
    acc_next_5s_ready_cold = 0
    acc_next_5s_insuff_cold = 0
    acc_next_5s_warm = 0

    for sid, s_reqs in reqs_by_sid.items():
        p_code = s_reqs[0]["participant_code"]
        s_dur = end_t_map[sid]
        req_times = [r["request_t_ms"] for r in s_reqs]
        reqs_simple = [(r["request_t_ms"], r["fn"]) for r in s_reqs]
        raw_list = sorted(pws_by_sid.get(sid, []), key=lambda x: x[0])

        orig_acc = apply_slot_constraints(raw_list, reqs_simple, DEFAULT_KEEP_ALIVE_MS, DEFAULT_MAX_WARM)
        diag_acc, acc_flags = trace_slot_constraints_with_reasons(raw_list, reqs_simple, DEFAULT_KEEP_ALIVE_MS, DEFAULT_MAX_WARM)
        assert orig_acc == diag_acc, f"Slot constraint parity mismatch on {sid}"

        elig_by_req = {}
        for (t_pred, pred_fn, _), slot_acc in zip(raw_list, acc_flags):
            raw_cands_total += 1
            if slot_acc == 1:
                acc_total += 1
            nxt_idx = bisect_right(req_times, t_pred)
            if nxt_idx >= len(s_reqs):
                is_eval = int((t_pred + HORIZON_MS_EXPECTED) <= s_dur)
                is_cens = 1 - is_eval
                is_no_inv = is_eval
                raw_cands_eval += is_eval
                raw_cands_cens += is_cens
                raw_cands_no_inv += is_no_inv
                if slot_acc == 1:
                    acc_eval_5s += is_eval
                    acc_cens_5s += is_cens
                    acc_no_inv_5s += is_no_inv
                continue

            raw_cands_eval += 1
            if slot_acc == 1:
                acc_eval_5s += 1

            nxt = s_reqs[nxt_idx]
            dt = nxt["request_t_ms"] - t_pred
            eff_lead = max(0.0, dt)
            within_5s = int(0.0 < dt <= HORIZON_MS_EXPECTED)
            matches_next = int(pred_fn == nxt["fn"])
            strict_ok = int(within_5s == 1 and matches_next == 1)
            raw_ready = int(strict_ok == 1 and eff_lead >= nxt["cold_start_ms"])

            if slot_acc == 1 and strict_ok == 1:
                acc_next_5s_all += 1
                if nxt["is_cold"] == 1:
                    acc_next_5s_cold += 1
                    if raw_ready == 1:
                        acc_next_5s_ready_cold += 1
                    else:
                        acc_next_5s_insuff_cold += 1
                else:
                    acc_next_5s_warm += 1

            if strict_ok == 1:
                elig_by_req.setdefault(nxt_idx, []).append((raw_ready, slot_acc))

        for r_rec in s_reqs:
            if r_rec["is_cold"] != 1:
                continue
            elig_list = elig_by_req.get(r_rec["req_idx"], [])
            has_raw_elig = int(len(elig_list) > 0)
            has_raw_ready = int(any(rr == 1 for rr, _ in elig_list))
            has_acc_elig = int(any(sa == 1 for _, sa in elig_list))
            has_acc_ready = int(any(rr == 1 and sa == 1 for rr, sa in elig_list))
            all_req_rows.append(
                {
                    "participant_code": p_code,
                    "session_id": sid,
                    "req_idx": r_rec["req_idx"],
                    "has_raw_elig": has_raw_elig,
                    "has_raw_ready": has_raw_ready,
                    "has_acc_elig": has_acc_elig,
                    "has_acc_ready": has_acc_ready,
                }
            )

    req_cov_df = pd.DataFrame(all_req_rows)
    hits_df = sim_res["hits"]
    issues_df = sim_res["issues"]
    cold_df = hits_df[hits_df["already_warm"] == 0]
    cold_hits = cold_df[cold_df["hit_type"].isin(["full", "partial"])]
    leads = cold_hits["lead_ms"].dropna().to_numpy(float)

    same_fn_5s = int(((leads > 0) & (leads <= 5000.0)).sum())
    same_fn_5s_full = int(((cold_hits["lead_ms"] > 0) & (cold_hits["lead_ms"] <= 5000.0) & (cold_hits["hit_type"] == "full")).sum())
    same_fn_5s_partial = int(((cold_hits["lead_ms"] > 0) & (cold_hits["lead_ms"] <= 5000.0) & (cold_hits["hit_type"] == "partial")).sum())
    late_gt5s = int((leads > 5000.0).sum())
    assert same_fn_5s + late_gt5s == len(cold_hits)

    n_cold = len(cold_df)
    pct = lambda a, b: round(100.0 * a / b, 1) if b else 0.0

    # Per-participant accepted-prewarm strict 5s metrics
    acc_by_p_rows = []
    # Re-aggregate accepted strict 5s per participant from issues_df
    p_acc_counts = {p: {"acc_eval": 0, "acc_next_5s_cold": 0, "acc_next_5s_ready_cold": 0} for p in sorted(data["df"]["participant_code"].unique())}
    if len(issues_df) > 0:
        for _, ir in issues_df.iterrows():
            sid = str(ir["session_id"])
            p_c = str(ir["participant_code"])
            s_reqs = reqs_by_sid[sid]
            req_times = [r["request_t_ms"] for r in s_reqs]
            t_pred = float(ir["t_ms"])
            pred_fn = str(ir["fn"])
            nxt_idx = bisect_right(req_times, t_pred)
            if nxt_idx >= len(s_reqs):
                if (t_pred + HORIZON_MS_EXPECTED) <= end_t_map[sid]:
                    p_acc_counts[p_c]["acc_eval"] += 1
            else:
                p_acc_counts[p_c]["acc_eval"] += 1
                nxt = s_reqs[nxt_idx]
                dt = nxt["request_t_ms"] - t_pred
                if 0.0 < dt <= HORIZON_MS_EXPECTED and pred_fn == nxt["fn"] and nxt["is_cold"] == 1:
                    p_acc_counts[p_c]["acc_next_5s_cold"] += 1
                    if dt >= nxt["cold_start_ms"]:
                        p_acc_counts[p_c]["acc_next_5s_ready_cold"] += 1

    pooled = {
        "raw_cands_total": raw_cands_total,
        "raw_cands_evaluable_5s": raw_cands_eval,
        "raw_cands_right_censored_5s": raw_cands_cens,
        "raw_cands_no_invocation_within_5s": raw_cands_no_inv,
        "cold_reqs_raw_5s_covered": int(req_cov_df["has_raw_elig"].sum()),
        "cold_reqs_raw_5s_coverage_pct": pct(int(req_cov_df["has_raw_elig"].sum()), n_cold),
        "cold_reqs_raw_5s_ready": int(req_cov_df["has_raw_ready"].sum()),
        "cold_reqs_raw_5s_ready_pct": pct(int(req_cov_df["has_raw_ready"].sum()), n_cold),
        "cold_reqs_raw_5s_insuff_lead_only": int(req_cov_df["has_raw_elig"].sum()) - int(req_cov_df["has_raw_ready"].sum()),
        "cold_reqs_accepted_5s_covered": int(req_cov_df["has_acc_elig"].sum()),
        "cold_reqs_accepted_5s_coverage_pct": pct(int(req_cov_df["has_acc_elig"].sum()), n_cold),
        "cold_reqs_accepted_5s_ready": int(req_cov_df["has_acc_ready"].sum()),
        "cold_reqs_accepted_5s_ready_pct": pct(int(req_cov_df["has_acc_ready"].sum()), n_cold),
        "accepted_prewarms_total": acc_total,
        "accepted_prewarms_evaluable_5s": acc_eval_5s,
        "accepted_prewarms_right_censored_5s": acc_cens_5s,
        "accepted_prewarms_no_invocation_within_5s": acc_no_inv_5s,
        "acc_strict_next_5s_correct_all": acc_next_5s_all,
        "acc_strict_next_5s_correct_cold": acc_next_5s_cold,
        "acc_strict_next_5s_ready_cold": acc_next_5s_ready_cold,
        "acc_strict_next_5s_insuff_lead_cold": acc_next_5s_insuff_cold,
        "acc_strict_next_5s_correct_warm": acc_next_5s_warm,
        "acc_strict_next_5s_prec_all_evaluable_pct": pct(acc_next_5s_all, acc_eval_5s),
        "acc_strict_next_5s_prec_cold_evaluable_pct": pct(acc_next_5s_cold, acc_eval_5s),
        "acc_strict_next_5s_ready_prec_cold_evaluable_pct": pct(acc_next_5s_ready_cold, acc_eval_5s),
        "acc_strict_next_5s_cold_recall_pct": pct(acc_next_5s_cold, n_cold),
        "acc_strict_next_5s_ready_cold_recall_pct": pct(acc_next_5s_ready_cold, n_cold),
        "acc_same_fn_5s_cold_hits": same_fn_5s,
        "acc_same_fn_5s_cold_full_hits": same_fn_5s_full,
        "acc_same_fn_5s_cold_partial_hits": same_fn_5s_partial,
        "acc_same_fn_5s_cold_recall_pct": pct(same_fn_5s, n_cold),
        "acc_warm_pool_only_hits_gt_5s": late_gt5s,
    }
    return pooled, req_cov_df, p_acc_counts


def evaluate_subset_full_metrics(subset_name, variant_label, oof_probs, pws_by_sid, fold_df, data, save_hits=True):
    df = data["df"]
    elig = data["elig"]
    reqs_df = data["reqs_df"]
    sessions_df = data["sessions_df"]
    y = df["next_target_fn"].astype(str).map(CLS_TO_IDX).fillna(-1).to_numpy(dtype=int)
    g_samples = df["participant_code"].astype(str).to_numpy()
    participants = sorted(df["participant_code"].astype(str).unique())

    prob_m = compute_prob_metrics(y, oof_probs, elig)
    sim_res = simulate_prewarms(reqs_df, pws_by_sid, sessions_df=sessions_df, enforce_slots=True)
    op_m = dict(sim_res["summary"])
    hits_df = sim_res["hits"]
    issues_df = sim_res["issues"]

    if save_hits:
        tag = subset_name if variant_label == "SelectedML" else f"{subset_name}_{variant_label}"
        hits_df.to_csv(os.path.join(PRED_DIR, f"hits_{tag}.csv"), index=False)
        issues_df.to_csv(os.path.join(PRED_DIR, f"issues_{tag}.csv"), index=False)

    cold_df = hits_df[hits_df["already_warm"] == 0].copy()
    cold_hits = cold_df[cold_df["hit_type"].isin(["full", "partial"])]
    op_m["p95_js_floor_ms"] = js_floor_quantile(cold_df["policy_latency_ms"], 0.95)
    op_m["median_hit_lead_ms"] = round(float(cold_hits["lead_ms"].median()), 1) if len(cold_hits) else 0.0

    # Corrected 3-way motion breakdown (22 opening pre-sample vs 89 true motion vs 107 zero-motion)
    first_smp_by_sid = df.groupby("session_id")["t_ms"].min().to_dict()
    cold_df["no_prior_smp"] = [int(rt < first_smp_by_sid[str(sid)]) for sid, rt in zip(cold_df["session_id"], cold_df["request_t_ms"])]
    cold_df["lead_le_5s"] = (
        cold_df["hit_type"].isin(["full", "partial"])
        & cold_df["lead_ms"].notna()
        & (cold_df["lead_ms"] > 0)
        & (cold_df["lead_ms"] <= 5000.0)
    ).astype(int)
    cold_df["lead_gt_5s"] = (
        cold_df["hit_type"].isin(["full", "partial"])
        & cold_df["lead_ms"].notna()
        & (cold_df["lead_ms"] > 5000.0)
    ).astype(int)

    nps_df = cold_df[cold_df["no_prior_smp"] == 1]
    tmot_df = cold_df[(cold_df["is_zero_motion_click"] == 0) & (cold_df["no_prior_smp"] == 0)]
    zm_df = cold_df[cold_df["is_zero_motion_click"] == 1]
    assert len(nps_df) == 22 and len(tmot_df) == 89 and len(zm_df) == 107

    pct = lambda a, b: round(100.0 * a / b, 1) if b else 0.0
    motion_3way = {
        "opening_pre_sample_n": 22,
        "opening_pre_sample_hits": int(nps_df["hit_type"].isin(["full", "partial"]).sum()),
        "opening_pre_sample_recall_pct": pct(int(nps_df["hit_type"].isin(["full", "partial"]).sum()), 22),
        "true_motion_n": 89,
        "true_motion_hits": int(tmot_df["hit_type"].isin(["full", "partial"]).sum()),
        "true_motion_recall_pct": pct(int(tmot_df["hit_type"].isin(["full", "partial"]).sum()), 89),
        "zero_motion_n": 107,
        "zero_motion_hits": int(zm_df["hit_type"].isin(["full", "partial"]).sum()),
        "zero_motion_recall_pct": pct(int(zm_df["hit_type"].isin(["full", "partial"]).sum()), 107),
    }

    s5_m, req_cov_df, p_acc_counts = evaluate_strict_5s_v21(pws_by_sid, sim_res, data)

    # Build per-participant metrics (N=22)
    fold_lookup = fold_df.set_index("participant").to_dict("index")
    p_rows = []
    for p_code in participants:
        pm_elig = (g_samples == p_code) & elig
        p_prob = compute_prob_metrics(y, oof_probs, pm_elig)
        p_cold = cold_df[cold_df["participant_code"].astype(str) == p_code]
        p_iss = issues_df[issues_df["participant_code"].astype(str) == p_code] if len(issues_df) else issues_df
        p_cov = req_cov_df[req_cov_df["participant_code"].astype(str) == p_code]
        p_nps = p_cold[p_cold["no_prior_smp"] == 1]
        p_tmot = p_cold[(p_cold["is_zero_motion_click"] == 0) & (p_cold["no_prior_smp"] == 0)]
        p_zm = p_cold[p_cold["is_zero_motion_click"] == 1]

        n_c = len(p_cold)
        n_full = int((p_cold["hit_type"] == "full").sum())
        n_part = int((p_cold["hit_type"] == "partial").sum())
        n_hits = n_full + n_part
        n_itot = int(len(p_iss))
        n_ihit = int((p_iss["hit"] == 1).sum()) if n_itot else 0
        n_iwst = int((p_iss["wasted"] == 1).sum()) if n_itot else 0
        raw_5s_c = int(p_cov["has_raw_elig"].sum()) if len(p_cov) else 0
        raw_5s_r = int(p_cov["has_raw_ready"].sum()) if len(p_cov) else 0
        acc_p = p_acc_counts[p_code]
        fr = fold_lookup[p_code]

        p_rows.append(
            {
                "subset": subset_name,
                "variant": variant_label,
                "participant_code": p_code,
                "n_elig": p_prob["n_elig"],
                "cold_requests": n_c,
                "selected_model": "RandomForest" if variant_label == "RF_Only" else fr["selected_model"],
                "ml_fixed_th": fr["rf_fixed_th"] if variant_label == "RF_Only" else fr["ml_fixed_th"],
                "top1_acc": p_prob["top1_acc"],
                "macro_f1_8fns": p_prob["macro_f1_8fns"],
                "log_loss_clip1e6": p_prob["log_loss_clip1e6"],
                "log_loss_raw": p_prob["log_loss_raw"],
                "multiclass_brier": p_prob["multiclass_brier"],
                "top_label_ece_15bins": p_prob["top_label_ece_15bins"],
                "raw_5s_cold_covered": raw_5s_c,
                "raw_5s_cold_coverage_pct": pct(raw_5s_c, n_c),
                "raw_5s_cold_ready": raw_5s_r,
                "raw_5s_cold_ready_pct": pct(raw_5s_r, n_c),
                "acc_evaluable_5s": acc_p["acc_eval"],
                "acc_strict_next_5s_cold_hits": acc_p["acc_next_5s_cold"],
                "acc_strict_next_5s_cold_recall_pct": pct(acc_p["acc_next_5s_cold"], n_c),
                "acc_strict_next_5s_ready_cold": acc_p["acc_next_5s_ready_cold"],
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
                "opening_pre_sample_n": len(p_nps),
                "opening_pre_sample_hits": int(p_nps["hit_type"].isin(["full", "partial"]).sum()),
                "true_motion_n": len(p_tmot),
                "true_motion_hits": int(p_tmot["hit_type"].isin(["full", "partial"]).sum()),
                "zero_motion_n": len(p_zm),
                "zero_motion_hits": int(p_zm["hit_type"].isin(["full", "partial"]).sum()),
            }
        )
    p_df = pd.DataFrame(p_rows)

    th_col = "rf_fixed_th" if variant_label == "RF_Only" else "ml_fixed_th"
    model_counts = (
        {"RandomForest": 22}
        if variant_label == "RF_Only"
        else fold_df["selected_model"].value_counts().to_dict()
    )

    agg_row = {
        "subset": subset_name,
        "variant": variant_label,
        "prior_sk180_alias": PRIOR_SK180_ALIASES[subset_name],
        "n_features": len(data["subsets"][subset_name]),
        "selected_models_22folds": json.dumps(model_counts),
        "th_median": round(float(fold_df[th_col].median()), 3),
        "th_q25": round(float(fold_df[th_col].quantile(0.25)), 3),
        "th_q75": round(float(fold_df[th_col].quantile(0.75)), 3),
        **{f"prob_{k}": v for k, v in prob_m.items()},
        "pmean_log_loss_clip1e6": round(float(p_df["log_loss_clip1e6"].mean()), 4),
        "psd_log_loss_clip1e6": round(float(p_df["log_loss_clip1e6"].std(ddof=1)), 4),
        "pmean_top1_acc": round(float(p_df["top1_acc"].mean()), 4),
        "psd_top1_acc": round(float(p_df["top1_acc"].std(ddof=1)), 4),
        "pmean_ece_15bins": round(float(p_df["top_label_ece_15bins"].mean()), 4),
        "psd_ece_15bins": round(float(p_df["top_label_ece_15bins"].std(ddof=1)), 4),
        **{f"s5_{k}": v for k, v in s5_m.items()},
        "pmean_raw_5s_cold_coverage_pct": round(float(p_df["raw_5s_cold_coverage_pct"].mean()), 2),
        "psd_raw_5s_cold_coverage_pct": round(float(p_df["raw_5s_cold_coverage_pct"].std(ddof=1)), 2),
        "pmean_acc_strict_next_5s_cold_recall_pct": round(float(p_df["acc_strict_next_5s_cold_recall_pct"].mean()), 2),
        "psd_acc_strict_next_5s_cold_recall_pct": round(float(p_df["acc_strict_next_5s_cold_recall_pct"].std(ddof=1)), 2),
        **{f"op90_{k}": v for k, v in op_m.items()},
        "pmean_op_90s_cold_recall_pct": round(float(p_df["op_90s_cold_recall_pct"].mean()), 2),
        "psd_op_90s_cold_recall_pct": round(float(p_df["op_90s_cold_recall_pct"].std(ddof=1)), 2),
        "pmean_op_90s_mean_saved_ms": round(float(p_df["op_90s_mean_saved_ms"].mean()), 2),
        "psd_op_90s_mean_saved_ms": round(float(p_df["op_90s_mean_saved_ms"].std(ddof=1)), 2),
        **{f"motion3way_{k}": v for k, v in motion_3way.items()},
    }
    return agg_row, p_df, sim_res


# ==============================================================================
# 5. CONTROL PARITY GATE AGAINST OFFICIAL PAPER CSVs
# ==============================================================================
def verify_full99_control_gate(full_res, data):
    agg_row, _, _ = evaluate_subset_full_metrics(
        "Full_99",
        "SelectedML",
        full_res["oof_selected"],
        full_res["pws_selected"],
        full_res["fold_df"],
        data,
        save_hits=False,
    )

    with zipfile.ZipFile(OFFICIAL_ZIP) as z:
        ref_cmp = pd.read_csv(z.open("nested_lopo_comparison.csv"))
        ref_fp = pd.read_csv(z.open("nested_fold_hyperparams.csv"))
        ref_prob = pd.read_csv(z.open("nested_probability_quality.csv")).iloc[0]

    with zipfile.ZipFile(SOURCE_ZIP) as z:
        ref_oof = pd.read_csv(z.open("audit_reports/oof_v1_2_03a_global_oof_metrics.csv")).iloc[0]
        ref_v21 = pd.read_csv(z.open("audit_reports/v2_1_06_strict_5s_vs_90s_accepted.csv"))
        ref_v21_ml = ref_v21[ref_v21["policy"] == "Selected ML (Fixed)"].iloc[0]

    ref_ml = ref_cmp[ref_cmp["method"] == "Selected ML Fixed (Nested)"].iloc[0]

    # Fold-level comparison
    merged_folds = full_res["fold_df"].merge(ref_fp, on="participant", suffixes=("_new", "_ref"))
    n_rf_wins = int((merged_folds["selected_model_new"] == "RandomForest").sum())
    th_diffs = (merged_folds["ml_fixed_th_new"] - merged_folds["ml_fixed_th_ref"]).abs()
    n_th_exact = int((th_diffs < 1e-9).sum())

    checks = [
        ("Selected RF folds (out of 22)", 22, n_rf_wins, 0.0),
        ("Top-1 Accuracy", float(ref_oof["top1_accuracy"]), agg_row["prob_top1_acc"], 0.0020),
        ("8-fn Macro-F1", float(ref_prob["macro_f1_8fns"]), agg_row["prob_macro_f1_8fns"], 0.0020),
        ("8-fn Macro OvR AP", float(ref_oof["macro_ovr_ap_8fns"]), agg_row["prob_macro_ovr_ap_8fns"], 0.0020),
        ("Log-loss (clip 1e-6)", float(ref_prob["log_loss"]), agg_row["prob_log_loss_clip1e6"], 0.0020),
        ("Log-loss (raw)", float(ref_oof["log_loss_unclipped_sklearn_default"]), agg_row["prob_log_loss_raw"], 0.0030),
        ("Top-label ECE (15-bin)", float(ref_prob["top_label_ece_15bins"]), agg_row["prob_top_label_ece_15bins"], 0.0020),
        ("90s Operational Recall (%)", float(ref_ml["overall_recall_pct"]), agg_row["op90_overall_recall_pct"], 1.5),
        ("90s Precision (%)", float(ref_ml["precision_pct"]), agg_row["op90_precision_pct"], 1.5),
        ("90s Wasted Prewarms", float(ref_ml["issues_wasted"]), agg_row["op90_issues_wasted"], 3.0),
        ("90s Mean Saved / Cold (ms)", float(ref_ml["mean_saved_per_cold_ms"]), agg_row["op90_mean_saved_per_cold_ms"], 25.0),
        ("90s p95 Latency (ms)", float(ref_ml["p95_latency_ms"]), agg_row["op90_p95_latency_ms"], 50.0),
        ("Strict 5s Cold Recall (%)", float(ref_v21_ml["acc_strict_next_5s_cold_recall_pct"]), agg_row["s5_acc_strict_next_5s_cold_recall_pct"], 1.5),
    ]

    print("\n=== MANDATORY CONTROL GATE: Full_99 (sklearn 1.6.1) vs OFFICIAL PAPER ===")
    print(f"{'Metric':32s} | {'Official':>10s} | {'sk161 New':>10s} | {'Delta':>10s} | {'Tol':>8s} | {'Status'}")
    print("-" * 92)
    gate_rows = []
    all_passed = True
    for name, ref_v, new_v, tol in checks:
        delta = new_v - ref_v
        ok = abs(delta) <= tol + 1e-12
        if not ok:
            all_passed = False
        st = "PASS" if ok else "FAIL"
        print(f"{name:32s} | {ref_v:10.4f} | {new_v:10.4f} | {delta:+10.4f} | {tol:8.4f} | {st}")
        gate_rows.append({"metric": name, "official": ref_v, "sk161_full99": new_v, "delta": round(delta, 6), "tolerance": tol, "status": st})

    print(f"\nFold threshold exact matches: {n_th_exact}/22 | max |th_new - th_ref| = {th_diffs.max():.3f}")
    if th_diffs.max() > 1e-9:
        diff_sub = merged_folds[th_diffs > 1e-9][["participant", "ml_fixed_th_ref", "ml_fixed_th_new", "inner_ll_RandomForest"]]
        print("Fold threshold differences:\n", diff_sub.to_string(index=False))

    pd.DataFrame(gate_rows).to_csv(os.path.join(AUDIT_DIR, "control_gate_check.csv"), index=False)
    merged_folds.to_csv(os.path.join(AUDIT_DIR, "control_gate_fold_diff.csv"), index=False)
    return all_passed, gate_rows, merged_folds


# ==============================================================================
# 6. PAIRED PARTICIPANT STATISTICAL TESTS (N=22, WILCOXON + BOOTSTRAP + HOLM/BONF)
# ==============================================================================
def holm_bonferroni(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def compute_statistical_comparisons(p_df):
    rng = np.random.default_rng(SEED)
    metrics_spec = [
        ("op_90s_mean_saved_ms", "ms", "higher_better"),
        ("op_90s_cold_recall_pct", "pp", "higher_better"),
        ("acc_strict_next_5s_cold_recall_pct", "pp", "higher_better"),
        ("raw_5s_cold_coverage_pct", "pp", "higher_better"),
        ("log_loss_clip1e6", "nats", "lower_better"),
        ("macro_f1_8fns", "score", "higher_better"),
    ]

    # Compare within SelectedML (exact original 4-model nested pipeline)
    ml_df = p_df[p_df["variant"] == "SelectedML"].copy()
    available_subsets = set(ml_df["subset"].unique())

    primary_contrasts = [
        ("Primary_vs_Full99", "Full_99", s)
        for s in SUBSET_ORDER
        if s != "Full_99" and s in available_subsets
    ]
    secondary_contrasts = [
        ("Secondary_Mechanism", "NoKinematics", "ContextOnly"),
        ("Secondary_Mechanism", "Pointer_DOM_Hover_NoContext", "PurePointerKinematics_Position"),
        ("Secondary_Mechanism", "AllPointer_DOM_Hover_NoContext", "Pointer_DOM_Hover_NoContext"),
        ("Secondary_Mechanism", "NoKinematics", "Pointer_DOM_Hover_NoContext"),
        ("Secondary_Mechanism", "ContextOnly", "RouteAppOnly"),
    ]
    secondary_contrasts = [c for c in secondary_contrasts if c[1] in available_subsets and c[2] in available_subsets]

    all_stat_rows = []
    for family_name, contrasts in [("Primary_vs_Full99", primary_contrasts), ("Secondary_Mechanism", secondary_contrasts)]:
        if not contrasts:
            continue
        m_comp = len(contrasts)
        for metric_col, unit, direction in metrics_spec:
            fam_rows = []
            raw_ps = []
            for _, sub_a, sub_b in contrasts:
                sa = ml_df[ml_df["subset"] == sub_a].set_index("participant_code")[metric_col]
                sb = ml_df[ml_df["subset"] == sub_b].set_index("participant_code")[metric_col]
                users = sorted(sa.index)
                assert len(users) == 22 and list(sb.loc[users].index) == users
                diff = (sa.loc[users] - sb.loc[users]).to_numpy(float)
                p2 = 1.0 if np.all(diff == 0.0) else float(wilcoxon(diff, alternative="two-sided")[1])
                boots = [rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(5000)]
                ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
                if direction == "higher_better":
                    n_a_better = int((diff > 0).sum())
                    n_b_better = int((diff < 0).sum())
                else:
                    n_a_better = int((diff < 0).sum())
                    n_b_better = int((diff > 0).sum())
                n_tied = int((diff == 0).sum())

                raw_ps.append(p2)
                fam_rows.append(
                    {
                        "family": family_name,
                        "comparison": f"{sub_a} minus {sub_b}",
                        "subset_A": sub_a,
                        "subset_B": sub_b,
                        "metric": metric_col,
                        "unit": unit,
                        "direction": direction,
                        "n_participants": len(users),
                        "A_better_count": n_a_better,
                        "tied_count": n_tied,
                        "B_better_count": n_b_better,
                        "mean_diff_A_minus_B": round(float(diff.mean()), 4),
                        "sd_diff": round(float(diff.std(ddof=1)), 4),
                        "median_diff_A_minus_B": round(float(np.median(diff)), 4),
                        "ci95_lo": round(float(ci_lo), 4),
                        "ci95_hi": round(float(ci_hi), 4),
                        "wilcoxon_2sided_p": round(p2, 6),
                        "bonferroni_m": m_comp,
                        "bonferroni_p": round(min(1.0, p2 * m_comp), 6),
                    }
                )
            holm_ps = holm_bonferroni(raw_ps)
            for row, hp in zip(fam_rows, holm_ps):
                row["holm_bonferroni_p"] = round(float(hp), 6)
                row["sig_uncorrected_0_05"] = bool(row["wilcoxon_2sided_p"] < 0.05)
                row["sig_bonferroni_0_05"] = bool(row["bonferroni_p"] < 0.05)
                row["sig_holm_0_05"] = bool(row["holm_bonferroni_p"] < 0.05)
                all_stat_rows.append(row)

    stats_df = pd.DataFrame(all_stat_rows)
    stats_df.to_csv(os.path.join(AUDIT_DIR, "statistical_comparisons.csv"), index=False)
    return stats_df


# ==============================================================================
# 7. ENVIRONMENT PROVENANCE EXPORT
# ==============================================================================
def write_environment_provenance(data):
    tracked = {
        "sessions.csv": os.path.join(OUT_DIR, "sessions.csv"),
        "labeled.csv": os.path.join(OUT_DIR, "labeled.csv"),
        "target_map.csv": os.path.join(OUT_DIR, "target_map.csv"),
        "events.csv": os.path.join(OUT_DIR, "events.csv"),
        "fn_calls.csv": os.path.join(OUT_DIR, "fn_calls.csv"),
        "rule_baseline_hits.csv": os.path.join(OUT_DIR, "rule_baseline_hits.csv"),
        "rule_baseline_issues.csv": os.path.join(OUT_DIR, "rule_baseline_issues.csv"),
        "ml/config.py": os.path.join(ML_ROOT, "ml", "config.py"),
        "ml/features.py": os.path.join(ML_ROOT, "ml", "features.py"),
        "ml/simulator.py": os.path.join(ML_ROOT, "ml", "simulator.py"),
        "ml/baselines.py": os.path.join(ML_ROOT, "ml", "baselines.py"),
        "ml/train_eval.py": os.path.join(ML_ROOT, "ml", "train_eval.py"),
    }
    hashes = {k: sha256_file(p) for k, p in tracked.items() if os.path.isfile(p)}
    env_info = {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "packages": {
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "colab_snapshot_reference": {
            "python_version": "3.13.18 (Linux GCC 13.3.0)",
            "scikit-learn": "1.6.1",
            "numpy": "2.4.6",
            "pandas": "2.2.3",
            "scipy": "1.16.3",
        },
        "input_hashes_sha256": hashes,
    }
    with open(os.path.join(AUDIT_DIR, "environment_report.json"), "w", encoding="utf-8") as f:
        json.dump(env_info, f, indent=2)
    return env_info


# ==============================================================================
# MAIN ENTRYPOINT
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Independent Feature-Group Ablation Rerun (scikit-learn==1.6.1)")
    parser.add_argument("--only", type=str, default=",".join(SUBSET_ORDER), help="Comma-separated subset names to run")
    parser.add_argument("--analyze-only", action="store_true", help="Aggregate already-completed checkpoints without training")
    parser.add_argument("--verify-control", action="store_true", help="Run mandatory Full_99 parity gate against official paper CSVs")
    parser.add_argument("--allow-any-sklearn", action="store_true", help="Disable strict sklearn==1.6.1 assertion (NOT for official audit)")
    args = parser.parse_args()

    if not args.allow_any_sklearn:
        assert sklearn.__version__ == "1.6.1", (
            f"ENVIRONMENT PARITY ERROR: Expected scikit-learn==1.6.1, got {sklearn.__version__}!"
        )

    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(PRED_DIR, exist_ok=True)

    data = load_boundary_clean_dataset()
    atomic_groups, subsets = build_feature_groups(data["fcols"])
    data["subsets"] = subsets
    save_feature_group_artifacts(data["fcols"], atomic_groups, subsets)
    write_environment_provenance(data)

    if not args.analyze_only:
        requested = [s.strip() for s in args.only.split(",") if s.strip()]
        for s in requested:
            assert s in subsets, f"Unknown subset {s}. Valid: {SUBSET_ORDER}"
        for s in requested:
            run_subset_nested_lopo(s, subsets[s], data)

    if args.verify_control or (not args.analyze_only and args.only.strip() == "Full_99"):
        full_res = load_subset_from_checkpoints("Full_99", data)
        assert full_res is not None, "Full_99 checkpoints not found!"
        passed, _, _ = verify_full99_control_gate(full_res, data)
        if not passed:
            print("\nMANDATORY CONTROL GATE FAILED — EXITING WITHOUT RUNNING FURTHER ANALYSIS.")
            sys.exit(2)

    # Aggregate all completed subsets available in checkpoints
    agg_rows, p_dfs = [], []
    for s in SUBSET_ORDER:
        res = load_subset_from_checkpoints(s, data)
        if res is None:
            continue
        agg_sel, p_sel, _ = evaluate_subset_full_metrics(
            s, "SelectedML", res["oof_selected"], res["pws_selected"], res["fold_df"], data, save_hits=True
        )
        agg_rows.append(agg_sel)
        p_dfs.append(p_sel)
        # If any fold picked a non-RF model, also evaluate RF_Only for apples-to-apples comparison
        if (res["fold_df"]["selected_model"] != "RandomForest").any():
            agg_rf, p_rf, _ = evaluate_subset_full_metrics(
                s, "RF_Only", res["oof_rf_ref"], res["pws_rf"], res["fold_df"], data, save_hits=True
            )
            agg_rows.append(agg_rf)
            p_dfs.append(p_rf)

    if agg_rows:
        agg_df = pd.DataFrame(agg_rows)
        all_p_df = pd.concat(p_dfs, ignore_index=True)
        agg_df.to_csv(os.path.join(AUDIT_DIR, "aggregate_metrics.csv"), index=False)
        all_p_df.to_csv(os.path.join(AUDIT_DIR, "per_participant_metrics.csv"), index=False)
        print(f"\nSaved aggregate_metrics.csv ({len(agg_df)} rows) & per_participant_metrics.csv ({len(all_p_df)} rows)")
        if "Full_99" in set(agg_df["subset"]) and len(set(agg_df["subset"])) >= 2:
            stats_df = compute_statistical_comparisons(all_p_df)
            print(f"Saved statistical_comparisons.csv ({len(stats_df)} rows)")


if __name__ == "__main__":
    main()
