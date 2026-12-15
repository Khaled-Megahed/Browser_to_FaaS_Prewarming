"""Strictly causal deterministic DOM-Hover-Only FaaS prewarming baseline.

This module uses ONLY:
  - Causal DOM target_id -> target_fn mapping (target_map entries with t_ms <= sample.t_ms)
  - Browser-recorded DOM hover target (dom_hover_id)
  - Causal browser DOM hover duration (dom_hover_ms)
  - Standard causal runtime suppression gate (tui_now, hid_now, has_vis)

It explicitly excludes pointer kinematics, pointer trajectories, DOM geometry/cosine
alignment, route templates, application state, scroll velocity/depth, ML inference,
and any future events or labels.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from ml.config import DEFAULT_KEEP_ALIVE_MS, DEFAULT_MAX_WARM, FUNCTIONS
from ml.simulator import simulate_prewarms


def build_causal_dom_hover_series(
    labeled_clean: pd.DataFrame,
    tmap_clean: pd.DataFrame,
    functions: Sequence[str] = FUNCTIONS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """Build strictly causal per-sample DOM hover function, duration, and target IDs.

    Verifies 0 causal misses relative to full-session target_map lookup and enforces
    that only target_map rows with tmap.t_ms <= sample.t_ms are visible at decision time.
    """
    fn_set = set(functions)

    # Full-session reference lookup solely for causal-parity verification audit
    full_smap, full_gmap = {}, {}
    if len(tmap_clean) > 0:
        clean_tm = tmap_clean.dropna(subset=["target_id", "target_fn"])
        for sid, tid, tfn in zip(
            clean_tm["session_id"].astype(str),
            clean_tm["target_id"].astype(str),
            clean_tm["target_fn"].astype(str),
        ):
            if tfn in fn_set:
                full_smap[(sid, tid)] = tfn
                full_gmap.setdefault(tid, tfn)

    tm_by_sid = {}
    tmap_sorted = tmap_clean.copy()
    tmap_sorted["session_id"] = tmap_sorted["session_id"].astype(str)
    tmap_sorted["t_ms"] = pd.to_numeric(tmap_sorted["t_ms"], errors="coerce")
    tmap_sorted = tmap_sorted.sort_values(["session_id", "t_ms"], kind="mergesort")
    for sid, g in tmap_sorted.groupby("session_id", sort=False):
        tm_by_sid[str(sid)] = (
            g["t_ms"].to_numpy(float),
            g["target_id"].fillna("").astype(str).to_numpy(),
            g["target_fn"].fillna("").astype(str).to_numpy(),
        )

    n = len(labeled_clean)
    dom_hover_id = labeled_clean["dom_hover_id"].fillna("").astype(str).to_numpy()
    dom_hover_ms = (
        pd.to_numeric(labeled_clean["dom_hover_ms"], errors="coerce")
        .fillna(0.0)
        .clip(lower=0.0)
        .to_numpy(float)
    )
    dom_hover_fn = np.empty(n, dtype=object)
    dom_hover_fn[:] = ""

    causal_misses = 0
    causal_mismatches = 0
    unmapped_nonempty = 0

    ts_all = pd.to_numeric(labeled_clean["t_ms"], errors="coerce").to_numpy(float)
    for sid, idxs in labeled_clean.groupby("session_id", sort=False).indices.items():
        sid_s = str(sid)
        tm_t, tm_id, tm_fn = tm_by_sid.get(
            sid_s,
            (np.array([], dtype=float), np.array([], dtype=object), np.array([], dtype=object)),
        )
        ptr = 0
        seen: Dict[str, str] = {}
        # idxs follow labeled_clean sort order (session_id, t_ms)
        for i in idxs:
            t_cur = float(ts_all[i])
            while ptr < len(tm_t) and tm_t[ptr] <= t_cur:
                tid_m = str(tm_id[ptr])
                fn_m = str(tm_fn[ptr])
                if fn_m in fn_set and tid_m:
                    seen[tid_m] = fn_m
                ptr += 1

            tid_h = dom_hover_id[i]
            if not tid_h:
                continue
            c_fn = seen.get(tid_h, "")
            ref_fn = full_smap.get((sid_s, tid_h), full_gmap.get(tid_h, ""))
            if ref_fn and not c_fn:
                causal_misses += 1
            elif ref_fn and c_fn and ref_fn != c_fn:
                causal_mismatches += 1
            if not c_fn:
                unmapped_nonempty += 1
            dom_hover_fn[i] = c_fn

    audit = {
        "total_samples": int(n),
        "dom_hover_nonempty": int((dom_hover_id != "").sum()),
        "dom_hover_valid_fn": int((dom_hover_fn != "").sum()),
        "dom_hover_unmapped_nonempty": int(unmapped_nonempty),
        "causal_misses": int(causal_misses),
        "causal_mismatches": int(causal_mismatches),
    }
    assert causal_misses == 0, f"Causal target_map miss detected: {causal_misses}"
    assert causal_mismatches == 0, f"Causal target_map mismatch detected: {causal_mismatches}"
    return dom_hover_fn, dom_hover_ms, dom_hover_id, audit


def generate_dom_hover_prewarms(
    meta_df: pd.DataFrame,
    dom_hover_fn: np.ndarray,
    dom_hover_ms: np.ndarray,
    dom_hover_id: np.ndarray,
    tui_now_arr: np.ndarray,
    hid_now_arr: np.ndarray,
    has_vis_arr: np.ndarray,
    t_hover_ms: float,
    edge_only: bool = False,
) -> Tuple[Dict[str, List[Tuple[float, str, float]]], List[Dict]]:
    """Generate deterministic speculative prewarm candidates from DOM hover state.

    When edge_only=False (primary protocol matching continuous ML/Rule evaluation
    fed into simulator.apply_slot_constraints), emits a candidate at every
    ungated timestamp where the hovered target maps to f in FUNCTIONS and
    dom_hover_ms >= t_hover_ms. Downstream apply_slot_constraints deduplicates
    and enforces warm/maxWarm=2 state identically across baselines.

    When edge_only=True (secondary diagnostic), emits only on the first ungated
    tick crossing dom_hover_ms >= t_hover_ms per continuous DOM target hover episode.
    """
    ts = pd.to_numeric(meta_df["t_ms"], errors="coerce").to_numpy(float)
    sids_meta = meta_df["session_id"].astype(str)
    pcodes = meta_df["participant_code"].astype(str).to_numpy()
    pws_by_sid: Dict[str, List[Tuple[float, str, float]]] = {}
    cand_rows: List[Dict] = []

    for sid, idxs in meta_df.groupby(sids_meta, sort=False).indices.items():
        sid_s = str(sid)
        pws: List[Tuple[float, str, float]] = []
        prev_tid = ""
        prev_ms = -1.0
        fired_episode = False

        for i in idxs:
            if tui_now_arr[i] == 1 or hid_now_arr[i] == 1 or has_vis_arr[i] == 0:
                prev_tid = ""
                prev_ms = -1.0
                fired_episode = False
                continue

            fn = str(dom_hover_fn[i])
            tid = str(dom_hover_id[i])
            ms = float(dom_hover_ms[i])

            if not fn or not tid:
                prev_tid = ""
                prev_ms = -1.0
                fired_episode = False
                continue

            new_episode = (tid != prev_tid) or (ms < prev_ms)
            if new_episode:
                fired_episode = False
            prev_tid = tid
            prev_ms = ms

            if ms >= float(t_hover_ms):
                is_first_edge = not fired_episode
                fired_episode = True
                if (not edge_only) or is_first_edge:
                    t_cur = float(ts[i])
                    pws.append((t_cur, fn, ms))
                    cand_rows.append(
                        {
                            "session_id": sid_s,
                            "participant_code": str(pcodes[i]),
                            "t_ms": t_cur,
                            "dom_hover_id": tid,
                            "fn": fn,
                            "dom_hover_ms": round(ms, 1),
                            "episode_onset": int(is_first_edge),
                        }
                    )

        pws_by_sid[sid_s] = pws

    return pws_by_sid, cand_rows


def score_summary(summary_dict: Dict, w: float = 4.0) -> float:
    """Official policy selection objective: MeanSaved_ms - W * issues_wasted."""
    return float(summary_dict["mean_saved_per_cold_ms"]) - float(w) * float(summary_dict["issues_wasted"])


def select_t_hover_inner_cv(
    outer_fold_idx: int,
    p_test: str,
    tr_df: pd.DataFrame,
    tr_dom_fn: np.ndarray,
    tr_dom_ms: np.ndarray,
    tr_dom_id: np.ndarray,
    tr_tui: np.ndarray,
    tr_hid: np.ndarray,
    tr_vis: np.ndarray,
    tr_reqs: pd.DataFrame,
    tr_sessions: pd.DataFrame,
    t_hover_grid: Sequence[float],
    inner_folds: int = 3,
    w: float = 4.0,
    keep_alive_ms: float = DEFAULT_KEEP_ALIVE_MS,
    max_warm: int = DEFAULT_MAX_WARM,
    edge_only: bool = False,
) -> Tuple[float, List[Dict]]:
    """Select one global T_hover per outer fold strictly from inner 3-fold GroupKFold.

    Exact structural parity with run_ablation_sk161.py: prewarms are generated over
    the 3 disjoint inner-validation participant partitions, pooled across the 21
    outer-training participants, and scored once using score_summary(..., W=4.0).
    Deterministic tie-breaker:
      1) Highest score_w4 (within atol=1e-9)
      2) Fewest issues_wasted
      3) Highest T_hover (least aggressive)
    """
    tr_parts = np.array(sorted(tr_df["participant_code"].astype(str).unique()))
    assert p_test not in set(tr_parts) and len(tr_parts) == 21
    p_tr_arr = tr_df["participant_code"].astype(str).to_numpy()
    sids_tr = tr_df["session_id"].astype(str).to_numpy()

    inner_splits = [
        (set(tr_parts[itr]), set(tr_parts[ite]))
        for itr, ite in GroupKFold(n_splits=inner_folds).split(tr_parts, groups=tr_parts)
    ]

    grid_records: List[Dict] = []
    summaries_by_th: Dict[float, Dict] = {}

    for th in t_hover_grid:
        pooled_pws: Dict[str, List[Tuple[float, str, float]]] = {}
        # Generate strictly per inner-validation split (no cross-fold contamination)
        for _, te_ps in inner_splits:
            in_mask = np.isin(p_tr_arr, list(te_ps))
            in_df = tr_df.loc[in_mask].reset_index(drop=True)
            in_pws, _ = generate_dom_hover_prewarms(
                in_df,
                tr_dom_fn[in_mask],
                tr_dom_ms[in_mask],
                tr_dom_id[in_mask],
                tr_tui[in_mask],
                tr_hid[in_mask],
                tr_vis[in_mask],
                t_hover_ms=th,
                edge_only=edge_only,
            )
            # Assert fold disjointness on session ownership
            allowed_sids = set(sids_tr[in_mask])
            assert set(in_pws.keys()) == allowed_sids
            pooled_pws.update(in_pws)

        sim_res = simulate_prewarms(
            tr_reqs,
            pooled_pws,
            sessions_df=tr_sessions,
            keep_alive_ms=keep_alive_ms,
            max_warm=max_warm,
        )
        s = sim_res["summary"]
        sc = score_summary(s, w=w)
        summaries_by_th[float(th)] = {**s, "score_w4": sc}
        grid_records.append(
            {
                "outer_fold": int(outer_fold_idx),
                "held_out_participant": str(p_test),
                "t_hover_ms": int(th),
                "score_w4": round(sc, 4),
                "mean_saved_per_cold_ms": s["mean_saved_per_cold_ms"],
                "issues_total": s["issues_total"],
                "issues_hit": s["issues_hit"],
                "issues_wasted": s["issues_wasted"],
                "overall_recall_pct": s["overall_recall_pct"],
                "precision_pct": s["precision_pct"],
                "p95_latency_ms": s["p95_latency_ms"],
                "wasted_mb_s": s["wasted_mb_s"],
                "selected": 0,
            }
        )

    best_score = max(summaries_by_th[float(th)]["score_w4"] for th in t_hover_grid)
    tied = [float(th) for th in t_hover_grid if abs(summaries_by_th[float(th)]["score_w4"] - best_score) <= 1e-9]
    # Deterministic tie-breaking: fewest wasted prewarms, then highest T_hover
    best_th = min(tied, key=lambda th: (int(summaries_by_th[th]["issues_wasted"]), -float(th)))

    for rec in grid_records:
        if float(rec["t_hover_ms"]) == float(best_th):
            rec["selected"] = 1

    return float(best_th), grid_records
