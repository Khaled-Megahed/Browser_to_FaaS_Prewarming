"""Trace-driven prewarming simulator and request-loading utilities.

The simulator implements the project's configured keep-alive abstraction. It
is not a full model of every real FaaS lifecycle detail; in particular, it does
not independently track an initialization that is still in flight.
"""

import os
from typing import Dict, List
import numpy as np
import pandas as pd

from .config import COLD_START_MS, DEFAULT_KEEP_ALIVE_MS, DEFAULT_MAX_WARM, FUNCTION_MEMORY_MB


def _r1(v: float) -> float:
    return round(float(v), 1)


def _pct(a: float, b: float) -> float:
    return round((a / b) * 100.0, 1) if b else 0.0


def _q(vals: List[float], q: float) -> float:
    return _r1(float(np.quantile(np.sort(np.asarray(vals, dtype=float)), q))) if len(vals) else 0.0


def _column(df: pd.DataFrame, name: str, default):
    """Return an existing column or an index-aligned Series of defaults."""
    return df[name] if name in df.columns else pd.Series(default, index=df.index)


def load_requests_from_out(out_dir: str) -> pd.DataFrame:
    hits_p = os.path.join(out_dir, "rule_baseline_hits.csv")
    calls_p = os.path.join(out_dir, "fn_calls.csv")
    if os.path.exists(hits_p):
        df = pd.read_csv(hits_p)
        req = pd.DataFrame({
            "session_id": df["session_id"].astype(str),
            "participant_code": df["participant_code"].astype(str),
            "trial_id": _column(df, "trial_id", "").fillna("").astype(str),
            "request_t_ms": pd.to_numeric(df["request_t_ms"], errors="coerce"),
            "fn": df["fn"].astype(str),
            "cold_start_ms": pd.to_numeric(df["cold_start_ms"], errors="coerce"),
            "is_zero_motion_click": pd.to_numeric(_column(df, "is_zero_motion_click", 0), errors="coerce").fillna(0).astype(int),
        })
    elif os.path.exists(calls_p):
        df = pd.read_csv(calls_p)
        if "is_deduped" in df.columns:
            df = df[pd.to_numeric(df["is_deduped"], errors="coerce").fillna(1) == 1].copy()
        req = pd.DataFrame({
            "session_id": df["session_id"].astype(str),
            "participant_code": df["participant_code"].astype(str),
            "trial_id": _column(df, "trial_id", "").fillna("").astype(str),
            "request_t_ms": pd.to_numeric(df["t_ms"], errors="coerce"),
            "fn": df["fn"].astype(str),
            "cold_start_ms": df["fn"].map(COLD_START_MS).fillna(2000.0),
            "is_zero_motion_click": pd.to_numeric(_column(df, "is_zero_motion_click", 0), errors="coerce").fillna(0).astype(int),
        })
    else:
        raise FileNotFoundError(f"Missing rule_baseline_hits.csv / fn_calls.csv in {out_dir}")
    return req.dropna(subset=["request_t_ms"]).sort_values(["session_id", "request_t_ms"], kind="mergesort").reset_index(drop=True)


def apply_slot_constraints(cands, reqs, keep_alive_ms=DEFAULT_KEEP_ALIVE_MS, max_warm=DEFAULT_MAX_WARM):
    pw_slots, real_warm, accepted = {}, {}, []
    ri, n = 0, len(reqs)
    for t_ms, fn, score in cands:
        while ri < n and reqs[ri][0] <= t_ms:
            rt, rfn = reqs[ri]
            real_warm[rfn] = rt + keep_alive_ms
            pw_slots.pop(rfn, None)
            ri += 1
        for k in [k for k, e in pw_slots.items() if e <= t_ms]:
            del pw_slots[k]
        for k in [k for k, e in real_warm.items() if e <= t_ms]:
            del real_warm[k]
        if fn in pw_slots or fn in real_warm or len(pw_slots) >= max_warm:
            continue
        pw_slots[fn] = t_ms + keep_alive_ms
        accepted.append((t_ms, fn, score))
    return accepted


def simulate_prewarms(requests_df, prewarms_by_session, sessions_df=None,
                      keep_alive_ms=DEFAULT_KEEP_ALIVE_MS, cold_scale=1.0,
                      rtt_ms=0.0, enforce_slots=True, max_warm=DEFAULT_MAX_WARM):
    dev_map = dict(zip(sessions_df["session_id"].astype(str), sessions_df["input_device"].astype(str))) if (sessions_df is not None and "input_device" in sessions_df.columns) else {}
    hit_rows, issue_rows = [], []
    for sid, grp in requests_df.groupby("session_id", sort=False):
        sid = str(sid)
        g = grp.sort_values("request_t_ms")
        p_code, dev = str(g["participant_code"].iloc[0]), dev_map.get(sid, "unknown")
        reqs = list(zip(
            g["request_t_ms"].to_numpy(float), g["fn"].astype(str).to_numpy(),
            g["cold_start_ms"].to_numpy(float), g["is_zero_motion_click"].to_numpy(int),
            g["trial_id"].astype(str).to_numpy(),
        ))
        raw_pws = sorted(prewarms_by_session.get(sid, []), key=lambda x: x[0])
        pws = apply_slot_constraints(raw_pws, [(r[0], r[1]) for r in reqs], keep_alive_ms, max_warm) if enforce_slots else raw_pws
        for idx, (ct, cfn, base_cold, zm, tid) in enumerate(reqs):
            cold = _r1(base_cold * cold_scale)
            # A prior invocation of the same function within keep_alive_ms is
            # treated as warm; initialization-in-flight is not tracked separately.
            already_warm = int(any(reqs[j][1] == cfn and reqs[j][0] < ct and (ct - reqs[j][0]) <= keep_alive_ms for j in range(idx)))
            prior = [p for p in pws if p[1] == cfn and p[0] < ct and (ct - p[0]) <= keep_alive_ms]
            hit_type, lead, saved_ms, r_lat, p_lat = "miss", np.nan, 0.0, cold, cold
            if already_warm:
                hit_type, r_lat, p_lat = "already_warm", 0.0, 0.0
            elif prior:
                raw_lead = ct - prior[0][0]
                eff_lead = max(0.0, raw_lead - rtt_ms)
                lead = _r1(raw_lead)
                if eff_lead > 0.0:
                    saved_ms, p_lat = _r1(min(cold, eff_lead)), _r1(max(0.0, cold - eff_lead))
                    hit_type = "full" if eff_lead >= cold else "partial"
            hit_rows.append({
                "session_id": sid, "participant_code": p_code, "input_device": dev, "trial_id": tid,
                "request_t_ms": ct, "fn": cfn, "issued": int(not already_warm and len(prior) > 0),
                "lead_ms": lead, "cold_start_ms": cold, "already_warm": already_warm, "hit_type": hit_type,
                "saved_ms": saved_ms, "reactive_latency_ms": r_lat, "policy_latency_ms": p_lat,
                "is_zero_motion_click": zm,
            })
        for pt, pfn, score in pws:
            mem_mb = FUNCTION_MEMORY_MB.get(pfn, 256.0)
            cold = _r1(COLD_START_MS.get(pfn, 2000.0) * cold_scale)
            m = next(((rt, rtr) for rt, rfn, _, _, rtr in reqs if rfn == pfn and rt > pt and (rt - pt) <= keep_alive_ms), None)
            if m is not None:
                raw_lead = m[0] - pt
                eff_lead = max(0.0, raw_lead - rtt_ms)
                hit, wasted = (1, 0) if eff_lead > 0.0 else (0, 1)
                saved = _r1(min(cold, eff_lead)) if hit else 0.0
                w_mb_s = 0.0 if hit else mem_mb * (keep_alive_ms / 1000.0)
                tot_mb_s = mem_mb * (max(0.0, raw_lead) / 1000.0) if hit else w_mb_s
                tid = m[1]
            else:
                raw_lead, hit, wasted, saved, tid = np.nan, 0, 1, 0.0, ""
                w_mb_s = tot_mb_s = mem_mb * (keep_alive_ms / 1000.0)
            issue_rows.append({
                "session_id": sid, "participant_code": p_code, "input_device": dev, "trial_id": tid,
                "t_ms": pt, "fn": pfn, "score": round(float(score), 4), "hit": hit, "wasted": wasted,
                "lead_ms": _r1(raw_lead) if not pd.isna(raw_lead) else np.nan, "saved_ms": saved,
                "wasted_mb_s": round(w_mb_s, 2), "total_prewarm_mb_s": round(tot_mb_s, 2),
            })
    hits_df, issues_df = pd.DataFrame(hit_rows), pd.DataFrame(issue_rows)
    return {"hits": hits_df, "issues": issues_df, "summary": summarize_simulation(hits_df, issues_df)}


def summarize_simulation(hits_df: pd.DataFrame, issues_df: pd.DataFrame) -> Dict:
    cold_df = hits_df[hits_df["already_warm"] == 0]
    mot_df = cold_df[cold_df["is_zero_motion_click"] == 0]
    n_cold, n_mot = int(len(cold_df)), int(len(mot_df))
    full_h, part_h = int((cold_df["hit_type"] == "full").sum()), int((cold_df["hit_type"] == "partial").sum())
    tot_h = full_h + part_h
    mot_h = int(mot_df["hit_type"].isin(["full", "partial"]).sum())
    if len(issues_df) > 0:
        itot, ihit, iw = int(len(issues_df)), int((issues_df["hit"] == 1).sum()), int((issues_df["wasted"] == 1).sum())
        w_mbs, t_mbs = round(float(issues_df["wasted_mb_s"].sum()), 1), round(float(issues_df["total_prewarm_mb_s"].sum()), 1)
    else:
        itot = ihit = iw = 0
        w_mbs = t_mbs = 0.0
    tot_saved = _r1(float(cold_df["saved_ms"].sum())) if n_cold else 0.0
    r_lats, p_lats = cold_df["reactive_latency_ms"].tolist(), cold_df["policy_latency_ms"].tolist()
    return {
        "total_requests": int(len(hits_df)), "already_warm_requests": int((hits_df["already_warm"] == 1).sum()),
        "cold_requests": n_cold, "motion_cold_requests": n_mot, "zero_motion_cold_requests": n_cold - n_mot,
        "full_hits": full_h, "partial_hits": part_h, "misses": n_cold - tot_h,
        "overall_recall_pct": _pct(tot_h, n_cold), "motion_recall_pct": _pct(mot_h, n_mot),
        "issues_total": itot, "issues_hit": ihit, "issues_wasted": iw, "precision_pct": _pct(ihit, itot),
        "total_saved_ms": tot_saved, "mean_saved_per_cold_ms": _r1(tot_saved / n_cold) if n_cold else 0.0,
        "mean_saved_per_hit_ms": _r1(tot_saved / tot_h) if tot_h else 0.0,
        "reactive_median_ms": _q(r_lats, 0.5), "reactive_p95_ms": _q(r_lats, 0.95),
        "median_latency_ms": _q(p_lats, 0.5), "p95_latency_ms": _q(p_lats, 0.95),
        "wasted_mb_s": w_mbs, "total_prewarm_mb_s": t_mbs,
    }


def verify_rule_baseline_parity(out_dir: str, sessions_df: pd.DataFrame) -> Dict:
    ip, hp = os.path.join(out_dir, "rule_baseline_issues.csv"), os.path.join(out_dir, "rule_baseline_hits.csv")
    if not (os.path.exists(ip) and os.path.exists(hp)):
        return {"parity_checked": False}
    reqs_df, issues_csv, hits_csv = load_requests_from_out(out_dir), pd.read_csv(ip), pd.read_csv(hp)
    pw_by_sid = {
        str(sid): list(zip(
            pd.to_numeric(g["t_ms"]), g["fn"].astype(str),
            pd.to_numeric(_column(g, "score", 0.5)).fillna(0.5),
        ))
        for sid, g in issues_csv.groupby("session_id")
    }
    sim = simulate_prewarms(reqs_df, pw_by_sid, sessions_df=sessions_df, enforce_slots=False, rtt_ms=0.0)
    js_cold = hits_csv[hits_csv["already_warm"] == 0]
    jf, jp = int((js_cold["hit_type"] == "full").sum()), int((js_cold["hit_type"] == "partial").sum())
    ps = sim["summary"]
    return {
        "parity_checked": True,
        "exact_match": ps["cold_requests"] == len(js_cold) and ps["full_hits"] == jf and ps["partial_hits"] == jp and ps["issues_total"] == len(issues_csv),
        "js_cold": len(js_cold), "py_cold": ps["cold_requests"],
        "js_recall_pct": _pct(jf + jp, len(js_cold)), "py_recall_pct": ps["overall_recall_pct"],
        "js_hits_full_partial": (jf, jp), "py_hits_full_partial": (ps["full_hits"], ps["partial_hits"]),
        "rule_sim": sim,
    }
