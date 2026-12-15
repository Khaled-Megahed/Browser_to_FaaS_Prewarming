#!/usr/bin/env python3
"""
Read-Only Diagnostic Investigation of OOF log_loss Discrepancy (1.0810 vs 1.085460).

Strict compliance:
- Does NOT modify posthoc_oof_probability_audit_v1_1.py, v1, v2.1, original audit
  files, or manuscript files.
- Does NOT retrain any model.
- Saves diagnostic outputs into the configured OOF_OUT_DIR:
    * oof_v1_1_logloss_discrepancy_diagnostic.json
    * oof_v1_1_logloss_discrepancy_summary.csv

Run from the repository environment:
    python ml/scripts/audit/diagnose_oof_logloss_v1.py
"""

from bisect import bisect_right
import inspect
import json
import platform
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import log_loss

import os
REPO_ROOT = Path(__file__).resolve().parents[3]
AUDIT_DIR = Path(os.environ.get("AUDIT_DIR", REPO_ROOT / "experiments" / "baseline"))
CKPT_DIR = Path(os.environ.get("CKPT_DIR", AUDIT_DIR / "checkpoints" / "19457212d1d8"))
OUT_DIR = Path(os.environ.get("OOF_OUT_DIR", AUDIT_DIR / "oof_v1_1_probability_audit"))
OUT_REMOTE_DIR = Path(os.environ.get("PROCESSED_DATA_DIR", REPO_ROOT / "data" / "processed_dataset"))
COLAB_NOTEBOOKS_DIR = Path(os.environ.get("NOTEBOOKS_DIR", REPO_ROOT / "ml" / "scripts"))
ML_PARENT_CANDIDATES = [
    REPO_ROOT / "ml" / "source",
]

PREDICTION_HORIZON_MS = 5000.0
REF_LOG_LOSS = 1.0810


def _locate_ml_parent() -> Path:
    for p in ML_PARENT_CANDIDATES:
        if (p / "ml" / "config.py").exists() and (p / "ml" / "train_eval.py").exists():
            return p
    raise FileNotFoundError(f"Cannot locate ml/ package in: {[str(p) for p in ML_PARENT_CANDIDATES]}")


def inspect_notebooks_for_logloss_and_versions(notebooks_dir: Path) -> dict:
    """
    Recover exact log_loss computation code and any scikit-learn version/execution
    metadata from Colab notebooks (source lines + cell outputs + notebook metadata).
    """
    out = {
        "notebooks_dir": str(notebooks_dir),
        "notebooks_scanned": [],
        "sklearn_version_mentions": [],
        "logloss_and_prob_quality_code_snippets": [],
        "notebook_metadata_summary": {},
    }
    if not notebooks_dir.exists():
        out["note"] = "Colab Notebooks directory not found."
        return out

    ver_re = re.compile(r"(scikit-learn|sklearn)[^\n]{0,80}", re.IGNORECASE)
    for nb_path in sorted(notebooks_dir.glob("*.ipynb")):
        out["notebooks_scanned"].append(nb_path.name)
        try:
            with open(nb_path, "r", encoding="utf-8") as f:
                nb = json.load(f)
        except Exception as exc:
            out["notebook_metadata_summary"][nb_path.name] = {"error": str(exc)}
            continue

        out["notebook_metadata_summary"][nb_path.name] = nb.get("metadata", {})

        for c_idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            src = cell.get("source", [])
            lines = src if isinstance(src, list) else str(src).splitlines()
            lines_clean = [l.rstrip("\r\n") for l in lines]

            # Search source lines for log_loss, nested_probability_quality, clip, eps, sklearn version
            for l_idx, line in enumerate(lines_clean):
                low = line.lower()
                if any(k in low for k in ["log_loss", "nested_probability_quality", "multiclass_brier", "top_label_ece", "np.log(", "eps="]):
                    ctx_lo = max(0, l_idx - 3)
                    ctx_hi = min(len(lines_clean), l_idx + 4)
                    out["logloss_and_prob_quality_code_snippets"].append(
                        {
                            "notebook": nb_path.name,
                            "cell_idx": c_idx,
                            "line_no": l_idx + 1,
                            "matched_line": line[:240],
                            "context": [f"{k+1}: {lines_clean[k][:240]}" for k in range(ctx_lo, ctx_hi)],
                        }
                    )
                if any(k in low for k in ["sklearn.__version__", "scikit-learn", "pip show", "pip freeze"]):
                    out["sklearn_version_mentions"].append(
                        {
                            "notebook": nb_path.name,
                            "cell_idx": c_idx,
                            "where": "source",
                            "line_no": l_idx + 1,
                            "text": line[:240],
                        }
                    )

            # Search cell outputs for any printed sklearn/scikit-learn version or log_loss lines
            for o_idx, o in enumerate(cell.get("outputs", [])):
                texts = []
                if "text" in o:
                    t = o["text"]
                    texts.append("".join(t) if isinstance(t, list) else str(t))
                if "data" in o and "text/plain" in o["data"]:
                    t = o["data"]["text/plain"]
                    texts.append("".join(t) if isinstance(t, list) else str(t))
                blob = "\n".join(texts)
                for m in ver_re.finditer(blob):
                    out["sklearn_version_mentions"].append(
                        {
                            "notebook": nb_path.name,
                            "cell_idx": c_idx,
                            "where": f"output[{o_idx}]",
                            "text": m.group(0)[:240],
                        }
                    )
                if "1.081" in blob or "nested_probability_quality" in blob:
                    for ol in blob.splitlines():
                        if any(k in ol.lower() for k in ["1.081", "log_loss", "nested_probability_quality", "brier", "ece", "sklearn"]):
                            out["sklearn_version_mentions"].append(
                                {
                                    "notebook": nb_path.name,
                                    "cell_idx": c_idx,
                                    "where": f"output[{o_idx}]_prob_quality",
                                    "text": ol[:240],
                                }
                            )
    return out


def load_verified_elig_probs_and_labels(ml_simulator, cls_to_idx: Dict[str, int]):
    """Load the verified 22-fold outer OOF probabilities (te_probs) and clean_eligible labels."""
    sessions_df = pd.read_csv(OUT_REMOTE_DIR / "sessions.csv")
    sessions_df["session_id"] = sessions_df["session_id"].astype(str)
    sessions_df["participant_code"] = sessions_df["participant_code"].astype(str)
    sessions_df["duration_ms"] = pd.to_numeric(sessions_df["duration_ms"], errors="coerce")
    t_end_map = dict(zip(sessions_df["session_id"], sessions_df["duration_ms"]))

    raw_reqs = ml_simulator.load_requests_from_out(str(OUT_REMOTE_DIR))
    clean_reqs = raw_reqs[raw_reqs["request_t_ms"] <= raw_reqs["session_id"].map(t_end_map)].copy().reset_index(drop=True)
    assert len(clean_reqs) == 691

    raw_df = pd.read_csv(OUT_REMOTE_DIR / "labeled.csv")
    raw_df["session_id"] = raw_df["session_id"].astype(str)
    raw_df["participant_code"] = raw_df["participant_code"].astype(str)
    raw_df["t_ms"] = pd.to_numeric(raw_df["t_ms"], errors="coerce")
    raw_df["is_task_ui"] = pd.to_numeric(raw_df["is_task_ui"], errors="coerce").fillna(0).astype(int)
    raw_df["label_valid"] = pd.to_numeric(raw_df["label_valid"], errors="coerce").fillna(0).astype(int)
    raw_df["session_valid"] = pd.to_numeric(raw_df["session_valid"], errors="coerce").fillna(1).astype(int)
    raw_df["next_target_fn"] = raw_df["next_target_fn"].fillna("none").astype(str)

    df = raw_df.sort_values(["session_id", "t_ms"], kind="mergesort").reset_index(drop=True)
    df["session_duration_ms"] = df["session_id"].map(t_end_map)

    reqs_by_sid = {}
    for sid, g in clean_reqs.groupby("session_id", sort=False):
        gs = g.sort_values("request_t_ms", kind="mergesort")
        reqs_by_sid[str(sid)] = (
            gs["request_t_ms"].to_numpy(float).tolist(),
            gs["fn"].astype(str).tolist(),
        )

    clean_fn = df["next_target_fn"].to_numpy(dtype=object).copy()
    clean_lv = df["label_valid"].to_numpy(dtype=int).copy()
    t_vals = df["t_ms"].to_numpy(float)
    for sid, idxs in df.groupby("session_id", sort=False).indices.items():
        r_times, r_fns = reqs_by_sid.get(str(sid), ([], []))
        t_end = t_end_map[str(sid)]
        for i in idxs:
            t = t_vals[i]
            j = bisect_right(r_times, t)
            if j < len(r_times) and (r_times[j] - t) <= PREDICTION_HORIZON_MS:
                rf = r_fns[j]
                if clean_fn[i] != rf:
                    clean_fn[i] = rf
            else:
                if clean_fn[i] != "none":
                    clean_fn[i] = "none"
                    if (t + PREDICTION_HORIZON_MS) > t_end:
                        clean_lv[i] = 0

    df["clean_next_target_fn"] = clean_fn
    df["clean_label_valid"] = clean_lv
    df["clean_eligible"] = (
        (df["clean_label_valid"] == 1)
        & (df["is_task_ui"] == 0)
        & (df["session_valid"] == 1)
        & (df["t_ms"] <= df["session_duration_ms"])
    ).astype(int)
    df["clean_y_idx"] = df["clean_next_target_fn"].map(cls_to_idx).astype(int)

    # Load all 22 fold NPZs into aligned full matrix
    P_full = np.full((len(df), 9), np.nan, dtype=np.float64)
    for p in sorted(df["participant_code"].unique()):
        nf = CKPT_DIR / f"fold_{p}.npz"
        with np.load(nf, allow_pickle=False) as d:
            p_te = np.asarray(d["te_probs"], dtype=np.float64)
        idx_p = np.where(df["participant_code"].to_numpy() == p)[0]
        assert len(idx_p) == len(p_te)
        P_full[idx_p] = p_te

    elig_mask = df["clean_eligible"].to_numpy(int) == 1
    df_elig = df[elig_mask].copy().reset_index(drop=True)
    P_elig = P_full[elig_mask]
    y_elig = df_elig["clean_y_idx"].to_numpy(int)
    assert len(df_elig) == 74226
    return df_elig, P_elig, y_elig


def nll_clip_direct(p_true: np.ndarray, eps: float, clip_upper_one_minus_eps: bool = False) -> float:
    hi = (1.0 - eps) if clip_upper_one_minus_eps else 1.0
    p_c = np.clip(p_true, eps, hi)
    return float(-np.mean(np.log(p_c)))


def nll_sklearn_clip_then_renorm(P: np.ndarray, y: np.ndarray, eps: float) -> float:
    """Exact replica of scikit-learn < 1.5 log_loss: clip to [eps, 1-eps], then renormalize rows."""
    P_c = np.clip(P, eps, 1.0 - eps)
    P_c = P_c / P_c.sum(axis=1, keepdims=True)
    p_true = P_c[np.arange(len(y)), y]
    return float(-np.mean(np.log(p_true)))


def nll_sklearn_renorm_then_clip(P: np.ndarray, y: np.ndarray, eps: float) -> float:
    """Exact replica of normalize-first then clip to [eps, 1-eps] (sklearn >= 1.5 style)."""
    P_n = P / P.sum(axis=1, keepdims=True)
    P_c = np.clip(P_n, eps, 1.0 - eps)
    p_true = P_c[np.arange(len(y)), y]
    return float(-np.mean(np.log(p_true)))


def run_diagnostics():
    ml_parent = _locate_ml_parent()
    sys.path.insert(0, str(ml_parent))
    from ml.config import CLASSES
    from ml.train_eval import CLS_TO_IDX
    import ml.simulator as ml_simulator

    eps_f64 = float(np.finfo(np.float64).eps)
    eps_f32 = float(np.finfo(np.float32).eps)

    print("=" * 76)
    print("DIAGNOSTIC 1 — CURRENT ENVIRONMENT & SCIKIT-LEARN VERSION")
    print("=" * 76)
    ll_sig = str(inspect.signature(log_loss))
    print(f"Python version       : {platform.python_version()}")
    print(f"scikit-learn version : {sklearn.__version__}")
    print(f"numpy version        : {np.__version__}")
    print(f"pandas version       : {pd.__version__}")
    print(f"log_loss signature   : {ll_sig}")
    print(f"np.finfo(float64).eps: {eps_f64:.16e}  (-ln = {-np.log(eps_f64):.6f})")
    print(f"1e-15                : {1e-15:.16e}  (-ln = {-np.log(1e-15):.6f})")
    print(f"Delta per zero sample: {-np.log(eps_f64) - (-np.log(1e-15)):.6f} nats")

    print("\n" + "=" * 76)
    print("DIAGNOSTIC 2 — RECOVER ORIGINAL NOTEBOOK CODE & SKLEARN VERSION METADATA")
    print("=" * 76)
    nb_info = inspect_notebooks_for_logloss_and_versions(COLAB_NOTEBOOKS_DIR)
    print(f"Notebooks scanned: {nb_info['notebooks_scanned']}")
    print(f"sklearn/version mentions found: {len(nb_info['sklearn_version_mentions'])}")
    for vm in nb_info["sklearn_version_mentions"][:15]:
        print(f"  [{vm['notebook']} cell {vm['cell_idx']} {vm['where']}]: {vm['text']}")
    print(f"log_loss / nested_probability_quality snippets found: {len(nb_info['logloss_and_prob_quality_code_snippets'])}")
    for sn in nb_info["logloss_and_prob_quality_code_snippets"]:
        if "Untitled1.ipynb" in sn["notebook"] or "nested_probability_quality" in sn["matched_line"]:
            print(f"\n  --- {sn['notebook']} cell {sn['cell_idx']} line {sn['line_no']} ---")
            for cl in sn["context"]:
                print(f"    {cl}")

    print("\n" + "=" * 76)
    print("DIAGNOSTIC 3-5 — TRUE-CLASS PROBABILITY (p_true) DISTRIBUTION & ZERO COUNTS")
    print("=" * 76)
    df_elig, P, y = load_verified_elig_probs_and_labels(ml_simulator, CLS_TO_IDX)
    p_true = P[np.arange(len(y)), y]

    n_total = len(p_true)
    n_eq_0 = int((p_true == 0.0).sum())
    n_le_1e15 = int((p_true <= 1e-15).sum())
    n_le_eps64 = int((p_true <= eps_f64).sum())
    n_between_0_and_1e15 = int(((p_true > 0.0) & (p_true <= 1e-15)).sum())
    n_between_0_and_eps64 = int(((p_true > 0.0) & (p_true <= eps_f64)).sum())
    n_between_eps64_and_1e15 = int(((p_true > eps_f64) & (p_true <= 1e-15)).sum())
    n_le_1e12 = int((p_true <= 1e-12).sum())
    n_le_1e6 = int((p_true <= 1e-6).sum())
    n_le_1e3 = int((p_true <= 1e-3).sum())

    nonzero = p_true[p_true > 0.0]
    min_nonzero = float(np.min(nonzero)) if len(nonzero) else float("nan")
    smallest_10_nonzero = [float(v) for v in np.sort(nonzero)[:10]]

    print(f"Total clean_eligible samples (N): {n_total}")
    print(f"p_true == 0.0                   : {n_eq_0} ({100.0 * n_eq_0 / n_total:.4f}%)")
    print(f"p_true <= np.finfo(float64).eps : {n_le_eps64} (0 < p_true <= eps_f64: {n_between_0_and_eps64})")
    print(f"p_true <= 1e-15                 : {n_le_1e15} (0 < p_true <= 1e-15: {n_between_0_and_1e15}; eps_f64 < p_true <= 1e-15: {n_between_eps64_and_1e15})")
    print(f"p_true <= 1e-12                 : {n_le_1e12}")
    print(f"p_true <= 1e-6                  : {n_le_1e6}")
    print(f"p_true <= 1e-3                  : {n_le_1e3}")
    print(f"Smallest non-zero p_true        : {min_nonzero:.12e}")
    print(f"Smallest 10 non-zero p_true     : {[round(v, 10) for v in smallest_10_nonzero]}")

    # Breakdown of p_true == 0 by true class and by participant
    zero_df = df_elig[p_true == 0.0]
    zero_by_class = zero_df["clean_next_target_fn"].value_counts().to_dict()
    zero_by_part = zero_df["participant_code"].value_counts().to_dict()
    print(f"Zero p_true by true class       : {zero_by_class}")
    print(f"Zero p_true by participant (top): {dict(list(zero_by_part.items())[:10])}")

    print("\n" + "=" * 76)
    print("DIAGNOSTIC 6-8 — LOG LOSS UNDER EXPLICIT CLIPPING & NORMALIZATION CONVENTIONS")
    print("=" * 76)
    cur_sklearn_ll = float(log_loss(y, P, labels=list(range(9))))
    cur_sklearn_ll_f32 = float(log_loss(y, P.astype(np.float32), labels=list(range(9))))

    variants = [
        ("current_sklearn_log_loss_default_f64", cur_sklearn_ll, f"sklearn {sklearn.__version__} default float64"),
        ("current_sklearn_log_loss_default_f32", cur_sklearn_ll_f32, f"sklearn {sklearn.__version__} default float32 (eps_f32={eps_f32:.3e})"),
        ("direct_p_true_clip_1e-15_upper_1.0", nll_clip_direct(p_true, 1e-15, False), "-mean(log(clip(p_true, 1e-15, 1.0)))"),
        ("direct_p_true_clip_1e-15_upper_1-eps", nll_clip_direct(p_true, 1e-15, True), "-mean(log(clip(p_true, 1e-15, 1-1e-15)))"),
        ("sklearn_pre12_clip_then_renorm_1e-15", nll_sklearn_clip_then_renorm(P, y, 1e-15), "clip(P, 1e-15, 1-1e-15) -> renorm rows -> NLL"),
        ("sklearn_renorm_then_clip_1e-15", nll_sklearn_renorm_then_clip(P, y, 1e-15), "renorm rows -> clip(P, 1e-15, 1-1e-15) -> NLL"),
        ("direct_p_true_clip_eps_f64_upper_1.0", nll_clip_direct(p_true, eps_f64, False), "-mean(log(clip(p_true, eps_f64, 1.0)))"),
        ("direct_p_true_clip_eps_f64_upper_1-eps", nll_clip_direct(p_true, eps_f64, True), "-mean(log(clip(p_true, eps_f64, 1-eps_f64)))"),
        ("sklearn_clip_then_renorm_eps_f64", nll_sklearn_clip_then_renorm(P, y, eps_f64), "clip(P, eps_f64, 1-eps_f64) -> renorm rows -> NLL"),
        ("sklearn_renorm_then_clip_eps_f64", nll_sklearn_renorm_then_clip(P, y, eps_f64), "renorm rows -> clip(P, eps_f64, 1-eps_f64) -> NLL"),
    ]

    # Also test additional explicit eps values + unweighted fold mean (diagnostic only)
    for extra_eps in [1e-12, 1e-10, 1e-9, 1e-7, 1e-6, 1e-5]:
        variants.append(
            (f"direct_p_true_clip_{extra_eps:.0e}", nll_clip_direct(p_true, extra_eps, False), f"-mean(log(clip(p_true, {extra_eps:.0e}, 1.0)))")
        )
        variants.append(
            (f"sklearn_clip_then_renorm_{extra_eps:.0e}", nll_sklearn_clip_then_renorm(P, y, extra_eps), f"clip(P, {extra_eps:.0e}, 1-{extra_eps:.0e}) -> renorm -> NLL")
        )

    # Check participant-unweighted mean of fold log-losses (both eps_f64 and 1e-15)
    fold_lls_f64, fold_lls_1e15 = [], []
    for p, g in df_elig.groupby("participant_code", sort=True):
        idx = g.index.to_numpy()
        fold_lls_f64.append(float(log_loss(y[idx], P[idx], labels=list(range(9)))))
        fold_lls_1e15.append(nll_sklearn_clip_then_renorm(P[idx], y[idx], 1e-15))
    variants.append(("unweighted_mean_of_22_fold_ll_eps_f64", float(np.mean(fold_lls_f64)), "mean across 22 folds (sklearn default eps_f64)"))
    variants.append(("unweighted_mean_of_22_fold_ll_1e-15", float(np.mean(fold_lls_1e15)), "mean across 22 folds (clip+renorm 1e-15)"))

    # Check if reference CSV used orig_eligible (74263) vs clean_eligible (74226)
    summary_rows = []
    for name, val, desc in variants:
        diff_ref = val - REF_LOG_LOSS
        diff_cur = val - cur_sklearn_ll
        matches_ref_4dp = bool(round(val, 4) == REF_LOG_LOSS)
        summary_rows.append(
            {
                "variant": name,
                "value": val,
                "rounded_4dp": round(val, 4),
                "diff_vs_ref_1_0810": diff_ref,
                "abs_diff_vs_ref": abs(diff_ref),
                "diff_vs_cur_1_085460": diff_cur,
                "abs_diff_vs_cur": abs(diff_cur),
                "matches_ref_1_0810_at_4dp": matches_ref_4dp,
                "description": desc,
            }
        )

    sum_df = pd.DataFrame(summary_rows)
    print(
        sum_df[["variant", "value", "rounded_4dp", "diff_vs_ref_1_0810", "diff_vs_cur_1_085460", "matches_ref_1_0810_at_4dp"]].to_string(
            index=False
        )
    )

    # Check exact analytical decomposition of 1e-15 vs eps_f64 difference
    ll_1e15_direct = nll_clip_direct(p_true, 1e-15, True)
    ll_1e15_sk = nll_sklearn_clip_then_renorm(P, y, 1e-15)
    ll_f64_direct = nll_clip_direct(p_true, eps_f64, True)
    ll_f64_sk = nll_sklearn_clip_then_renorm(P, y, eps_f64)
    norm_effect_1e15 = ll_1e15_sk - ll_1e15_direct
    norm_effect_f64 = ll_f64_sk - ll_f64_direct
    clip_shift = ll_f64_sk - ll_1e15_sk

    eps_1e15_reproduces_ref = bool(round(ll_1e15_sk, 4) == REF_LOG_LOSS)
    print("\n--- ANALYTICAL VERDICT ---")
    print(f"Direct vs clip+renorm normalization effect at 1e-15   : {norm_effect_1e15:+.3e}")
    print(f"Direct vs clip+renorm normalization effect at eps_f64 : {norm_effect_f64:+.3e}")
    print(f"Exact shift (eps_f64 - 1e-15) on this dataset         : {clip_shift:+.6f}")
    print(f"1e-15 convention reproduces 1.0810 at 4dp?            : {eps_1e15_reproduces_ref} (val={ll_1e15_sk:.6f})")

    # Save artifacts without touching v1.1 or original files
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sum_df.to_csv(OUT_DIR / "oof_v1_1_logloss_discrepancy_summary.csv", index=False)

    diag_json = {
        "environment": {
            "python_version": platform.python_version(),
            "sklearn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "log_loss_signature": ll_sig,
            "eps_float64": eps_f64,
            "eps_float32": eps_f32,
        },
        "reference_log_loss": REF_LOG_LOSS,
        "current_sklearn_log_loss": cur_sklearn_ll,
        "p_true_counts": {
            "n_total_clean_eligible": n_total,
            "n_exact_zero": n_eq_0,
            "n_le_eps_float64": n_le_eps64,
            "n_le_1e_15": n_le_1e15,
            "n_strictly_between_0_and_eps_f64": n_between_0_and_eps64,
            "n_strictly_between_eps_f64_and_1e_15": n_between_eps64_and_1e15,
            "n_le_1e_12": n_le_1e12,
            "n_le_1e_6": n_le_1e6,
            "n_le_1e_3": n_le_1e3,
            "min_nonzero_p_true": min_nonzero,
            "smallest_10_nonzero_p_true": smallest_10_nonzero,
            "zero_p_true_by_class": zero_by_class,
            "zero_p_true_by_participant": zero_by_part,
        },
        "normalization_and_clip_decomposition": {
            "ll_1e15_direct": ll_1e15_direct,
            "ll_1e15_sklearn_clip_then_renorm": ll_1e15_sk,
            "ll_eps_f64_direct": ll_f64_direct,
            "ll_eps_f64_sklearn_clip_then_renorm": ll_f64_sk,
            "norm_effect_1e15": norm_effect_1e15,
            "norm_effect_eps_f64": norm_effect_f64,
            "clip_shift_f64_minus_1e15": clip_shift,
            "eps_1e15_reproduces_ref_1_0810_at_4dp": eps_1e15_reproduces_ref,
        },
        "variants_summary": summary_rows,
        "notebook_recovery": nb_info,
    }
    with open(OUT_DIR / "oof_v1_1_logloss_discrepancy_diagnostic.json", "w", encoding="utf-8") as f:
        json.dump(diag_json, f, indent=2)

    print("\nSaved diagnostic outputs:")
    print(f"  - {OUT_DIR / 'oof_v1_1_logloss_discrepancy_summary.csv'}")
    print(f"  - {OUT_DIR / 'oof_v1_1_logloss_discrepancy_diagnostic.json'}")


if __name__ == "__main__":
    run_diagnostics()
