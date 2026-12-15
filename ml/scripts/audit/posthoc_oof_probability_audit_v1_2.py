#!/usr/bin/env python3
"""
Post-Hoc Out-of-Fold (OOF) Probability Audit — Version 1.2 (Read-Only, No Model Retraining).

Key patch over v1.1 (v1, v1.1, v2.1, original audit files, and manuscript untouched):
- Diagnosed root cause of the 1.0810 vs 1.085460 log-loss gap:
  NOT the scikit-learn 1.2 epsilon change (1e-15 vs float64 eps shifted log_loss by
  only +0.000304, yielding 1.085156 vs 1.085460). Instead, `Untitled1.ipynb` Cell 13
  explicitly applied `pe = np.clip(oof, 1e-6, 1.0); pe /= pe.sum(axis=1, keepdims=True)`
  before `log_loss(yt, pe, labels=all_lbls)`, reducing the penalty on the 15 exact-zero
  `p_true` samples (`RSNS9LM9`, `fn-catalog`) from 36.0437 nats to 13.8155 nats and
  yielding `1.080969` (`1.0810` at 4 decimal places).
- Updates the Phase 1 validation gate to compare like-for-like metric definitions
  (`clip(1e-6) + row renorm`) against `nested_probability_quality.csv` at the SAME
  strict tolerance (`5e-4`, NOT widened), while ALSO verifying that `Untitled1.ipynb`
  applies `np.clip(..., 1e-6, 1.0)` + row renormalization.
- Retains and clearly labels BOTH `log_loss_unclipped_sklearn_default` (`eps = float64.eps`,
  `1.0855`) and `log_loss_clip_1e6_renorm` (Audit v3.4.1 notebook convention, `1.0810`),
  plus `log_loss_clip_1e15_renorm` (`1.0852`) and `n_exact_zero_p_true` (`15`) in Phase 2
  global/participant CSVs and the Markdown report.
- Preserves all v1.1 fixes: AST 4-link row-order trace, `ml.train_eval.CLS_TO_IDX == ml.config.CLASSES`
  hard gate, `clean_eligible == 1` filtering in Phase 3, Fix 4 strict AST assignment check,
  and OvR Average Precision (AP) terminology.

Run from the repository environment (with AUDIT_DIR and PROCESSED_DATA_DIR configured):
    python ml/scripts/audit/posthoc_oof_probability_audit_v1_2.py
"""

import ast
from bisect import bisect_right
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, f1_score, log_loss, precision_recall_fscore_support

# ==============================================================================
# CONFIGURATION
# ==============================================================================
import os
REPO_ROOT = Path(__file__).resolve().parents[3]
AUDIT_DIR = Path(os.environ.get("AUDIT_DIR", REPO_ROOT / "experiments" / "baseline"))
CKPT_DIR = Path(os.environ.get("CKPT_DIR", AUDIT_DIR / "checkpoints" / "19457212d1d8"))
OUT_DIR = Path(os.environ.get("OOF_OUT_DIR", AUDIT_DIR / "oof_v1_2_probability_audit"))

OUT_REMOTE_DIR = Path(os.environ.get("PROCESSED_DATA_DIR", REPO_ROOT / "data" / "processed_dataset"))
COLAB_NOTEBOOKS_DIR = Path(os.environ.get("NOTEBOOKS_DIR", REPO_ROOT / "ml" / "scripts"))
ML_PARENT_CANDIDATES = [
    REPO_ROOT / "ml" / "source",
]

PREDICTION_HORIZON_MS = 5000.0
ECE_N_BINS = 15
PROB_BOUNDS_TOL = 1e-12
ROW_SUM_TOL = 1e-5
REF_PROB_QUALITY_TOL = 5e-4  # Unchanged strict tolerance for 4-decimal-rounded reference CSV

DIAGNOSTIC_THRESHOLDS = [0.05, 0.08, 0.12, 0.18, 0.25, 0.30, 0.35, 0.42, 0.50, 0.60, 0.70, 0.80]

AP_DEFINITION = (
    "sklearn.metrics.average_precision_score: AP = sum_n (R_n - R_{n-1}) * P_n "
    "(step-function precision-recall sum over threshold increments, distinct from trapezoidal PR-AUC)"
)
BRIER_DEFINITION = "(1/N) * sum_i sum_{k=0..8} (p_{i,k} - 1[y_i==k])^2 in [0, 2]"
ECE_DEFINITION = (
    "15 equal-width bins on [0,1] (bin 0 = [lo, hi], bins 1..14 = (lo, hi]); "
    "ECE = sum_b (|B_b|/N) * |acc(B_b) - conf(B_b)|"
)


def _locate_ml_parent() -> Path:
    for p in ML_PARENT_CANDIDATES:
        if (
            (p / "ml" / "config.py").exists()
            and (p / "ml" / "simulator.py").exists()
            and (p / "ml" / "train_eval.py").exists()
            and (p / "ml" / "features.py").exists()
        ):
            return p
    raise FileNotFoundError(
        f"Cannot locate complete ml/ package in: {[str(p) for p in ML_PARENT_CANDIDATES]}"
    )


def _pct(a: float, b: float) -> float:
    return round((a / b) * 100.0, 1) if b else 0.0


# ==============================================================================
# CALIBRATION & PROBABILITY METRIC DEFINITIONS
# ==============================================================================
def clip_and_renorm_probs(probs: np.ndarray, floor_eps: float) -> np.ndarray:
    """Apply np.clip(probs, floor_eps, 1.0) followed by row renormalization (Audit v3.4.1 notebook convention)."""
    pe = np.clip(probs, floor_eps, 1.0)
    pe = pe / pe.sum(axis=1, keepdims=True)
    return pe


def compute_log_loss_variants(y_true: np.ndarray, probs: np.ndarray) -> dict:
    """Compute clearly labeled log-loss variants without silently altering clipping conventions."""
    labels_9 = list(range(9))
    p_true = probs[np.arange(len(y_true)), y_true]
    ll_unclipped = float(log_loss(y_true, probs, labels=labels_9))
    pe_1e6 = clip_and_renorm_probs(probs, 1e-6)
    ll_clip_1e6_renorm = float(log_loss(y_true, pe_1e6, labels=labels_9))
    pe_1e15 = np.clip(probs, 1e-15, 1.0 - 1e-15)
    pe_1e15 = pe_1e15 / pe_1e15.sum(axis=1, keepdims=True)
    ll_clip_1e15_renorm = float(-np.mean(np.log(pe_1e15[np.arange(len(y_true)), y_true])))
    return {
        "log_loss_unclipped_sklearn_default": ll_unclipped,
        "log_loss_clip_1e6_renorm": ll_clip_1e6_renorm,
        "log_loss_clip_1e15_renorm": ll_clip_1e15_renorm,
        "log_loss_shift_unclipped_minus_1e6": ll_unclipped - ll_clip_1e6_renorm,
        "n_exact_zero_p_true": int((p_true == 0.0).sum()),
        "pe_1e6": pe_1e6,
    }


def compute_multiclass_brier(y_true: np.ndarray, probs: np.ndarray, n_classes: int = 9) -> float:
    """Multi-class Brier score in [0, 2]: (1/N) * sum_i sum_k (p_{i,k} - 1[y_i == k])^2."""
    n = len(y_true)
    if n == 0:
        return float("nan")
    onehot = np.zeros((n, n_classes), dtype=np.float64)
    onehot[np.arange(n), y_true] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def compute_ece_bins(
    confidences: np.ndarray,
    correctness: np.ndarray,
    n_bins: int = ECE_N_BINS,
) -> Tuple[float, List[dict]]:
    """Equal-width ECE over [0, 1] with `n_bins` bins (bin 0 = [0, 1/B], bins 1..B-1 = (b/B, (b+1)/B])."""
    n = len(confidences)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_rows = []
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        mask = ((confidences >= lo) & (confidences <= hi)) if b == 0 else ((confidences > lo) & (confidences <= hi))
        cnt = int(mask.sum())
        if cnt > 0:
            w = cnt / n
            m_conf = float(np.mean(confidences[mask]))
            m_acc = float(np.mean(correctness[mask]))
            signed_gap = m_conf - m_acc
            abs_gap = abs(signed_gap)
            w_gap = w * abs_gap
            ece += w_gap
        else:
            w = 0.0
            m_conf = m_acc = signed_gap = abs_gap = np.nan
            w_gap = 0.0
        bin_rows.append(
            {
                "bin_idx": b,
                "bin_lo": round(lo, 6),
                "bin_hi": round(hi, 6),
                "bin_rule": "[lo, hi]" if b == 0 else "(lo, hi]",
                "count": cnt,
                "weight": round(w, 6),
                "mean_confidence": round(m_conf, 6) if not np.isnan(m_conf) else np.nan,
                "empirical_accuracy": round(m_acc, 6) if not np.isnan(m_acc) else np.nan,
                "signed_gap_conf_minus_acc": round(signed_gap, 6) if not np.isnan(signed_gap) else np.nan,
                "abs_gap": round(abs_gap, 6) if not np.isnan(abs_gap) else np.nan,
                "weighted_abs_gap": round(w_gap, 6),
            }
        )
    return float(ece), bin_rows


def compute_ovr_ece_all_classes(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: List[str],
    n_bins: int = ECE_N_BINS,
) -> Tuple[Dict[str, float], List[dict]]:
    """Compute one-vs-rest 15-bin ECE and reliability bins for all 9 classes."""
    ece_by_cls: Dict[str, float] = {}
    all_rows: List[dict] = []
    for k, cname in enumerate(classes):
        y_bin = (y_true == k).astype(np.float64)
        p_k = probs[:, k]
        ece_k, brows = compute_ece_bins(p_k, y_bin, n_bins=n_bins)
        ece_by_cls[cname] = ece_k
        for r in brows:
            all_rows.append({"class_idx": k, "class_name": cname, **r})
    return ece_by_cls, all_rows


def inspect_notebook_clip_1e6_for_prob_quality(notebooks_dir: Path) -> dict:
    """Read-only check confirming exact lines preceding `ll = log_loss(yt, pe, ...)` in Colab notebooks."""
    res = {"verified_clip_1e6_before_logloss": False, "matched_snippets": []}
    if not notebooks_dir.exists():
        return res
    for nb_path in sorted(notebooks_dir.glob("*.ipynb")):
        try:
            with open(nb_path, "r", encoding="utf-8") as f:
                nb = json.load(f)
        except Exception:
            continue
        for c_idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            src_c = cell.get("source", [])
            lines = [l.rstrip("\r\n") for l in (src_c if isinstance(src_c, list) else str(src_c).splitlines())]
            for i, line in enumerate(lines):
                if "ll = log_loss(yt, pe" in line:
                    ctx_lo = max(0, i - 6)
                    ctx_hi = min(len(lines), i + 3)
                    window = "\n".join(lines[ctx_lo:ctx_hi])
                    has_clip_1e6 = ("np.clip(" in window) and ("1e-6" in window) and ("pe /=" in window)
                    if has_clip_1e6:
                        res["verified_clip_1e6_before_logloss"] = True
                    res["matched_snippets"].append(
                        {
                            "notebook": nb_path.name,
                            "cell_idx": c_idx,
                            "line_no": i + 1,
                            "has_clip_1e6_and_renorm": has_clip_1e6,
                            "context": [f"{k+1}: {lines[k]}" for k in range(ctx_lo, ctx_hi)],
                        }
                    )
    return res


# ==============================================================================
# CLASS-MAPPING VERIFICATION (ml.train_eval.CLS_TO_IDX vs ml.config.CLASSES)
# ==============================================================================
def verify_class_mapping(classes: List[str], cls_to_idx: Dict[str, int]) -> dict:
    expected = {label: idx for idx, label in enumerate(classes)}
    keys_match_order = list(cls_to_idx.keys()) == list(classes)
    dict_exact_match = cls_to_idx == expected
    n_classes_ok = len(classes) == 9 and classes[0] == "none"
    if not (keys_match_order and dict_exact_match and n_classes_ok):
        raise RuntimeError(
            "PHASE 1 CLASS-MAPPING GATE FAILED — HALTING:\n"
            f"  ml.config.CLASSES        = {classes}\n"
            f"  expected CLS_TO_IDX      = {expected}\n"
            f"  ml.train_eval.CLS_TO_IDX = {cls_to_idx}"
        )
    return {
        "verified": True,
        "n_classes": len(classes),
        "classes_from_ml_config": list(classes),
        "cls_to_idx_from_ml_train_eval": dict(cls_to_idx),
        "exact_order_and_index_match": True,
    }


# ==============================================================================
# AST-BASED SOURCE-CODE PROVENANCE & ROW-ORDER CHAIN TRACER
# ==============================================================================
def _sanitize_notebook_code_for_ast(code_text: str) -> str:
    out_lines = []
    for line in code_text.splitlines():
        if line.lstrip().startswith(("!", "%", "?")):
            out_lines.append("# [IPYTHON_MAGIC] " + line)
        else:
            out_lines.append(line)
    return "\n".join(out_lines)


def _node_source(node: ast.AST, lines: List[str]) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        ln = getattr(node, "lineno", 1) - 1
        end_ln = getattr(node, "end_lineno", ln + 1)
        return "\n".join(lines[max(0, ln):min(len(lines), end_ln)]).strip()


def inspect_features_py_sorting(features_py_path: Path) -> dict:
    info = {
        "features_py_path": str(features_py_path),
        "exists": features_py_path.exists(),
        "sorts_by_session_id_and_t_ms": False,
        "resets_index_drop_true": False,
        "has_shuffle_or_sample": False,
        "matched_sort_exprs": [],
    }
    if not features_py_path.exists():
        return info
    src = features_py_path.read_text(encoding="utf-8", errors="replace")
    lines = src.splitlines()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "build_feature_matrix":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    attr = sub.func.attr
                    expr = _node_source(sub, lines)
                    if attr == "sort_values":
                        info["matched_sort_exprs"].append(expr)
                        if "session_id" in expr and "t_ms" in expr:
                            info["sorts_by_session_id_and_t_ms"] = True
                    if attr == "reset_index" and "drop=True" in expr:
                        info["resets_index_drop_true"] = True
                    if attr in ("sample", "shuffle", "permutation"):
                        info["has_shuffle_or_sample"] = True
    return info


def _analyze_code_block_for_checkpoint_export(
    source_label: str,
    raw_code: str,
    cell_idx: Optional[int] = None,
) -> Optional[dict]:
    if "savez" not in raw_code or "te_probs" not in raw_code:
        return None

    clean_code = _sanitize_notebook_code_for_ast(raw_code)
    lines = raw_code.splitlines()
    try:
        tree = ast.parse(clean_code)
    except SyntaxError as exc:
        return {
            "source_label": source_label,
            "cell_idx": cell_idx,
            "ast_parse_ok": False,
            "parse_error": str(exc),
        }

    savez_calls = []
    assignments: Dict[str, List[Tuple[int, str, ast.AST]]] = {}
    func_defs: Dict[str, str] = {}
    suspicious_order_calls = []
    feature_build_calls = []
    outer_mask_assignments = []
    predict_proba_calls = []
    class_mapping_refs = []

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            func_defs[node.name] = _node_source(node, lines)

        if isinstance(node, ast.Assign):
            rhs_src = _node_source(node.value, lines)
            ln = getattr(node, "lineno", -1)
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    assignments.setdefault(tgt.id, []).append((ln, rhs_src, node.value))
                    if any(tok in rhs_src for tok in ("participant_code", "te_mask", "test_mask", "outer_te")):
                        if any(tok in tgt.id.lower() for tok in ("te", "test", "mask", "idx", "fold", "x_te", "df_te")):
                            outer_mask_assignments.append({"line": ln, "target": tgt.id, "expr": rhs_src[:240]})
                    if "build_feature_matrix" in rhs_src or ("sort_values" in rhs_src and "session_id" in rhs_src and "t_ms" in rhs_src):
                        feature_build_calls.append({"line": ln, "target": tgt.id, "expr": rhs_src[:240]})
                elif isinstance(tgt, ast.Tuple):
                    for elt in tgt.elts:
                        if isinstance(elt, ast.Name):
                            assignments.setdefault(elt.id, []).append((ln, rhs_src, node.value))
                    if "build_feature_matrix" in rhs_src:
                        feature_build_calls.append({"line": ln, "target": _node_source(tgt, lines), "expr": rhs_src[:240]})

        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            rhs_src = _node_source(node.value, lines)
            ln = getattr(node, "lineno", -1)
            assignments.setdefault(node.target.id, []).append((ln, rhs_src, node.value))

        elif isinstance(node, ast.Call):
            ln = getattr(node, "lineno", -1)
            call_src = _node_source(node, lines)
            func_name = ""
            if isinstance(node.func, ast.Attribute):
                func_name = node.func.attr
            elif isinstance(node.func, ast.Name):
                func_name = node.func.id

            if func_name in ("savez", "savez_compressed"):
                kw_map = {kw.arg: _node_source(kw.value, lines) for kw in node.keywords if kw.arg is not None}
                if "te_probs" in kw_map or "te_probs_rf" in kw_map:
                    savez_calls.append(
                        {
                            "line": ln,
                            "func": func_name,
                            "args": [_node_source(a, lines) for a in node.args],
                            "keywords": kw_map,
                            "raw_expr": call_src[:300],
                        }
                    )

            if func_name == "predict_proba":
                predict_proba_calls.append({"line": ln, "expr": call_src[:240]})

            if func_name in ("sample", "shuffle", "permutation"):
                low = call_src.lower()
                if any(tok in low for tok in ("te_", "x_te", "df_te", "test", "prob", "labeled", "feat")):
                    suspicious_order_calls.append({"line": ln, "func": func_name, "expr": call_src[:240]})

            if func_name == "sort_values":
                if not ("session_id" in call_src and "t_ms" in call_src):
                    low = call_src.lower()
                    if any(tok in low for tok in ("te_", "df_te", "labeled", "feat", "df[", "df.")):
                        suspicious_order_calls.append({"line": ln, "func": func_name, "expr": call_src[:240]})

        if isinstance(node, ast.Name) and node.id in ("CLS_TO_IDX", "CLASSES"):
            class_mapping_refs.append({"line": getattr(node, "lineno", -1), "name": node.id})

    if not savez_calls:
        return None

    def _trace_var(expr_str: str) -> dict:
        trace_info = {
            "savez_arg_expr": expr_str,
            "direct_assignments": [],
            "resolved_to_predict_proba": False,
            "uses_helper_with_predict_proba": False,
            "upstream_model_hints": [],
        }
        var_name = expr_str.strip()
        if var_name in assignments:
            for ln, rhs, _ in assignments[var_name]:
                trace_info["direct_assignments"].append({"line": ln, "code": f"{var_name} = {rhs}"})
                if "predict_proba" in rhs:
                    trace_info["resolved_to_predict_proba"] = True
                for fname, fsrc in func_defs.items():
                    if f"{fname}(" in rhs and "predict_proba" in fsrc:
                        trace_info["resolved_to_predict_proba"] = True
                        trace_info["uses_helper_with_predict_proba"] = True
                rhs_clean = rhs.strip()
                if rhs_clean in assignments and rhs_clean != var_name:
                    for ln2, rhs2, _ in assignments[rhs_clean]:
                        trace_info["direct_assignments"].append({"line": ln2, "code": f"{rhs_clean} = {rhs2}"})
                        if "predict_proba" in rhs2:
                            trace_info["resolved_to_predict_proba"] = True
                        for fname, fsrc in func_defs.items():
                            if f"{fname}(" in rhs2 and "predict_proba" in fsrc:
                                trace_info["resolved_to_predict_proba"] = True
                                trace_info["uses_helper_with_predict_proba"] = True
                for hint_tok in ("RandomForest", "best_model", "sel_model", "selected_model", "rf_model", "rf_clf", "clf", "models["):
                    if hint_tok in rhs:
                        trace_info["upstream_model_hints"].append(hint_tok)
        elif "predict_proba" in expr_str:
            trace_info["direct_assignments"].append({"line": -1, "code": f"<inline> {expr_str}"})
            trace_info["resolved_to_predict_proba"] = True
        return trace_info

    primary_savez = savez_calls[-1]
    kw = primary_savez["keywords"]
    te_probs_trace = _trace_var(kw["te_probs"]) if "te_probs" in kw else None
    te_probs_rf_trace = _trace_var(kw["te_probs_rf"]) if "te_probs_rf" in kw else None

    return {
        "source_label": source_label,
        "cell_idx": cell_idx,
        "ast_parse_ok": True,
        "mentions_v341_or_sig": ("19457212d1d8" in raw_code) or ("paper_audit_v3_4_1" in raw_code) or ("v3.4.1" in raw_code),
        "savez_calls": savez_calls,
        "te_probs_trace": te_probs_trace,
        "te_probs_rf_trace": te_probs_rf_trace,
        "feature_build_calls": feature_build_calls,
        "outer_mask_assignments": outer_mask_assignments[:20],
        "predict_proba_calls": predict_proba_calls[:20],
        "class_mapping_refs_count": len(class_mapping_refs),
        "suspicious_order_calls": suspicious_order_calls,
    }


def trace_original_source_provenance(
    ml_parent: Path,
    notebooks_dir: Path,
    extra_search_dirs: List[Path],
) -> dict:
    feat_ast = inspect_features_py_sorting(ml_parent / "ml" / "features.py")
    export_blocks: List[dict] = []
    files_scanned: List[str] = []

    if notebooks_dir.exists():
        for nb_path in sorted(notebooks_dir.glob("*.ipynb")):
            files_scanned.append(str(nb_path))
            try:
                with open(nb_path, "r", encoding="utf-8") as f:
                    nb = json.load(f)
            except Exception:
                continue
            all_cell_codes = []
            for c_idx, cell in enumerate(nb.get("cells", [])):
                if cell.get("cell_type") != "code":
                    continue
                src = cell.get("source", [])
                code = "".join(src) if isinstance(src, list) else str(src)
                all_cell_codes.append(f"# === CELL {c_idx} ===\n{code}")
                blk = _analyze_code_block_for_checkpoint_export(nb_path.name, code, cell_idx=c_idx)
                if blk is not None:
                    export_blocks.append(blk)
            if all_cell_codes:
                combined = "\n\n".join(all_cell_codes)
                if "savez" in combined and "te_probs" in combined:
                    nb_blk = _analyze_code_block_for_checkpoint_export(
                        f"{nb_path.name}::ALL_CELLS_COMBINED", combined, cell_idx=None
                    )
                    if nb_blk is not None:
                        export_blocks.append(nb_blk)

    for d in extra_search_dirs:
        if not d.exists():
            continue
        for py_path in sorted(d.rglob("*.py")):
            if py_path.name.startswith(("posthoc_", "run_posthoc_", "diagnose_")):
                continue
            files_scanned.append(str(py_path))
            try:
                code = py_path.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            blk = _analyze_code_block_for_checkpoint_export(str(py_path), code, cell_idx=None)
            if blk is not None:
                export_blocks.append(blk)

    valid_blocks = [b for b in export_blocks if b.get("ast_parse_ok")]
    preferred = [b for b in valid_blocks if b.get("mentions_v341_or_sig") and "ALL_CELLS_COMBINED" in b["source_label"]]
    if not preferred:
        preferred = [b for b in valid_blocks if b.get("mentions_v341_or_sig")]
    if not preferred:
        preferred = [b for b in valid_blocks if "ALL_CELLS_COMBINED" in b["source_label"]]
    if not preferred:
        preferred = valid_blocks

    chosen = preferred[-1] if preferred else None

    if chosen is not None:
        link1_ok = bool(
            feat_ast["sorts_by_session_id_and_t_ms"]
            and feat_ast["resets_index_drop_true"]
            and (not feat_ast["has_shuffle_or_sample"])
            and len(chosen["feature_build_calls"]) > 0
            and len(chosen["suspicious_order_calls"]) == 0
        )
        link2_ok = bool(len(chosen["outer_mask_assignments"]) > 0 and len(chosen["suspicious_order_calls"]) == 0)
        te_tr = chosen.get("te_probs_trace") or {}
        rf_tr = chosen.get("te_probs_rf_trace") or {}
        te_assign_ok = bool(len(te_tr.get("direct_assignments", [])) > 0 and te_tr.get("resolved_to_predict_proba"))
        rf_assign_ok = bool(len(rf_tr.get("direct_assignments", [])) > 0 and rf_tr.get("resolved_to_predict_proba"))
        link3_ok = bool(te_assign_ok and len(chosen["predict_proba_calls"]) > 0)
        link4_ok = bool(len(chosen["savez_calls"]) > 0)
    else:
        link1_ok = link2_ok = link3_ok = link4_ok = False
        te_assign_ok = rf_assign_ok = False

    return {
        "features_py_ast": feat_ast,
        "files_scanned_count": len(files_scanned),
        "export_blocks_found_count": len(export_blocks),
        "chosen_export_block": chosen,
        "chain_verification": {
            "link1_feature_construction_order_traced": link1_ok,
            "link2_outer_fold_selection_order_preserving": link2_ok,
            "link3_predict_proba_on_outer_slice_traced": link3_ok,
            "link4_savez_export_traced": link4_ok,
            "te_probs_exact_assignment_verified": te_assign_ok,
            "te_probs_rf_exact_assignment_verified": rf_assign_ok,
            "all_four_links_source_verified": bool(link1_ok and link2_ok and link3_ok and link4_ok),
        },
    }


# ==============================================================================
# BOUNDARY-CLEAN LABELED TABLE BUILDER
# ==============================================================================
def build_boundary_clean_labeled_table(
    labeled_path: Path,
    sessions_df: pd.DataFrame,
    clean_reqs: pd.DataFrame,
    cls_to_idx: Dict[str, int],
) -> Tuple[pd.DataFrame, dict]:
    raw_df = pd.read_csv(labeled_path)
    raw_df["orig_csv_row_idx"] = np.arange(len(raw_df), dtype=int)
    raw_df["session_id"] = raw_df["session_id"].astype(str)
    raw_df["participant_code"] = raw_df["participant_code"].astype(str)
    raw_df["t_ms"] = pd.to_numeric(raw_df["t_ms"], errors="coerce")
    raw_df["is_task_ui"] = pd.to_numeric(raw_df["is_task_ui"], errors="coerce").fillna(0).astype(int)
    raw_df["label_valid"] = pd.to_numeric(raw_df["label_valid"], errors="coerce").fillna(0).astype(int)
    raw_df["session_valid"] = pd.to_numeric(raw_df["session_valid"], errors="coerce").fillna(1).astype(int)
    raw_df["next_target_fn"] = raw_df["next_target_fn"].fillna("none").astype(str)

    n_dup_sid_t = int(raw_df.duplicated(subset=["session_id", "t_ms"]).sum())
    df = raw_df.sort_values(["session_id", "t_ms"], kind="mergesort").reset_index(drop=True)
    df["sorted_sample_idx"] = np.arange(len(df), dtype=int)
    n_reordered = int((df["orig_csv_row_idx"].to_numpy() != np.arange(len(df))).sum())

    t_end_map = dict(
        zip(
            sessions_df["session_id"].astype(str),
            pd.to_numeric(sessions_df["duration_ms"], errors="coerce").astype(float),
        )
    )
    df["session_duration_ms"] = df["session_id"].map(t_end_map)
    n_after_session_end = int((df["t_ms"] > df["session_duration_ms"]).sum())

    reqs_by_sid: Dict[str, Tuple[List[float], List[str]]] = {}
    for sid, g in clean_reqs.groupby("session_id", sort=False):
        gs = g.sort_values("request_t_ms", kind="mergesort")
        reqs_by_sid[str(sid)] = (
            gs["request_t_ms"].to_numpy(float).tolist(),
            gs["fn"].astype(str).tolist(),
        )

    clean_fn_arr = df["next_target_fn"].to_numpy(dtype=object).copy()
    clean_lv_arr = df["label_valid"].to_numpy(dtype=int).copy()
    relabel_changed = np.zeros(len(df), dtype=int)

    for sid, idxs in df.groupby("session_id", sort=False).indices.items():
        r_times, r_fns = reqs_by_sid.get(str(sid), ([], []))
        t_end = t_end_map[str(sid)]
        t_vals = df["t_ms"].to_numpy(float)
        for i in idxs:
            t = t_vals[i]
            j = bisect_right(r_times, t)
            if j < len(r_times) and (r_times[j] - t) <= PREDICTION_HORIZON_MS:
                rf = r_fns[j]
                if clean_fn_arr[i] != rf:
                    clean_fn_arr[i] = rf
                    relabel_changed[i] = 1
            else:
                if clean_fn_arr[i] != "none":
                    clean_fn_arr[i] = "none"
                    relabel_changed[i] = 1
                    if (t + PREDICTION_HORIZON_MS) > t_end:
                        clean_lv_arr[i] = 0

    df["clean_next_target_fn"] = clean_fn_arr
    df["clean_label_valid"] = clean_lv_arr
    df["relabel_changed_by_boundary_audit"] = relabel_changed
    df["clean_eligible"] = (
        (df["clean_label_valid"] == 1)
        & (df["is_task_ui"] == 0)
        & (df["session_valid"] == 1)
        & (df["t_ms"] <= df["session_duration_ms"])
    ).astype(int)
    df["clean_y_idx"] = df["clean_next_target_fn"].map(cls_to_idx)

    changed_df = df[df["relabel_changed_by_boundary_audit"] == 1]
    diag = {
        "total_labeled_rows": len(df),
        "duplicate_session_id_t_ms_pairs": n_dup_sid_t,
        "sort_order_strictly_unique": bool(n_dup_sid_t == 0),
        "n_rows_reordered_by_sort": n_reordered,
        "n_rows_t_ms_gt_duration": n_after_session_end,
        "orig_eligible_count": int(
            ((df["label_valid"] == 1) & (df["is_task_ui"] == 0) & (df["session_valid"] == 1)).sum()
        ),
        "clean_eligible_count": int(df["clean_eligible"].sum()),
        "n_labels_changed_by_boundary_audit": int(relabel_changed.sum()),
        "changed_participants": sorted(changed_df["participant_code"].unique().tolist()),
        "changed_orig_labels": changed_df["next_target_fn"].value_counts().to_dict(),
        "unmapped_clean_labels": int(df["clean_y_idx"].isna().sum()),
    }
    return df, diag


def validate_probability_array(P: np.ndarray, name: str) -> dict:
    is_2d = P.ndim == 2
    n_rows = int(P.shape[0]) if P.ndim >= 1 else 0
    n_cols = int(P.shape[1]) if P.ndim >= 2 else 0
    n_nonfinite = int((~np.isfinite(P)).sum())
    if n_nonfinite == 0 and P.size > 0:
        min_v = float(np.min(P))
        max_v = float(np.max(P))
        in_bounds = bool((min_v >= -PROB_BOUNDS_TOL) and (max_v <= 1.0 + PROB_BOUNDS_TOL))
        row_sums = P.sum(axis=1)
        sum_min = float(np.min(row_sums))
        sum_max = float(np.max(row_sums))
        max_sum_dev = float(np.max(np.abs(row_sums - 1.0)))
        sums_ok = bool(max_sum_dev <= ROW_SUM_TOL)
    else:
        min_v = max_v = sum_min = sum_max = max_sum_dev = float("nan")
        in_bounds = False
        sums_ok = False
    valid = bool(is_2d and n_cols == 9 and n_nonfinite == 0 and in_bounds and sums_ok)
    return {
        "array_name": name,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "n_nonfinite": n_nonfinite,
        "min_prob": min_v,
        "max_prob": max_v,
        "all_in_0_1": in_bounds,
        "row_sum_min": sum_min,
        "row_sum_max": sum_max,
        "row_sum_max_abs_dev": max_sum_dev,
        "row_sums_approx_1": sums_ok,
        "validity_passed": valid,
    }


# ==============================================================================
# PHASE 1 — MANDATORY HARD GATE (LIKE-FOR-LIKE VALIDATION AT STRICT 5e-4 TOL)
# ==============================================================================
def phase1_verify_provenance_and_alignment(
    df_labeled: pd.DataFrame,
    labeled_diag: dict,
    json_files: List[Path],
    npz_files: List[Path],
    ref_prob_df: pd.DataFrame,
    fold_hp_df: pd.DataFrame,
    classes: List[str],
    cls_to_idx: Dict[str, int],
    class_map_audit: dict,
    source_trace: dict,
    clip_1e6_audit: dict,
) -> dict:
    print("\n" + "=" * 72)
    print("PHASE 1 — PROVENANCE, ALIGNMENT, CLASS MAP & VALIDITY (MANDATORY GATE)")
    print("=" * 72)

    gate_failures: List[str] = []

    if len(json_files) != 22 or len(npz_files) != 22:
        gate_failures.append(f"Expected 22 JSON and 22 NPZ files, found {len(json_files)} JSON, {len(npz_files)} NPZ.")

    json_by_p = {}
    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            jd = json.load(f)
        p = str(jd["params"]["participant"])
        json_by_p[p] = (jf, jd)

    npz_by_p = {nf.stem.replace("fold_", ""): nf for nf in npz_files}

    labeled_participants = sorted(df_labeled["participant_code"].unique().tolist())
    hp_participants = sorted(fold_hp_df["participant"].astype(str).unique().tolist())
    if set(labeled_participants) != set(json_by_p.keys()) or set(labeled_participants) != set(npz_by_p.keys()):
        gate_failures.append(
            f"Participant set mismatch: labeled={len(labeled_participants)}, json={len(json_by_p)}, npz={len(npz_by_p)}"
        )
    if set(labeled_participants) != set(hp_participants):
        gate_failures.append("Participant set mismatch with nested_fold_hyperparams.csv.")
    if labeled_diag["unmapped_clean_labels"] > 0:
        gate_failures.append(f"Found {labeled_diag['unmapped_clean_labels']} unmapped clean ground-truth labels.")

    if gate_failures:
        raise RuntimeError("PHASE 1 GATE FAILED (file/participant check):\n  " + "\n  ".join(gate_failures))

    align_rows = []
    validity_rows = []
    fold_probs_te: Dict[str, np.ndarray] = {}
    fold_probs_rf: Dict[str, np.ndarray] = {}
    fold_row_modes = set()
    selected_models_by_p = {}

    for p in labeled_participants:
        jf, jd = json_by_p[p]
        nf = npz_by_p[p]
        sel_model = str(jd["params"].get("selected_model", ""))
        selected_models_by_p[p] = sel_model

        df_p_all = df_labeled[df_labeled["participant_code"] == p]
        df_p_elig = df_p_all[df_p_all["clean_eligible"] == 1]
        sids_p = df_p_all["session_id"].unique().tolist()
        if len(sids_p) != 1:
            gate_failures.append(f"Participant {p} has {len(sids_p)} sessions in labeled.csv (expected 1).")
        sid = sids_p[0]

        with np.load(nf, allow_pickle=False) as d:
            npz_keys = sorted(d.files)
            if "te_probs" not in d.files or "te_probs_rf" not in d.files:
                gate_failures.append(f"{nf.name} missing required keys; found {npz_keys}")
                continue
            p_te = np.asarray(d["te_probs"], dtype=np.float64)
            p_rf = np.asarray(d["te_probs_rf"], dtype=np.float64)

        fold_probs_te[p] = p_te
        fold_probs_rf[p] = p_rf

        n_te, n_rf = p_te.shape[0], p_rf.shape[0]
        n_all, n_elig = len(df_p_all), len(df_p_elig)

        if n_te != n_rf:
            gate_failures.append(f"{p}: te_probs rows ({n_te}) != te_probs_rf rows ({n_rf})")

        if n_te == n_all:
            mode = "all_participant_rows"
            df_aligned_p = df_p_all
        elif n_te == n_elig:
            mode = "clean_eligible_rows_only"
            df_aligned_p = df_p_elig
        else:
            mode = "ROW_COUNT_MISMATCH"
            df_aligned_p = None
            gate_failures.append(
                f"{p}: NPZ rows ({n_te}) match neither all participant rows ({n_all}) nor clean eligible rows ({n_elig})."
            )
        fold_row_modes.add(mode)

        if p_te.shape == p_rf.shape and np.all(np.isfinite(p_te)) and np.all(np.isfinite(p_rf)):
            max_te_rf_diff = float(np.max(np.abs(p_te - p_rf)))
            exact_eq = bool(np.array_equal(p_te, p_rf))
        else:
            max_te_rf_diff = float("nan")
            exact_eq = False

        pws_ml = jd.get("pws_by_w", {}).get("4.0", {}).get("Selected ML (Fixed)", {}).get(sid, [])
        n_pws_cands = len(pws_ml)
        if df_aligned_p is not None and n_pws_cands > 0:
            ts_set = set(np.round(df_aligned_p["t_ms"].to_numpy(float), 3))
            matched_ts = sum(1 for c in pws_ml if round(float(c[0]), 3) in ts_set)
            pws_ts_match_pct = round(100.0 * matched_ts / n_pws_cands, 2)
        else:
            matched_ts = 0
            pws_ts_match_pct = 0.0

        v_te = validate_probability_array(p_te, "te_probs")
        v_rf = validate_probability_array(p_rf, "te_probs_rf")
        if not v_te["validity_passed"]:
            gate_failures.append(f"{p}: te_probs failed validity check: {v_te}")
        if not v_rf["validity_passed"]:
            gate_failures.append(f"{p}: te_probs_rf failed validity check: {v_rf}")

        validity_rows.append({"scope": "fold", "participant_code": p, **v_te})
        validity_rows.append({"scope": "fold", "participant_code": p, **v_rf})

        align_rows.append(
            {
                "participant_code": p,
                "session_id": sid,
                "selected_model": sel_model,
                "npz_file": nf.name,
                "npz_rows_te_probs": n_te,
                "npz_rows_te_probs_rf": n_rf,
                "labeled_all_rows": n_all,
                "labeled_clean_eligible_rows": n_elig,
                "alignment_mode": mode,
                "row_count_match": bool(mode in ("all_participant_rows", "clean_eligible_rows_only")),
                "pws_w4_ml_fixed_cands": n_pws_cands,
                "pws_w4_ts_matched_in_aligned_df": matched_ts,
                "pws_w4_ts_match_pct": pws_ts_match_pct,
                "te_probs_vs_rf_max_abs_diff": max_te_rf_diff,
                "te_probs_bit_identical_to_rf": exact_eq,
                "te_probs_valid": v_te["validity_passed"],
                "te_probs_rf_valid": v_rf["validity_passed"],
            }
        )

    if len(fold_row_modes) != 1 or next(iter(fold_row_modes)) == "ROW_COUNT_MISMATCH":
        gate_failures.append(f"Inconsistent fold row alignment modes across 22 folds: {sorted(fold_row_modes)}")

    align_df = pd.DataFrame(align_rows)
    if gate_failures:
        align_df.to_csv(OUT_DIR / "oof_v1_2_01_sample_alignment_validation.csv", index=False)
        pd.DataFrame(validity_rows).to_csv(OUT_DIR / "oof_v1_2_02_probability_validity_report.csv", index=False)
        raise RuntimeError("PHASE 1 GATE FAILED:\n  " + "\n  ".join(gate_failures))

    alignment_mode = next(iter(fold_row_modes))
    target_df = df_labeled.copy() if alignment_mode == "all_participant_rows" else df_labeled[df_labeled["clean_eligible"] == 1].copy().reset_index(drop=True)

    N_target = len(target_df)
    P_te_full = np.full((N_target, 9), np.nan, dtype=np.float64)
    P_rf_full = np.full((N_target, 9), np.nan, dtype=np.float64)
    assigned_count = np.zeros(N_target, dtype=int)

    for p in labeled_participants:
        idx_p = np.where(target_df["participant_code"].to_numpy() == p)[0]
        assert len(idx_p) == fold_probs_te[p].shape[0]
        P_te_full[idx_p] = fold_probs_te[p]
        P_rf_full[idx_p] = fold_probs_rf[p]
        assigned_count[idx_p] += 1

    if int((assigned_count != 1).sum()) != 0:
        raise RuntimeError("PHASE 1 GATE FAILED: missing or duplicate samples across 22 folds.")

    elig_mask = target_df["clean_eligible"].to_numpy(dtype=int) == 1
    df_elig = target_df[elig_mask].copy().reset_index(drop=True)
    P_te_elig = P_te_full[elig_mask]
    P_rf_elig = P_rf_full[elig_mask]
    y_elig = df_elig["clean_y_idx"].to_numpy(dtype=int)

    for gv in [
        validate_probability_array(P_te_full, "te_probs_full"),
        validate_probability_array(P_rf_full, "te_probs_rf_full"),
        validate_probability_array(P_te_elig, "te_probs_elig_clean"),
        validate_probability_array(P_rf_elig, "te_probs_rf_elig_clean"),
    ]:
        validity_rows.append({"scope": "global", "participant_code": "ALL_22", **gv})
        if not gv["validity_passed"]:
            gate_failures.append(f"Global validity failed on {gv['array_name']}")
    val_rep_df = pd.DataFrame(validity_rows)
    val_rep_df.to_csv(OUT_DIR / "oof_v1_2_02_probability_validity_report.csv", index=False)

    te_vs_rf_bit_identical = bool(np.array_equal(P_te_full, P_rf_full))
    te_vs_rf_max_abs_diff = float(np.max(np.abs(P_te_full - P_rf_full)))

    chain = source_trace["chain_verification"]
    if not te_vs_rf_bit_identical:
        if not (chain["te_probs_exact_assignment_verified"] and chain["te_probs_rf_exact_assignment_verified"]):
            gate_failures.append(
                "FIX 4 GATE FAILED: te_probs and te_probs_rf differ numerically, but exact AST assignments "
                "could not be verified for both arrays."
            )

    # Like-for-like validation against nested_probability_quality.csv (clip(1e-6) + renorm)
    # while preserving unchanged strict tolerance (5e-4) and recording unclipped sklearn default separately.
    def _eval_ref_like_for_like(P: np.ndarray, y: np.ndarray) -> dict:
        ll_v = compute_log_loss_variants(y, P)
        pe = ll_v["pe_1e6"]
        y_pred = np.argmax(pe, axis=1)
        brier = compute_multiclass_brier(y, pe, n_classes=9)
        mf1_8 = float(f1_score(y, y_pred, labels=list(range(1, 9)), average="macro", zero_division=0))
        top_conf = np.max(pe, axis=1)
        top_corr = (y_pred == y).astype(np.float64)
        top_ece, _ = compute_ece_bins(top_conf, top_corr, n_bins=ECE_N_BINS)
        ovr_ece_map, _ = compute_ovr_ece_all_classes(y, pe, classes, n_bins=ECE_N_BINS)
        mean_8fn_ovr_ece = float(np.mean([ovr_ece_map[c] for c in classes[1:]]))
        return {
            "n_elig_clean": len(y),
            "macro_f1_8fns": mf1_8,
            "log_loss": ll_v["log_loss_clip_1e6_renorm"],
            "log_loss_unclipped_sklearn_default": ll_v["log_loss_unclipped_sklearn_default"],
            "log_loss_clip_1e15_renorm": ll_v["log_loss_clip_1e15_renorm"],
            "n_exact_zero_p_true": ll_v["n_exact_zero_p_true"],
            "multiclass_brier": brier,
            "top_label_ece_15bins": top_ece,
            "mean_8fn_ovr_ece_15bins": mean_8fn_ovr_ece,
        }

    ref_row = ref_prob_df.iloc[0]
    rec_te_ref = _eval_ref_like_for_like(P_te_elig, y_elig)
    rec_rf_ref = _eval_ref_like_for_like(P_rf_elig, y_elig)

    ref_checks = []
    for k in [
        "n_elig_clean", "macro_f1_8fns", "log_loss",
        "multiclass_brier", "top_label_ece_15bins", "mean_8fn_ovr_ece_15bins",
    ]:
        rv = float(ref_row[k])
        cv = float(rec_te_ref[k])
        ad = abs(cv - rv)
        tol = 0.0 if k == "n_elig_clean" else REF_PROB_QUALITY_TOL
        ok = bool(ad <= tol)
        ref_checks.append(
            {
                "metric": k,
                "definition_compared": "clip(P, 1e-6, 1.0) + row renorm (matches Audit v3.4.1 notebook)",
                "reference_nested_prob_quality": rv,
                "recomputed_te_probs": cv,
                "recomputed_te_probs_rf": float(rec_rf_ref[k]),
                "abs_diff_te": ad,
                "abs_tolerance": tol,
                "passed": ok,
            }
        )
        if not ok:
            gate_failures.append(
                f"Reference mismatch on {k}: ref={rv}, recomputed={cv:.6f} (|diff|={ad:.6f} > tol={tol})"
            )

    min_pws_ts_match = float(align_df["pws_w4_ts_match_pct"].min())
    if min_pws_ts_match < 100.0:
        gate_failures.append(f"pws_by_w timestamp match < 100% (min fold = {min_pws_ts_match}%).")

    max_ema_score_diff = 0.0
    n_pws_fn_match = 0
    n_pws_checked = 0
    if alignment_mode == "all_participant_rows":
        for p in labeled_participants:
            _, jd = json_by_p[p]
            df_p = target_df[target_df["participant_code"] == p].reset_index(drop=True)
            sid = df_p["session_id"].iloc[0]
            pws_ml = jd["pws_by_w"]["4.0"]["Selected ML (Fixed)"].get(sid, [])
            if not pws_ml:
                continue
            p_te = fold_probs_te[p]
            t_to_i = {round(float(t), 3): i for i, t in enumerate(df_p["t_ms"].to_numpy(float))}
            ema = np.zeros(8, dtype=np.float64)
            ema_mat = np.zeros((len(df_p), 8), dtype=np.float64)
            task_ui = df_p["is_task_ui"].to_numpy(int)
            for i in range(len(df_p)):
                ema = (0.5 * ema) if task_ui[i] == 1 else (0.6 * p_te[i, 1:] + 0.4 * ema)
                ema_mat[i] = ema
            for t_c, fn_c, sc_c in pws_ml:
                n_pws_checked += 1
                ri = t_to_i.get(round(float(t_c), 3))
                if ri is not None:
                    if classes[1 + int(np.argmax(ema_mat[ri]))] == str(fn_c):
                        n_pws_fn_match += 1
                    diff = abs(float(np.max(ema_mat[ri])) - float(sc_c))
                    if diff > max_ema_score_diff:
                        max_ema_score_diff = diff

    source_chain_proven = bool(chain["all_four_links_source_verified"] and labeled_diag["sort_order_strictly_unique"])
    if source_chain_proven:
        alignment_evidence_level = "PROVEN_FROM_SOURCE_CODE_AND_DATA"
        alignment_claim_note = (
            "Exact row-level order proven via AST trace of all 4 source links "
            "(build_feature_matrix sort -> order-preserving outer-fold mask -> predict_proba -> np.savez), "
            "unique (session_id, t_ms) keys, and corroborated by fold counts, EMA match, and like-for-like reference checks."
        )
    else:
        alignment_evidence_level = "AGGREGATE_CORROBORATION_ONLY"
        missing_links = [k for k, v in chain.items() if k.startswith("link") and not v]
        if not labeled_diag["sort_order_strictly_unique"]:
            missing_links.append("duplicate_(session_id,t_ms)_keys_present")
        alignment_claim_note = (
            "DOWNGRADED TO AGGREGATE CORROBORATION ONLY — exact sample-level row alignment is NOT proven "
            f"from source code (unverified links: {missing_links})."
        )

    align_df["alignment_evidence_level"] = alignment_evidence_level
    align_df.to_csv(OUT_DIR / "oof_v1_2_01_sample_alignment_validation.csv", index=False)

    prov_record = {
        "gate_passed": len(gate_failures) == 0,
        "gate_failures": gate_failures,
        "sklearn_version": sklearn.__version__,
        "alignment_evidence_level": alignment_evidence_level,
        "alignment_claim_note": alignment_claim_note,
        "alignment_mode": alignment_mode,
        "class_mapping_audit": class_map_audit,
        "selected_models_across_22_folds": sorted(set(selected_models_by_p.values())),
        "labeled_csv_diagnostics": labeled_diag,
        "te_probs_vs_te_probs_rf": {
            "bit_identical_across_all_22_folds": te_vs_rf_bit_identical,
            "max_abs_diff": te_vs_rf_max_abs_diff,
            "te_probs_exact_assignment_verified": chain["te_probs_exact_assignment_verified"],
            "te_probs_rf_exact_assignment_verified": chain["te_probs_rf_exact_assignment_verified"],
        },
        "logloss_clip_convention_audit": {
            "notebook_clip_1e6_verified": clip_1e6_audit["verified_clip_1e6_before_logloss"],
            "notebook_snippets": clip_1e6_audit["matched_snippets"],
            "n_exact_zero_p_true": rec_te_ref["n_exact_zero_p_true"],
            "log_loss_clip_1e6_renorm": rec_te_ref["log_loss"],
            "log_loss_unclipped_sklearn_default": rec_te_ref["log_loss_unclipped_sklearn_default"],
            "log_loss_clip_1e15_renorm": rec_te_ref["log_loss_clip_1e15_renorm"],
        },
        "source_code_chain_trace": source_trace,
        "reference_nested_probability_quality_checks": ref_checks,
        "pws_by_w_corroboration_diagnostics": {
            "min_fold_timestamp_match_pct": min_pws_ts_match,
            "total_pws_w4_ml_fixed_checked": n_pws_checked,
            "ema_fn_exact_match_count": n_pws_fn_match,
            "ema_fn_exact_match_pct": _pct(n_pws_fn_match, n_pws_checked),
            "max_abs_ema_score_diff_without_visibility_gate": round(max_ema_score_diff, 6),
        },
    }
    with open(OUT_DIR / "oof_v1_2_01_provenance_and_source_audit.json", "w", encoding="utf-8") as f:
        json.dump(prov_record, f, indent=2)

    print(f"Class mapping verified: ml.train_eval.CLS_TO_IDX == ml.config.CLASSES ({len(classes)} classes)")
    print(f"ALIGNMENT EVIDENCE LEVEL: {alignment_evidence_level}")
    print(f"Notebook np.clip(..., 1e-6, 1.0) + renorm verified: {clip_1e6_audit['verified_clip_1e6_before_logloss']}")
    print(
        f"Log-loss conventions (n_zero_p_true={rec_te_ref['n_exact_zero_p_true']}): "
        f"unclipped sklearn default={rec_te_ref['log_loss_unclipped_sklearn_default']:.6f} | "
        f"clip 1e-15={rec_te_ref['log_loss_clip_1e15_renorm']:.6f} | "
        f"clip 1e-6 + renorm={rec_te_ref['log_loss']:.6f} (ref=1.0810)"
    )
    print("Like-for-like validation against nested_probability_quality.csv (strict tol = 5e-4):")
    for rc in ref_checks:
        print(
            f"  {rc['metric']:26s}: ref={rc['reference_nested_prob_quality']:.4f} | "
            f"recomp={rc['recomputed_te_probs']:.6f} | |diff|={rc['abs_diff_te']:.6f} | ok={rc['passed']}"
        )

    if gate_failures:
        raise RuntimeError("PHASE 1 MANDATORY GATE FAILED — STOPPING:\n  " + "\n  ".join(gate_failures))

    print("PHASE 1 MANDATORY GATE PASSED (6/6 like-for-like reference checks within strict tolerance).")
    return {
        "prov_record": prov_record,
        "alignment_evidence_level": alignment_evidence_level,
        "alignment_mode": alignment_mode,
        "target_df": target_df,
        "P_te_full": P_te_full,
        "P_rf_full": P_rf_full,
        "df_elig": df_elig,
        "P_te_elig": P_te_elig,
        "P_rf_elig": P_rf_elig,
        "y_elig": y_elig,
        "te_vs_rf_bit_identical": te_vs_rf_bit_identical,
    }


# ==============================================================================
# PHASE 2 — OOF PROBABILITY-QUALITY METRICS (DUAL CLEARLY LABELED LOG-LOSS + AP)
# ==============================================================================
def run_phase2_for_model(
    model_tag: str,
    alignment_evidence_level: str,
    df_elig: pd.DataFrame,
    P_elig: np.ndarray,
    y_elig: np.ndarray,
    classes: List[str],
    sessions_df: pd.DataFrame,
    fold_hp_df: pd.DataFrame,
) -> dict:
    y_pred = np.argmax(P_elig, axis=1)
    top_conf = np.max(P_elig, axis=1)
    top_corr = (y_pred == y_elig).astype(np.float64)

    llv = compute_log_loss_variants(y_elig, P_elig)
    brier_sum = compute_multiclass_brier(y_elig, P_elig, n_classes=9)
    brier_mean_cls = brier_sum / 9.0
    top1_acc = float(np.mean(top_corr))
    mean_conf = float(np.mean(top_conf))
    conf_minus_acc = mean_conf - top1_acc

    macro_f1_9 = float(f1_score(y_elig, y_pred, labels=list(range(9)), average="macro", zero_division=0))
    weighted_f1_9 = float(f1_score(y_elig, y_pred, labels=list(range(9)), average="weighted", zero_division=0))
    macro_f1_8 = float(f1_score(y_elig, y_pred, labels=list(range(1, 9)), average="macro", zero_division=0))
    weighted_f1_8 = float(f1_score(y_elig, y_pred, labels=list(range(1, 9)), average="weighted", zero_division=0))

    top_ece_15, top_bins_15 = compute_ece_bins(top_conf, top_corr, n_bins=15)
    top_ece_10, _ = compute_ece_bins(top_conf, top_corr, n_bins=10)
    ovr_ece_map, ovr_bins_15 = compute_ovr_ece_all_classes(y_elig, P_elig, classes, n_bins=15)
    mean_8fn_ovr_ece = float(np.mean([ovr_ece_map[c] for c in classes[1:]]))
    mean_9cls_ovr_ece = float(np.mean([ovr_ece_map[c] for c in classes]))

    prec_arr, rec_arr, f1_arr, supp_arr = precision_recall_fscore_support(
        y_elig, y_pred, labels=list(range(9)), zero_division=0
    )
    per_class_rows = []
    aps_all, aps_8fn = [], []
    for k, cname in enumerate(classes):
        y_bin = (y_elig == k).astype(int)
        p_k = P_elig[:, k]
        prev = float(np.mean(y_bin))
        ap_val = float(average_precision_score(y_bin, p_k)) if int(y_bin.sum()) > 0 else float("nan")
        ovr_brier = float(np.mean((p_k - y_bin) ** 2))
        aps_all.append(ap_val)
        if k >= 1:
            aps_8fn.append(ap_val)
        per_class_rows.append(
            {
                "model_array": model_tag,
                "alignment_evidence_level": alignment_evidence_level,
                "class_idx": k,
                "class_name": cname,
                "is_function_class": int(k >= 1),
                "support": int(supp_arr[k]),
                "prevalence_pct": round(100.0 * prev, 3),
                "pred_top1_count": int((y_pred == k).sum()),
                "n_exact_zero_p_true": int(((y_elig == k) & (p_k == 0.0)).sum()),
                "precision": round(float(prec_arr[k]), 4),
                "recall": round(float(rec_arr[k]), 4),
                "f1": round(float(f1_arr[k]), 4),
                "ovr_average_precision": round(ap_val, 4) if not np.isnan(ap_val) else np.nan,
                "ovr_ap_lift_over_prevalence": round(ap_val / prev, 2) if (prev > 0 and not np.isnan(ap_val)) else np.nan,
                "ovr_brier": round(ovr_brier, 5),
                "ovr_ece_15bins": round(ovr_ece_map[cname], 5),
                "mean_pred_prob": round(float(np.mean(p_k)), 5),
                "mean_prob_minus_prevalence": round(float(np.mean(p_k) - prev), 5),
            }
        )

    dev_map = dict(zip(sessions_df["participant_code"].astype(str), sessions_df["declared_device"].astype(str)))
    hp_map = {str(r["participant"]): r for _, r in fold_hp_df.iterrows()}
    part_rows = []
    for p, g in df_elig.groupby("participant_code", sort=True):
        idx = g.index.to_numpy()
        yp = y_elig[idx]
        Pp = P_elig[idx]
        yph = y_pred[idx]
        tc = top_conf[idx]
        tcor = top_corr[idx]

        p_llv = compute_log_loss_variants(yp, Pp)
        p_brier = compute_multiclass_brier(yp, Pp, n_classes=9)
        p_acc = float(np.mean(tcor))
        p_conf = float(np.mean(tc))
        present_9 = sorted(set(yp.tolist()))
        present_8 = [c for c in present_9 if c >= 1]
        p_mf1_9 = float(f1_score(yp, yph, labels=present_9, average="macro", zero_division=0))
        p_wf1_9 = float(f1_score(yp, yph, labels=present_9, average="weighted", zero_division=0))
        p_mf1_8 = float(f1_score(yp, yph, labels=present_8, average="macro", zero_division=0)) if present_8 else float("nan")
        p_ece15, _ = compute_ece_bins(tc, tcor, n_bins=15)
        p_ovr_map, _ = compute_ovr_ece_all_classes(yp, Pp, classes, n_bins=15)
        p_ovr_8 = float(np.mean([p_ovr_map[c] for c in classes[1:]]))

        hpr = hp_map.get(str(p), {})
        part_rows.append(
            {
                "model_array": model_tag,
                "alignment_evidence_level": alignment_evidence_level,
                "participant_code": str(p),
                "session_id": str(g["session_id"].iloc[0]),
                "declared_device": dev_map.get(str(p), ""),
                "n_elig_clean": len(yp),
                "n_pos_fn_samples": int((yp >= 1).sum()),
                "pos_fn_prevalence_pct": round(100.0 * float(np.mean(yp >= 1)), 2),
                "n_fn_classes_present": len(present_8),
                "n_exact_zero_p_true": p_llv["n_exact_zero_p_true"],
                "log_loss_unclipped_sklearn_default": round(p_llv["log_loss_unclipped_sklearn_default"], 4),
                "log_loss_clip_1e6_renorm": round(p_llv["log_loss_clip_1e6_renorm"], 4),
                "multiclass_brier": round(p_brier, 4),
                "top1_accuracy": round(p_acc, 4),
                "mean_top1_confidence": round(p_conf, 4),
                "conf_minus_acc_gap": round(p_conf - p_acc, 4),
                "macro_f1_present_classes": round(p_mf1_9, 4),
                "weighted_f1_present_classes": round(p_wf1_9, 4),
                "macro_f1_present_8fns": round(p_mf1_8, 4) if not np.isnan(p_mf1_8) else np.nan,
                "top_label_ece_15bins": round(p_ece15, 4),
                "mean_8fn_ovr_ece_15bins": round(p_ovr_8, 4),
                "ml_fixed_th_W4": float(hpr["ml_fixed_th"]) if "ml_fixed_th" in hpr else np.nan,
            }
        )

    part_df = pd.DataFrame(part_rows)
    global_row = {
        "model_array": model_tag,
        "alignment_evidence_level": alignment_evidence_level,
        "n_participants": len(part_df),
        "n_elig_clean": len(y_elig),
        "n_pos_fn_samples": int((y_elig >= 1).sum()),
        "pos_fn_prevalence_pct": round(100.0 * float(np.mean(y_elig >= 1)), 2),
        "n_exact_zero_p_true": llv["n_exact_zero_p_true"],
        "log_loss_unclipped_sklearn_default": round(llv["log_loss_unclipped_sklearn_default"], 4),
        "log_loss_unclipped_exact": llv["log_loss_unclipped_sklearn_default"],
        "log_loss_clip_1e6_renorm": round(llv["log_loss_clip_1e6_renorm"], 4),
        "log_loss_clip_1e6_exact": llv["log_loss_clip_1e6_renorm"],
        "log_loss_clip_1e15_renorm": round(llv["log_loss_clip_1e15_renorm"], 4),
        "log_loss_shift_unclipped_minus_1e6": round(llv["log_loss_shift_unclipped_minus_1e6"], 6),
        "log_loss_unclipped_definition": f"sklearn {sklearn.__version__} log_loss on raw te_probs (eps = np.finfo(float64).eps = 2.2204e-16)",
        "log_loss_clip_1e6_definition": "np.clip(te_probs, 1e-6, 1.0) + row renorm -> log_loss (matches Audit v3.4.1 notebook)",
        "multiclass_brier_sum_formula": round(brier_sum, 4),
        "multiclass_brier_mean_per_class": round(brier_mean_cls, 5),
        "brier_definition": BRIER_DEFINITION,
        "top1_accuracy": round(top1_acc, 4),
        "mean_top1_confidence": round(mean_conf, 4),
        "conf_minus_acc_gap": round(conf_minus_acc, 4),
        "macro_f1_9cls": round(macro_f1_9, 4),
        "weighted_f1_9cls": round(weighted_f1_9, 4),
        "macro_f1_8fns": round(macro_f1_8, 4),
        "weighted_f1_8fns": round(weighted_f1_8, 4),
        "macro_ovr_ap_9cls": round(float(np.mean(aps_all)), 4),
        "macro_ovr_ap_8fns": round(float(np.mean(aps_8fn)), 4),
        "ap_definition": AP_DEFINITION,
        "top_label_ece_15bins": round(top_ece_15, 4),
        "top_label_ece_10bins": round(top_ece_10, 4),
        "mean_8fn_ovr_ece_15bins": round(mean_8fn_ovr_ece, 4),
        "mean_9cls_ovr_ece_15bins": round(mean_9cls_ovr_ece, 4),
        "ece_definition": ECE_DEFINITION,
        "participant_mean_log_loss_unclipped": round(float(part_df["log_loss_unclipped_sklearn_default"].mean()), 4),
        "participant_sd_log_loss_unclipped": round(float(part_df["log_loss_unclipped_sklearn_default"].std(ddof=1)), 4),
        "participant_mean_log_loss_clip_1e6": round(float(part_df["log_loss_clip_1e6_renorm"].mean()), 4),
        "participant_sd_log_loss_clip_1e6": round(float(part_df["log_loss_clip_1e6_renorm"].std(ddof=1)), 4),
        "participant_mean_brier": round(float(part_df["multiclass_brier"].mean()), 4),
        "participant_sd_brier": round(float(part_df["multiclass_brier"].std(ddof=1)), 4),
        "participant_mean_top1_acc": round(float(part_df["top1_accuracy"].mean()), 4),
        "participant_sd_top1_acc": round(float(part_df["top1_accuracy"].std(ddof=1)), 4),
        "participant_mean_top_ece_15bins": round(float(part_df["top_label_ece_15bins"].mean()), 4),
        "participant_sd_top_ece_15bins": round(float(part_df["top_label_ece_15bins"].std(ddof=1)), 4),
    }

    return {
        "global_row": global_row,
        "per_class_rows": per_class_rows,
        "per_participant_rows": part_rows,
        "top_bins_rows": [{"model_array": model_tag, **r} for r in top_bins_15],
        "ovr_bins_rows": [{"model_array": model_tag, **r} for r in ovr_bins_15],
    }


# ==============================================================================
# PHASE 3 — DIAGNOSTIC PROBABILITY-THRESHOLD ANALYSIS (clean_eligible == 1)
# ==============================================================================
def run_phase3_threshold_diagnostic(
    model_tag: str,
    alignment_evidence_level: str,
    df_elig: pd.DataFrame,
    P_elig: np.ndarray,
    y_elig: np.ndarray,
    clean_reqs: pd.DataFrame,
    sessions_df: pd.DataFrame,
    classes: List[str],
    ml_simulator,
    ml_config,
) -> pd.DataFrame:
    print("\n" + "=" * 72)
    print(f"PHASE 3 — DIAGNOSTIC THRESHOLD ANALYSIS ({model_tag}, clean_eligible == 1)")
    print("=" * 72)

    assert len(df_elig) == len(P_elig) == len(y_elig)
    assert bool((df_elig["clean_eligible"] == 1).all())
    assert bool((df_elig["is_task_ui"] == 0).all())
    assert bool((df_elig["session_valid"] == 1).all())
    assert bool((df_elig["clean_label_valid"] == 1).all())
    assert bool((df_elig["t_ms"] <= df_elig["session_duration_ms"]).all())

    keep_alive_ms = ml_config.DEFAULT_KEEP_ALIVE_MS
    max_warm = ml_config.DEFAULT_MAX_WARM

    reqs_by_sid: Dict[str, List[dict]] = {}
    req_times_by_sid: Dict[str, List[float]] = {}
    for sid, g in clean_reqs.groupby("session_id", sort=False):
        sid = str(sid)
        gs = g.sort_values("request_t_ms", kind="mergesort").reset_index(drop=True)
        recs = []
        for idx, row in gs.iterrows():
            ct = float(row["request_t_ms"])
            cfn = str(row["fn"])
            aw = int(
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
                    "request_t_ms": ct,
                    "fn": cfn,
                    "cold_start_ms": float(row["cold_start_ms"]),
                    "already_warm": aw,
                    "is_cold": 1 - aw,
                }
            )
        reqs_by_sid[sid] = recs
        req_times_by_sid[sid] = [r["request_t_ms"] for r in recs]

    n_all_reqs = sum(len(v) for v in reqs_by_sid.values())
    n_cold_reqs = sum(r["is_cold"] for v in reqs_by_sid.values() for r in v)
    assert n_all_reqs == 691 and n_cold_reqs == 218

    fn_probs_elig = P_elig[:, 1:]
    max_fn_p_elig = np.max(fn_probs_elig, axis=1)
    arg_fn_elig = 1 + np.argmax(fn_probs_elig, axis=1)

    el_sids = df_elig["session_id"].astype(str).to_numpy()
    el_t = df_elig["t_ms"].to_numpy(float)
    el_next_idx = np.full(len(df_elig), -1, dtype=int)
    el_next_dt = np.full(len(df_elig), np.nan, dtype=float)
    el_next_fn = np.full(len(df_elig), "", dtype=object)
    el_next_cold = np.full(len(df_elig), -1, dtype=int)
    el_next_l_cold = np.full(len(df_elig), np.nan, dtype=float)

    for sid, idxs in df_elig.groupby("session_id", sort=False).indices.items():
        s_reqs = reqs_by_sid[str(sid)]
        r_times = req_times_by_sid[str(sid)]
        for i in idxs:
            j = bisect_right(r_times, el_t[i])
            if j < len(s_reqs):
                el_next_idx[i] = j
                el_next_dt[i] = s_reqs[j]["request_t_ms"] - el_t[i]
                el_next_fn[i] = s_reqs[j]["fn"]
                el_next_cold[i] = s_reqs[j]["is_cold"]
                el_next_l_cold[i] = s_reqs[j]["cold_start_ms"]

    rows = []
    for tau in DIAGNOSTIC_THRESHOLDS:
        cross_elig = max_fn_p_elig >= tau
        y_pred_tau = np.where(cross_elig, arg_fn_elig, 0)

        is_true_fn = y_elig >= 1
        is_pred_fn = y_pred_tau >= 1
        tp = int((is_true_fn & is_pred_fn & (y_pred_tau == y_elig)).sum())
        wrong_fn = int((is_true_fn & is_pred_fn & (y_pred_tau != y_elig)).sum())
        fp_from_none = int((~is_true_fn & is_pred_fn).sum())
        missed_fn = int((is_true_fn & ~is_pred_fn).sum())
        n_pred_fn = int(is_pred_fn.sum())
        n_true_fn = int(is_true_fn.sum())
        n_true_none = int((~is_true_fn).sum())

        s_prec = tp / n_pred_fn if n_pred_fn else 0.0
        s_rec = tp / n_true_fn if n_true_fn else 0.0
        s_f1 = (2 * s_prec * s_rec / (s_prec + s_rec)) if (s_prec + s_rec) else 0.0
        s_mf1_8 = float(f1_score(y_elig, y_pred_tau, labels=list(range(1, 9)), average="macro", zero_division=0))
        none_fpr = fp_from_none / n_true_none if n_true_none else 0.0

        cross_idx = np.where(cross_elig)[0]
        pws_by_sid: Dict[str, List[Tuple[float, str, float]]] = {}
        raw_all_covered, raw_cold_covered, raw_cold_ready = set(), set(), set()

        for i in cross_idx:
            sid = el_sids[i]
            pfn = classes[arg_fn_elig[i]]
            sc = float(max_fn_p_elig[i])
            pws_by_sid.setdefault(sid, []).append((float(el_t[i]), pfn, sc))

            j = el_next_idx[i]
            if j >= 0 and el_next_dt[i] <= PREDICTION_HORIZON_MS and pfn == el_next_fn[i]:
                key = (sid, int(j))
                raw_all_covered.add(key)
                if el_next_cold[i] == 1:
                    raw_cold_covered.add(key)
                    if el_next_dt[i] >= el_next_l_cold[i]:
                        raw_cold_ready.add(key)

        sim = ml_simulator.simulate_prewarms(
            clean_reqs,
            pws_by_sid,
            sessions_df=sessions_df,
            keep_alive_ms=keep_alive_ms,
            cold_scale=1.0,
            rtt_ms=0.0,
            enforce_slots=True,
            max_warm=max_warm,
        )
        s = sim["summary"]
        iss_df = sim["issues"]

        acc_strict_5s_cold = 0
        acc_strict_5s_ready_cold = 0
        if len(iss_df) > 0:
            for _, ir in iss_df.iterrows():
                sid = str(ir["session_id"])
                s_reqs = reqs_by_sid[sid]
                r_times = req_times_by_sid[sid]
                t_pw = float(ir["t_ms"])
                pfn = str(ir["fn"])
                j = bisect_right(r_times, t_pw)
                if j < len(s_reqs):
                    dt = s_reqs[j]["request_t_ms"] - t_pw
                    if 0.0 < dt <= PREDICTION_HORIZON_MS and pfn == s_reqs[j]["fn"] and s_reqs[j]["is_cold"] == 1:
                        acc_strict_5s_cold += 1
                        if dt >= s_reqs[j]["cold_start_ms"]:
                            acc_strict_5s_ready_cold += 1

        rows.append(
            {
                "analysis_role": "DIAGNOSTIC_ONLY_OOF_NOT_UNBIASED_SELECTION",
                "alignment_evidence_level": alignment_evidence_level,
                "model_array": model_tag,
                "threshold_tau": tau,
                "stream_type": "raw_unsmoothed_oof_probs_clean_eligible_eq_1",
                "n_clean_eligible_evaluated": len(df_elig),
                "layerA_sample_pred_fn_count": n_pred_fn,
                "layerA_sample_pred_fn_rate_pct": round(100.0 * n_pred_fn / len(y_elig), 2),
                "layerA_sample_tp": tp,
                "layerA_sample_wrong_fn": wrong_fn,
                "layerA_sample_fp_from_none": fp_from_none,
                "layerA_sample_missed_fn": missed_fn,
                "layerA_sample_fn_precision_pct": round(100.0 * s_prec, 2),
                "layerA_sample_fn_recall_pct": round(100.0 * s_rec, 2),
                "layerA_sample_fn_f1": round(s_f1, 4),
                "layerA_sample_8fn_macro_f1": round(s_mf1_8, 4),
                "layerA_sample_none_fpr_pct": round(100.0 * none_fpr, 2),
                "layerB_raw_cands_generated": len(cross_idx),
                "layerB_all_reqs_raw_5s_covered": len(raw_all_covered),
                "layerB_all_reqs_raw_5s_coverage_pct": _pct(len(raw_all_covered), n_all_reqs),
                "layerB_cold_reqs_raw_5s_covered": len(raw_cold_covered),
                "layerB_cold_reqs_raw_5s_coverage_pct": _pct(len(raw_cold_covered), n_cold_reqs),
                "layerB_cold_reqs_raw_5s_ready": len(raw_cold_ready),
                "layerB_cold_reqs_raw_5s_ready_pct": _pct(len(raw_cold_ready), n_cold_reqs),
                "layerC_postslot_accepted_prewarms": int(s["issues_total"]),
                "layerC_postslot_strict_5s_cold_covered": acc_strict_5s_cold,
                "layerC_postslot_strict_5s_cold_recall_pct": _pct(acc_strict_5s_cold, n_cold_reqs),
                "layerC_postslot_strict_5s_cold_ready": acc_strict_5s_ready_cold,
                "layerC_postslot_strict_5s_cold_ready_pct": _pct(acc_strict_5s_ready_cold, n_cold_reqs),
                "layerC_op_90s_cold_hits": int(s["full_hits"] + s["partial_hits"]),
                "layerC_op_90s_recall_pct": float(s["overall_recall_pct"]),
                "layerC_op_90s_precision_pct": float(s["precision_pct"]),
                "layerC_op_90s_wasted_prewarms": int(s["issues_wasted"]),
                "layerC_op_90s_wasted_mb_s": float(s["wasted_mb_s"]),
                "layerC_op_90s_total_prewarm_mb_s": float(s["total_prewarm_mb_s"]),
                "layerC_op_90s_mean_saved_ms": float(s["mean_saved_per_cold_ms"]),
                "layerC_op_90s_p95_latency_ms": float(s["p95_latency_ms"]),
            }
        )

    return pd.DataFrame(rows)


# ==============================================================================
# MARKDOWN REPORT GENERATOR
# ==============================================================================
def write_markdown_report(
    p1: dict,
    global_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    thresh_df: pd.DataFrame,
):
    prov = p1["prov_record"]
    chain = prov["source_code_chain_trace"]["chain_verification"]
    ev_lvl = prov["alignment_evidence_level"]
    rf_eq = prov["te_probs_vs_te_probs_rf"]["bit_identical_across_all_22_folds"]
    ll_aud = prov["logloss_clip_convention_audit"]
    g0 = global_df.iloc[0]
    m_tag = g0["model_array"]
    pc0 = per_class_df[per_class_df["model_array"] == m_tag]
    th0 = thresh_df[thresh_df["model_array"] == m_tag]

    lines = [
        "# Post-Hoc OOF Probability Audit Report (`oof_v1_2`) — Audit v3.4.1-boundary-clean",
        "",
        "## 1. Phase 1 Mandatory Gate — Provenance, Alignment & Like-for-Like Validation",
        f"- **Alignment evidence classification:** **`{ev_lvl}`**",
        f"- **Epistemic boundary:** {prov['alignment_claim_note']}",
        f"- **4-link source-code chain trace:** Link 1 (`ml/features.py` sort + unique `(session_id, t_ms)` keys) = `{chain['link1_feature_construction_order_traced']}`, Link 2 (outer-fold mask) = `{chain['link2_outer_fold_selection_order_preserving']}`, Link 3 (`predict_proba` traced) = `{chain['link3_predict_proba_on_outer_slice_traced']}`, Link 4 (`savez` traced) = `{chain['link4_savez_export_traced']}`.",
        f"- **Class mapping:** `ml.train_eval.CLS_TO_IDX` imported directly and verified identical to `ml.config.CLASSES` (`{prov['class_mapping_audit']['classes_from_ml_config']}`).",
        f"- **`te_probs` vs `te_probs_rf`:** Bit-for-bit identical across all 22 folds = `{rf_eq}` (`max |diff| = {prov['te_probs_vs_te_probs_rf']['max_abs_diff']:.3e}`).",
        f"- **Like-for-like validation against `nested_probability_quality.csv` (strict tolerance `5e-4`):** **6/6 checks PASSED** after matching the original `Untitled1.ipynb` Cell 13 preprocessing (`np.clip(P, 1e-6, 1.0)` + row renormalization; notebook source verified = `{ll_aud['notebook_clip_1e6_verified']}`).",
        "",
        f"## 2. Phase 2 — Global & Per-Class OOF Probability Quality (`{m_tag}`)",
        f"- **Sample scope:** `n = {int(g0['n_elig_clean'])}` boundary-clean eligible samples (`clean_eligible == 1`) across `22` participants (`{int(g0['n_pos_fn_samples'])}` function-positive, `{g0['pos_fn_prevalence_pct']}%`).",
        f"- **Multiclass Log Loss — Unclipped raw OOF (`sklearn {prov['sklearn_version']}` default `eps = float64.eps`):** **`{g0['log_loss_unclipped_sklearn_default']}`** (`{g0['log_loss_unclipped_exact']:.6f}`; participant mean `{g0['participant_mean_log_loss_unclipped']} ± {g0['participant_sd_log_loss_unclipped']}`).",
        f"- **Multiclass Log Loss — Audit v3.4.1 `clip(1e-6) + renorm` convention:** **`{g0['log_loss_clip_1e6_renorm']}`** (`{g0['log_loss_clip_1e6_exact']:.6f}`; participant mean `{g0['participant_mean_log_loss_clip_1e6']} ± {g0['participant_sd_log_loss_clip_1e6']}`; reproduces published `1.0810`).",
        f"- **Log-Loss Clipping Sensitivity:** Exactly `{int(g0['n_exact_zero_p_true'])}` samples have `p_true == 0.0`, explaining the entire `{g0['log_loss_shift_unclipped_minus_1e6']:+.6f}` difference between `1e-6` clipping (`-ln(1e-6)=13.8155`) and machine-epsilon clipping (`-ln(2.22e-16)=36.0437`). Legacy sklearn `1e-15` clipping yields `{g0['log_loss_clip_1e15_renorm']}` (only `-0.000304` below machine epsilon).",
        f"- **Multiclass Brier Score** (`{BRIER_DEFINITION}`): `{g0['multiclass_brier_sum_formula']}` (mean per class `= {g0['multiclass_brier_mean_per_class']}`; participant mean `{g0['participant_mean_brier']} ± {g0['participant_sd_brier']}`).",
        f"- **Top-1 Accuracy & F1 (argmax):** Top-1 accuracy `{g0['top1_accuracy']}` (participant mean `{g0['participant_mean_top1_acc']} ± {g0['participant_sd_top1_acc']}`); 9-class Macro F1 `{g0['macro_f1_9cls']}`, Weighted F1 `{g0['weighted_f1_9cls']}`; 8-function Macro F1 `{g0['macro_f1_8fns']}`, Weighted F1 `{g0['weighted_f1_8fns']}`.",
        f"- **Discrimination — OvR Average Precision (AP):** 9-class Macro OvR AP `{g0['macro_ovr_ap_9cls']}`; 8-function Macro OvR AP `{g0['macro_ovr_ap_8fns']}`. *Definition:* {AP_DEFINITION}.",
        f"- **Calibration & Confidence:** Mean Top-1 confidence `{g0['mean_top1_confidence']}` vs empirical accuracy `{g0['top1_accuracy']}` (gap `{g0['conf_minus_acc_gap']:+.4f}`); 15-bin Top-Label ECE `{g0['top_label_ece_15bins']}` (10-bin: `{g0['top_label_ece_10bins']}`); 15-bin Mean 8-Function OvR ECE `{g0['mean_8fn_ovr_ece_15bins']}`.",
        "",
        "### Per-Class OOF Summary (OvR Average Precision, F1 & Calibration)",
        "| Class | Support | Prev. (%) | Zeros | Prec. | Recall | F1 | OvR AP | Lift | OvR ECE (15b) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in pc0.iterrows():
        lines.append(
            f"| `{r['class_name']}` | {int(r['support'])} | {r['prevalence_pct']:.2f}% | "
            f"{int(r['n_exact_zero_p_true'])} | "
            f"{r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | "
            f"{r['ovr_average_precision']:.4f} | {r['ovr_ap_lift_over_prevalence']:.1f}x | {r['ovr_ece_15bins']:.5f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Phase 3 — Diagnostic Probability-Threshold Sweep (`clean_eligible == 1`, DIAGNOSTIC ONLY)",
            "- **Methodological boundary:** Uses raw unsmoothed OOF probabilities filtered strictly to `clean_eligible == 1`. Strictly diagnostic — selecting a threshold from outer OOF probabilities is biased and does **not** replace the nested `v2.1` primary results.",
            "",
            "| $\\tau$ | Layer A: Sample Fn Prec / Rec / 8-Fn Macro-F1 | Layer B: Raw 5 s Cold Cover / Ready ($n=218$) | Layer C (Diag. Replay): Accepted 5 s Cold / Ready | Layer C (Diag. Replay): Op. 90 s Recall / Prec / Wasted |",
            "| :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for _, r in th0.iterrows():
        lines.append(
            f"| {r['threshold_tau']:.2f} | "
            f"{r['layerA_sample_fn_precision_pct']:.1f}% / {r['layerA_sample_fn_recall_pct']:.1f}% / {r['layerA_sample_8fn_macro_f1']:.3f} | "
            f"{int(r['layerB_cold_reqs_raw_5s_covered'])} ({r['layerB_cold_reqs_raw_5s_coverage_pct']:.1f}%) / "
            f"{int(r['layerB_cold_reqs_raw_5s_ready'])} ({r['layerB_cold_reqs_raw_5s_ready_pct']:.1f}%) | "
            f"{int(r['layerC_postslot_strict_5s_cold_covered'])} ({r['layerC_postslot_strict_5s_cold_recall_pct']:.1f}%) / "
            f"{int(r['layerC_postslot_strict_5s_cold_ready'])} ({r['layerC_postslot_strict_5s_cold_ready_pct']:.1f}%) | "
            f"{r['layerC_op_90s_recall_pct']:.1f}% / {r['layerC_op_90s_precision_pct']:.1f}% / {int(r['layerC_op_90s_wasted_prewarms'])} |"
        )

    lines.extend(
        [
            "",
            "## 4. Scope Boundaries & Remaining Limitations",
            "- **Supported directly by OOF probabilities:** Unbiased 22-fold outer OOF multiclass log loss (under both explicit clipping conventions), Brier score, Top-1 accuracy, F1, OvR Average Precision (AP), 15-bin Top-Label & OvR reliability/ECE, participant-level variance, and diagnostic decoupling of probability classification from slot-constrained prewarming.",
            "- **NOT supported by OOF probabilities alone:** (1) Pointer kinematics vs. route/DOM attribution (requires retraining feature-ablation models), (2) unbiased new threshold/policy optimization (requires nested inner-CV policy replay with causal EMA, visibility gating, keep-alive, and slot constraints), and (3) live FaaS startup variance, network jitter, and billing behavior (requires real FaaS deployment).",
            "",
        ]
    )
    (OUT_DIR / "oof_v1_2_06_audit_report.md").write_text("\n".join(lines), encoding="utf-8")


# ==============================================================================
# MAIN ORCHESTRATOR
# ==============================================================================
def main():
    ml_parent = _locate_ml_parent()
    sys.path.insert(0, str(ml_parent))
    from ml.config import CLASSES
    import ml.config as ml_config
    import ml.simulator as ml_simulator
    from ml.train_eval import CLS_TO_IDX

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    class_map_audit = verify_class_mapping(CLASSES, CLS_TO_IDX)

    json_files = sorted(CKPT_DIR.glob("fold_*.json"))
    npz_files = sorted(CKPT_DIR.glob("fold_*.npz"))
    sessions_df = pd.read_csv(OUT_REMOTE_DIR / "sessions.csv")
    sessions_df["session_id"] = sessions_df["session_id"].astype(str)
    sessions_df["participant_code"] = sessions_df["participant_code"].astype(str)
    sessions_df["duration_ms"] = pd.to_numeric(sessions_df["duration_ms"], errors="coerce")

    raw_reqs = ml_simulator.load_requests_from_out(str(OUT_REMOTE_DIR))
    t_end_map = dict(zip(sessions_df["session_id"], sessions_df["duration_ms"]))
    clean_reqs = raw_reqs[raw_reqs["request_t_ms"] <= raw_reqs["session_id"].map(t_end_map)].copy().reset_index(drop=True)
    assert len(clean_reqs) == 691

    ref_prob_df = pd.read_csv(AUDIT_DIR / "nested_probability_quality.csv")
    fold_hp_df = pd.read_csv(AUDIT_DIR / "nested_fold_hyperparams.csv")

    source_trace = trace_original_source_provenance(
        ml_parent=ml_parent,
        notebooks_dir=COLAB_NOTEBOOKS_DIR,
        extra_search_dirs=[AUDIT_DIR, PROJECT_DIR],
    )
    clip_1e6_audit = inspect_notebook_clip_1e6_for_prob_quality(COLAB_NOTEBOOKS_DIR)

    df_labeled, labeled_diag = build_boundary_clean_labeled_table(
        OUT_REMOTE_DIR / "labeled.csv", sessions_df, clean_reqs, CLS_TO_IDX
    )

    p1 = phase1_verify_provenance_and_alignment(
        df_labeled=df_labeled,
        labeled_diag=labeled_diag,
        json_files=json_files,
        npz_files=npz_files,
        ref_prob_df=ref_prob_df,
        fold_hp_df=fold_hp_df,
        classes=CLASSES,
        cls_to_idx=CLS_TO_IDX,
        class_map_audit=class_map_audit,
        source_trace=source_trace,
        clip_1e6_audit=clip_1e6_audit,
    )

    print("\n" + "=" * 72)
    print("PHASE 2 — COMPUTING OOF PROBABILITY-QUALITY METRICS")
    print("=" * 72)
    ev_lvl = p1["alignment_evidence_level"]
    models_to_eval = [("Selected_RF_te_probs", p1["P_te_elig"])]
    if not p1["te_vs_rf_bit_identical"]:
        models_to_eval.append(("Verified_secondary_te_probs_rf", p1["P_rf_elig"]))

    global_rows, per_class_rows, per_part_rows, top_bins_rows, ovr_bins_rows = [], [], [], [], []
    thresh_dfs = []

    for m_tag, P_elig_m in models_to_eval:
        p2 = run_phase2_for_model(
            model_tag=m_tag,
            alignment_evidence_level=ev_lvl,
            df_elig=p1["df_elig"],
            P_elig=P_elig_m,
            y_elig=p1["y_elig"],
            classes=CLASSES,
            sessions_df=sessions_df,
            fold_hp_df=fold_hp_df,
        )
        global_rows.append(p2["global_row"])
        per_class_rows.extend(p2["per_class_rows"])
        per_part_rows.extend(p2["per_participant_rows"])
        top_bins_rows.extend(p2["top_bins_rows"])
        ovr_bins_rows.extend(p2["ovr_bins_rows"])

        t_df = run_phase3_threshold_diagnostic(
            model_tag=m_tag,
            alignment_evidence_level=ev_lvl,
            df_elig=p1["df_elig"],
            P_elig=P_elig_m,
            y_elig=p1["y_elig"],
            clean_reqs=clean_reqs,
            sessions_df=sessions_df,
            classes=CLASSES,
            ml_simulator=ml_simulator,
            ml_config=ml_config,
        )
        thresh_dfs.append(t_df)

    global_df = pd.DataFrame(global_rows)
    per_class_df = pd.DataFrame(per_class_rows)
    per_part_df = pd.DataFrame(per_part_rows)
    top_bins_df = pd.DataFrame(top_bins_rows)
    ovr_bins_df = pd.DataFrame(ovr_bins_rows)
    thresh_df = pd.concat(thresh_dfs, ignore_index=True)

    global_df.to_csv(OUT_DIR / "oof_v1_2_03a_global_oof_metrics.csv", index=False)
    per_class_df.to_csv(OUT_DIR / "oof_v1_2_03b_per_class_oof_metrics.csv", index=False)
    per_part_df.to_csv(OUT_DIR / "oof_v1_2_03c_per_participant_oof_metrics.csv", index=False)
    top_bins_df.to_csv(OUT_DIR / "oof_v1_2_04a_reliability_top_label_bins.csv", index=False)
    ovr_bins_df.to_csv(OUT_DIR / "oof_v1_2_04b_reliability_ovr_class_bins.csv", index=False)
    thresh_df.to_csv(OUT_DIR / "oof_v1_2_05_threshold_diagnostic.csv", index=False)

    write_markdown_report(p1, global_df, per_class_df, thresh_df)

    print("\nGlobal OOF Metrics Summary:")
    print(
        global_df[
            [
                "model_array", "alignment_evidence_level", "n_elig_clean",
                "log_loss_unclipped_sklearn_default", "log_loss_clip_1e6_renorm",
                "multiclass_brier_sum_formula", "top1_accuracy", "macro_f1_9cls",
                "macro_f1_8fns", "macro_ovr_ap_8fns", "top_label_ece_15bins",
                "mean_8fn_ovr_ece_15bins",
            ]
        ].to_string(index=False)
    )
    print("\nALL OOF PROBABILITY AUDIT V1.2 PHASES (1-3) COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
