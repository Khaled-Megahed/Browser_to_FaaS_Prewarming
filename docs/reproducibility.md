# Reproducibility Guide

## 1. Verified Software Environment

All authoritative Python experiments and Node.js application tests were verified under the following exact software versions:

### Python Stack ([`../requirements.txt`](../requirements.txt))
- **Python:** `3.12.7`
- `scikit-learn==1.6.1`
- `numpy==2.4.6`
- `pandas==2.2.3`
- `scipy==1.16.3`
- `joblib==1.6.0`
- `cloudpickle==3.1.3`
- `threadpoolctl==3.8.0`
- `python-dateutil==4.0.0`
- `pytz==2026.6`
- `tzdata==2026.6`

### Node.js Stack ([`../application/source/package.json`](../application/source/package.json))
- **Node.js:** `v22.20.0`
- Built-in Node modules (`node:http`, `node:fs`, `node:path`, `node:crypto`, `node:zlib`, `node:test`, `node:assert/strict`) power the local server, export scripts, and all 53 unit tests.
- `package.json` declares `firebase-admin` (`^12.7.0`) and devDependency `puppeteer-core` (`^23.11.1`) for optional Firebase / browser E2E workflows.

### LaTeX Toolchain
- `paper/main.tex` targets `IEEEtran` (`conference`) with `pdflatex` + `bibtex` (compiled via Overleaf to 19 pages).

---

## 2. Verified Checks Runnable Directly From This Repository

### A. Run the Application Unit Tests (`53/53`)

```bash
cd application/source
npm test
```

### B. Verify Python ML Package & Script Syntax

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python -m compileall -q ml/
python -c "import sys; sys.path.insert(0, 'ml/source'); from ml.config import FUNCTIONS, CLASSES, COLD_START_MS, DEFAULT_KEEP_ALIVE_MS, DEFAULT_MAX_WARM; from ml.features import build_feature_matrix; from ml.simulator import load_requests_from_out, simulate_prewarms, apply_slot_constraints; from ml.baselines import generate_oracle_prewarms; from ml.train_eval import CLS_TO_IDX, build_models; print(len(FUNCTIONS), len(CLASSES), list(build_models(42)))"
```

Expected output: `8 9 ['LogisticRegression', 'RandomForest', 'HistGradientBoosting', 'MLP']`.

---

## 3. Re-Running Full ML Training & Simulation (Requires Restricted Data)

Because raw participant `.jsonl` traces and participant-level processed CSVs (`sessions.csv`, `samples.csv`, `labeled.csv`, `events.csv`, `fn_calls.csv`, `target_map.csv`, `rule_baseline_*.csv`) are excluded from public distribution for privacy (see [`../data/README.md`](../data/README.md)), the full 22-fold Nested LOPO training scripts cannot execute end-to-end without authorized access to the processed dataset directory (`PROCESSED_DATA_DIR`).

When `PROCESSED_DATA_DIR` (and `RAW_DATA_DIR` for `export_rule_ka.mjs`) are provided:

```bash
# 1. 154-fold macro ablation + Full_99 control gate
python ml/scripts/ablation/run_ablation_sk161.py

# 2. 22-fold deterministic DOM-Hover-Only baseline
python ml/scripts/dom_hover_only/run_dom_hover_lopo.py

# 3. Keep-alive sensitivity (15, 30, 60, 90 s)
node ml/scripts/keep_alive_sensitivity/export_rule_ka.mjs
python ml/scripts/keep_alive_sensitivity/run_keep_alive_sensitivity.py

# 4. Per-function and lead-time mechanism analysis
python ml/scripts/feature_mechanism_analysis/run_feature_mechanism_analysis.py

# 5. 88-fold targeted DOM geometry vs. hover dwell decomposition
python ml/scripts/feature_decomposition/run_feature_decomposition.py
```

## 4. Known Reproducibility Notes

1. **Deterministic Seed:** All Nested LOPO candidate models and bootstrap resamples use `seed = 42` (`SEED = 42`).
2. **BLAS Floating-Point Tolerance:** On multi-core OpenBLAS systems, `LogisticRegression` probabilities can exhibit ~`1.16e-4` numerical variation across CPU thread schedules (`experiments/feature_ablation/decomposition_parity_check.json`), whereas `RandomForest` differences are machine-epsilon (`2.22e-16`) and all operational `90 s` / `15 s` metrics show `0.0 ms` difference.
3. **Log-Loss Preprocessing Convention:** In Section IV-I of the manuscript, both the notebook clipping convention (`np.clip(P, 1e-6, 1.0)` + row renormalization = `1.0810`) and raw scikit-learn `float64` epsilon clipping (`1.0855`) are reported explicitly.
4. **Fitted Estimator Pickles:** To keep repository size lean, fitted `.pkl` model binaries are not stored; models are deterministically refitted from `ml/source/ml/train_eval.py` (`seed = 42`).
