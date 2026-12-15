# Data Publication and Privacy Report

**Repository:** `Khaled-Megahed/Browser_to_FaaS_Prewarming` (`https://github.com/Khaled-Megahed/Browser_to_FaaS_Prewarming`)  
**Audit Date:** `2026-12-15`  
**Publication Posture:** **PUBLIC Curated Aggregate-Only Repository (Author-Authorized) / Restricted Participant Data Strictly Excluded**

---

## 1. Consent and Data-Sharing Assessment

Inspection of `application/source/public/js/config.js` (`L15`) confirms the study retention notice states:

> *"Anonymous data is retained for academic research purposes only"* (`تُحفظ البيانات المجهولة لأغراض البحث الأكاديمي فقط`)

No explicit participant consent clause authorizing unrestricted public open-data release on GitHub was verified. Additionally, pseudonymized 6-character session codes do not guarantee non-re-identifiability when combined with high-frequency pointer kinematics, viewport dimensions, browser family, DPR, and exact event timestamps.

**Decision:** Do **not** publish raw participant telemetry or participant-level records publicly. Retain only aggregate, non-identifying experimental CSVs/JSONs, schema documentation (`data/data_dictionary.md`), and the collection/ML code.

---

## 2. Excluded File Categories and Reasons

| Excluded Category | Source Location in Authoritative Package | Reason for Exclusion |
|---|---|---|
| **Raw participant `.jsonl` session traces & manifest** (`38` files, `39.32 MB`) | `05_DATA/raw_sessions/` | Fine-grained behavioral interaction trajectories, timestamps, and viewport/browser metadata collected under academic-use-only retention terms |
| **Participant-level processed CSVs** (`14` files, `~55 MB`) | `05_DATA/processed_dataset/` and `03_APPLICATION_SOURCE/bookstore_application/out/` | Contains per-session/per-sample behavioral traces (`samples.csv`, `labeled.csv`, `events.csv`, `sessions.csv`, etc.) tied to participant session codes |
| **Per-participant / per-fold evaluation CSVs, NPZ arrays, & checkpoints** | `06_EXPERIMENTAL_RESULTS/**/per_participant*`, `fold_*`, `checkpoints/`, `predictions/`, `per_run_outputs/`, `decision_traces/`, `per_fold_sim/`, `inner_cv_grid_scores.csv`, `hits_*`, `issues_*`, `rule_native_ka/` | Per-participant metrics, fold-indexed predictions, and session-level simulation logs that expose participant-specific patterns and bloat repository size |
| **Colab notebook with embedded outputs & local paths** | `04_ML_SOURCE/scripts/notebooks/Untitled1.ipynb` | Large (`866 KB`) notebook containing Colab/local drive references and intermediate cell outputs; authoritative logic is preserved cleanly in `ml/source/` and `ml/scripts/` |
| **Pre-restoration 21-reference manuscript backup & conflict snapshots** | `10_CONFLICTS_PENDING_REVIEW/` | Superseded 21-reference draft (`180dd1fd...`) and internal conflict tracking excluded per author bibliography policy |
| **Internal audit logs, temporary presentation build/render files, & local environments** | `08_AUDIT_EVIDENCE/`, `02_LATEX_BUILD/`, `11_PRESENTATION/{EXPECTED_QA,PRESENTER_GUIDE_AR,PRESENTATION_CHANGELOG,SLIDE_EVIDENCE_MAP}`, `.venv_sk161/`, `node_modules/`, `__pycache__/` | Internal QA notes, build artifacts, and virtual environments not appropriate for the curated public-facing repository |

---

## 3. Privacy & Security Scan Results on Curated Repository

Automated scanning across all curated files verifies:

1. **Secrets / API Keys / Credentials:** `0` real secrets or `.env` files included.
   - `application/source/.env.example` contains placeholder text (`ADMIN_TOKEN=replace-with-32-char-random-secret`).
   - `application/source/public/js/config.js` contains Firebase placeholder strings (`PUT_API_KEY`, `PUT_PROJECT_ID`, `PUT_APP_ID`).
   - `application/source/tests/unit.test.js` and `tests/e2e.mjs` contain synthetic test-only `Bearer` header strings (`'Bearer nope'`, `'Bearer wrong-token'`) for testing HTTP 401/405/503 auth guards.
2. **IP Addresses & Raw Session Logs:** `0` IPv4 participant addresses, `0` `.jsonl` files, `0` participant-level CSV files.
3. **Participant Identifiers (`R[A-Z0-9]{7}`):** `0` unpublished participant IDs exist in the curated repository. Only three documented codes appear where strictly part of published text or unit tests:
   - `RLBB7CHB` (researcher deployment test run in `exclude_sessions.json`, `tools/export.js`, `tests/unit.test.js`, and `paper/main.tex`)
   - `RZKY45UY` (boundary-clean post-session censor check documented in `paper/main.tex` and `ml/scripts/ablation/run_ablation_sk161.py`)
   - `RSNS9LM9` (15 zero-probability OOF log-loss samples documented in `paper/main.tex` Table XIV and `ml/scripts/audit/posthoc_oof_probability_audit_v1_2.py`)
   - *Note:* An unpublished fold code previously referenced in `run_feature_decomposition.py` was parameterized via `PARITY_FOLD_ID` so it does not appear in the repository.
4. **Absolute Local Machine Paths:** `0` machine-specific absolute filesystem paths (Windows drive paths or Colab Drive mounts) remain in source scripts or JSON configs (`ml/configs/` and `ml/scripts/` were sanitized to portable relative/environment-variable paths).
5. **Personal Email Notice (Author Review Item):** The author's correspondence email (`khaled00megahed@gmail.com`) appears on Page 1 of the compiled manuscript (`paper/final_paper.pdf` and `paper/main.tex`) as standard academic author correspondence, and nowhere else in code or configs. The author should confirm keeping this correspondence address prior to making the repository public.
