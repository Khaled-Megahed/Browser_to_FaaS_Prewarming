# Dataset Availability, Provenance, and Privacy (`data/`)

## 1. Public Availability Notice

**Raw participant traces and participant-level processed CSVs are NOT publicly included in this repository.**

- **Why Excluded:** Although participants are identified by random 6-character codes (`public/js/lib/code.js`) rather than names or emails, the raw NDJSON session traces (`*.jsonl`) and processed sample/event tables (`samples.csv`, `labeled.csv`, `events.csv`, `sessions.csv`) contain fine-grained behavioral interaction trajectories, viewport/browser fingerprints, and session-level metadata collected under the study's academic-use-only retention notice (*"Anonymous data is retained for academic research purposes only"* in `application/source/public/js/config.js`).
- **What Is Included:**
  - Full schema documentation ([`data_dictionary.md`](data_dictionary.md))
  - Application logging, preprocessing, and export code ([`../application/source/`](../application/source/))
  - Aggregate, non-identifying experimental results ([`../experiments/`](../experiments/))
  - Detailed privacy and exclusion audit ([`../DATA_PUBLICATION_AND_PRIVACY_REPORT.md`](../DATA_PUBLICATION_AND_PRIVACY_REPORT.md))

## 2. Dataset Summary & Provenance

- **Collection Mode:** Remote Shadow Mode deployment of the *Al-Warraq* eight-function bookstore SPA (`tools/serve.js` + `public/js/logger.js`), sampled at `sampleMs = 25 ms` (40 Hz active target; measured active median `25.1 ms` / `39.8 Hz`) and `idleSampleMs = 500 ms` (2 Hz idle target).
- **Cohort Filtering (`37 → 22` Valid Sessions):**
  - `37` raw recorded sessions total.
  - `14` excluded as incomplete task protocols (all lacked `session_end` and completed fewer than 3 tasks).
  - `1` excluded via `exclude_sessions.json` as a researcher deployment test run.
  - **`22` retained valid participants** (`8` external mouse, `14` laptop touchpad by `declared_device` at $t = 0$).
- **Processed Counts & Boundary-Clean Audit (`Audit v3.4.1-boundary-clean`):**
  - `81,228` raw interaction samples (`27,124` events, `23,878` `target_map` layout rows covering `304` FaaS-mapped DOM element IDs with `0` multi-function conflicts).
  - Removing `209` post-session events ($t > t_{\text{end}}$) reduces deduplicated requests (`300 ms` window) from `694` to **`691`** (`473` already-warm, `218` cold under 90 s keep-alive).
  - Reclassifying `37` post-session-derived labels as right-censored (`label_valid = 0`) and excluding `6,492` study task-overlay rows (`is_task_ui = 1`) yields **`74,226` boundary-clean training-eligible samples** (`38,007` `none`, `36,219` function-positive).

## 3. Requesting Access for Academic Verification

Researchers or faculty reviewers wishing to inspect the raw or processed datasets for academic verification may contact the author (Khaled Mohamed Taha, Department of Computer Science, Mansoura University, Egypt). Access can only be considered where permitted by the applicable participant consent terms and institutional research policy.
