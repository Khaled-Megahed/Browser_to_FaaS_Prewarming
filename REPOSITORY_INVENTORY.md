# Repository Inventory

**Repository Name:** `Browser_to_FaaS_Prewarming` (`https://github.com/Khaled-Megahed/Browser_to_FaaS_Prewarming`)  
**Project Title:** *Browser-Side Interaction and Context Signals for Proactive FaaS Prewarming: A Trace-Driven Evaluation*  
**Author:** Khaled Mohamed Taha (Department of Computer Science, Mansoura University, Egypt)  
**Generated:** `2026-12-15`

## 1. Directory Summary

| Directory | File Count | Total Size (Bytes) | Purpose |
|---|---:|---:|---|
| `(root)` | 8 (+3 reports/manifest) | 32,058+ | README, `.gitignore`, `requirements.txt`, citation, license status, governance & validation reports |
| `paper/` | 9 | 2,536,428 | Authoritative 15-reference `main.tex`, `references.bib`, 5 PNG figures, 19-page `final_paper.pdf`, `README.md` |
| `presentation/` | 3 | 2,584,191 | 16-slide editable OpenXML PPTX, PDF export, `README.md` |
| `proposal/` | 4 | 735,311 | Updated 14-page `project_proposal.pdf`, editable `project_proposal.html`, `build_proposal_pdf.ps1`, `README.md` |
| `application/` | 124 | 1,396,433 | *Al-Warraq* 8-function bookstore SPA, Shadow Mode collector, tools, 53 unit tests, `README.md` |
| `ml/` | 25 | 544,391 | Offline Python `ml` package, sanitized experiment/audit scripts, configs, `README.md` |
| `experiments/` | 43 | 445,876 | Aggregate, non-identifying CSV/JSON outputs and statistical tables, `README.md` |
| `data/` | 2 | 7,750 | Dataset provenance, privacy policy, and feature/schema dictionary (no raw traces) |
| `docs/` | 6 | 21,741 | Architecture, methodology, reproducibility, boundaries, AI usage disclosure, limitations |
| `scripts/` | 1 | 1,724 | Index of runnable application and ML scripts |

## 2. Complete Curated File Listing

| Path | Size (Bytes) |
|---|---:|
| `.gitignore` | 1,021 |
| `application/README.md` | 5,105 |
| `application/source/.dockerignore` | 100 |
| `application/source/.env.example` | 1,021 |
| `application/source/.firebaserc.example` | 48 |
| `application/source/.gitignore` | 193 |
| `application/source/data/exclude_sessions.json` | 102 |
| `application/source/DEPLOY_REMOTE.md` | 5,711 |
| `application/source/Dockerfile` | 738 |
| `application/source/export_command.txt` | 57 |
| `application/source/firebase.json` | 336 |
| `application/source/firestore.rules` | 1,073 |
| `application/source/functions/deploy-knative.sh` | 917 |
| `application/source/functions/Dockerfile` | 90 |
| `application/source/functions/package.json` | 72 |
| `application/source/functions/PROTOTYPE_NOTICE.md` | 1,202 |
| `application/source/functions/server.js` | 1,356 |
| `application/source/package-lock.json` | 98,552 |
| `application/source/package.json` | 361 |
| `application/source/public/covers/book-01.jpg` | 8,053 |
| `application/source/public/covers/book-02.jpg` | 10,644 |
| `application/source/public/covers/book-03.jpg` | 10,794 |
| `application/source/public/covers/book-04.jpg` | 7,898 |
| `application/source/public/covers/book-05.jpg` | 12,908 |
| `application/source/public/covers/book-06.jpg` | 11,681 |
| `application/source/public/covers/book-07.jpg` | 6,345 |
| `application/source/public/covers/book-08.jpg` | 11,306 |
| `application/source/public/covers/book-09.jpg` | 6,533 |
| `application/source/public/covers/book-10.jpg` | 5,867 |
| `application/source/public/covers/book-11.jpg` | 5,725 |
| `application/source/public/covers/book-12.jpg` | 19,152 |
| `application/source/public/covers/book-13.jpg` | 6,980 |
| `application/source/public/covers/book-14.jpg` | 12,135 |
| `application/source/public/covers/book-15.jpg` | 10,794 |
| `application/source/public/covers/book-16.jpg` | 10,794 |
| `application/source/public/covers/book-17.jpg` | 10,575 |
| `application/source/public/covers/book-18.jpg` | 13,610 |
| `application/source/public/covers/book-19.jpg` | 10,794 |
| `application/source/public/covers/book-20.jpg` | 6,584 |
| `application/source/public/covers/book-21.jpg` | 5,891 |
| `application/source/public/covers/book-22.jpg` | 14,329 |
| `application/source/public/covers/book-23.jpg` | 10,794 |
| `application/source/public/covers/book-24.jpg` | 10,606 |
| `application/source/public/covers/book-25.jpg` | 6,734 |
| `application/source/public/covers/book-26.jpg` | 9,960 |
| `application/source/public/covers/book-27.jpg` | 8,717 |
| `application/source/public/covers/book-28.jpg` | 7,785 |
| `application/source/public/covers/book-29.jpg` | 9,955 |
| `application/source/public/covers/book-30.jpg` | 8,545 |
| `application/source/public/covers/book-31.jpg` | 8,916 |
| `application/source/public/covers/book-32.jpg` | 6,091 |
| `application/source/public/covers/book-33.jpg` | 16,369 |
| `application/source/public/covers/book-34.jpg` | 10,794 |
| `application/source/public/covers/book-35.jpg` | 9,697 |
| `application/source/public/covers/book-36.jpg` | 12,347 |
| `application/source/public/covers/book-37.jpg` | 6,586 |
| `application/source/public/covers/book-38.jpg` | 11,641 |
| `application/source/public/covers/book-39.jpg` | 11,399 |
| `application/source/public/covers/book-40.jpg` | 9,203 |
| `application/source/public/covers/book-41.jpg` | 7,762 |
| `application/source/public/covers/book-42.jpg` | 7,019 |
| `application/source/public/covers/book-43.jpg` | 13,679 |
| `application/source/public/covers/book-44.jpg` | 12,013 |
| `application/source/public/covers/book-45.jpg` | 9,747 |
| `application/source/public/covers/book-46.jpg` | 10,794 |
| `application/source/public/covers/book-47.jpg` | 8,224 |
| `application/source/public/covers/book-48.jpg` | 13,019 |
| `application/source/public/covers/book-49.jpg` | 12,240 |
| `application/source/public/covers/book-50.jpg` | 10,742 |
| `application/source/public/covers/book-51.jpg` | 7,591 |
| `application/source/public/covers/book-52.jpg` | 15,208 |
| `application/source/public/covers/book-53.jpg` | 11,292 |
| `application/source/public/covers/book-54.jpg` | 16,309 |
| `application/source/public/covers/book-55.jpg` | 16,536 |
| `application/source/public/covers/book-56.jpg` | 6,406 |
| `application/source/public/covers/book-57.jpg` | 19,360 |
| `application/source/public/covers/book-58.jpg` | 6,962 |
| `application/source/public/covers/book-59.jpg` | 13,884 |
| `application/source/public/covers/book-60.jpg` | 8,827 |
| `application/source/public/covers/book-61.jpg` | 10,194 |
| `application/source/public/covers/book-62.jpg` | 7,852 |
| `application/source/public/covers/book-63.jpg` | 8,854 |
| `application/source/public/covers/book-64.jpg` | 10,287 |
| `application/source/public/covers/book-65.jpg` | 7,993 |
| `application/source/public/covers/book-66.jpg` | 13,057 |
| `application/source/public/covers/book-67.svg` | 1,996 |
| `application/source/public/covers/book-68.jpg` | 11,309 |
| `application/source/public/covers/book-69.jpg` | 12,447 |
| `application/source/public/covers/book-70.jpg` | 14,145 |
| `application/source/public/covers/book-71.jpg` | 8,936 |
| `application/source/public/covers/book-72.jpg` | 8,988 |
| `application/source/public/covers/book-73.jpg` | 10,116 |
| `application/source/public/covers/book-74.jpg` | 6,689 |
| `application/source/public/covers/book-75.jpg` | 9,475 |
| `application/source/public/covers/book-76.jpg` | 7,117 |
| `application/source/public/covers/book-77.jpg` | 8,555 |
| `application/source/public/covers/book-78.jpg` | 11,808 |
| `application/source/public/covers/book-79.jpg` | 12,942 |
| `application/source/public/covers/book-80.jpg` | 10,371 |
| `application/source/public/css/style.css` | 17,207 |
| `application/source/public/index.html` | 1,145 |
| `application/source/public/js/api.js` | 6,549 |
| `application/source/public/js/config.js` | 2,953 |
| `application/source/public/js/covers-manifest.js` | 3,023 |
| `application/source/public/js/data.js` | 111,519 |
| `application/source/public/js/lib/code.js` | 676 |
| `application/source/public/js/lib/gate.js` | 3,271 |
| `application/source/public/js/lib/hover.js` | 671 |
| `application/source/public/js/lib/predictor.js` | 2,929 |
| `application/source/public/js/lib/queue.js` | 5,429 |
| `application/source/public/js/lib/tasks.js` | 8,066 |
| `application/source/public/js/lib/wheel.js` | 2,858 |
| `application/source/public/js/logger.js` | 17,350 |
| `application/source/public/js/main.js` | 60,339 |
| `application/source/public/js/sink.js` | 6,860 |
| `application/source/public/js/store.js` | 988 |
| `application/source/tests/e2e.mjs` | 28,650 |
| `application/source/tests/unit.test.js` | 85,813 |
| `application/source/tools/audit_sessions.js` | 4,373 |
| `application/source/tools/eval_rule_baseline.js` | 4,175 |
| `application/source/tools/export.js` | 6,022 |
| `application/source/tools/export_profile_rules.js` | 1,730 |
| `application/source/tools/fetch_covers.js` | 12,710 |
| `application/source/tools/lib.js` | 45,026 |
| `application/source/tools/serve.js` | 22,791 |
| `CITATION.cff` | 932 |
| `CITATION_AND_REFERENCES.md` | 4,760 |
| `data/data_dictionary.md` | 4,729 |
| `data/README.md` | 3,021 |
| `DATA_PUBLICATION_AND_PRIVACY_REPORT.md` | 5,553 |
| `docs/ai_usage.md` | 2,384 |
| `docs/architecture.md` | 4,167 |
| `docs/implementation_boundaries.md` | 2,226 |
| `docs/known_limitations.md` | 3,602 |
| `docs/methodology.md` | 5,069 |
| `docs/reproducibility.md` | 4,293 |
| `experiments/baseline/nested_device_breakdown.csv` | 4,176 |
| `experiments/baseline/nested_feature_importance_clean.csv` | 5,731 |
| `experiments/baseline/nested_lopo_comparison.csv` | 1,693 |
| `experiments/baseline/nested_objective_w_sensitivity.csv` | 2,784 |
| `experiments/baseline/nested_per_function_recall.csv` | 442 |
| `experiments/baseline/nested_platform_profiles.csv` | 4,029 |
| `experiments/baseline/nested_probability_quality.csv` | 216 |
| `experiments/baseline/nested_rtt_sensitivity.csv` | 2,699 |
| `experiments/baseline/nested_wilcoxon_two_sided.csv` | 1,124 |
| `experiments/baseline/oof_v1_2_03a_global_oof_metrics.csv` | 1,842 |
| `experiments/baseline/oof_v1_2_03b_per_class_oof_metrics.csv` | 1,629 |
| `experiments/baseline/oof_v1_2_04a_reliability_top_label_bins.csv` | 1,623 |
| `experiments/baseline/oof_v1_2_04b_reliability_ovr_class_bins.csv` | 15,954 |
| `experiments/baseline/oof_v1_2_05_threshold_diagnostic.csv` | 4,842 |
| `experiments/baseline/v2_1_06_strict_5s_vs_90s_accepted.csv` | 1,700 |
| `experiments/baseline/v2_1_07_slot_suppression_audit.csv` | 1,882 |
| `experiments/baseline/v2_1_08_memory_accounting.csv` | 2,081 |
| `experiments/dom_hover/aggregate_comparison.csv` | 1,541 |
| `experiments/dom_hover/statistical_comparisons.csv` | 7,033 |
| `experiments/dom_hover/validation_checks.json` | 736 |
| `experiments/feature_ablation/decomposition_aggregate_metrics.csv` | 13,087 |
| `experiments/feature_ablation/decomposition_parity_check.json` | 506 |
| `experiments/feature_ablation/decomposition_statistical_comparisons_rf_only.csv` | 16,850 |
| `experiments/feature_ablation/decomposition_statistical_comparisons_selected_ml.csv` | 16,980 |
| `experiments/feature_ablation/decomposition_validation_checks.json` | 488 |
| `experiments/feature_ablation/macro_aggregate_metrics.csv` | 8,340 |
| `experiments/feature_ablation/macro_control_gate_check.csv` | 682 |
| `experiments/feature_ablation/macro_statistical_comparisons.csv` | 15,040 |
| `experiments/feature_ablation/macro_statistical_comparisons_rf_only.csv` | 15,504 |
| `experiments/feature_ablation/mechanism_feature_entanglement_stats.json` | 1,292 |
| `experiments/feature_ablation/mechanism_lead_time_analysis.csv` | 37,586 |
| `experiments/feature_ablation/mechanism_lead_time_rf_vs_dom_transitions.csv` | 4,251 |
| `experiments/feature_ablation/mechanism_per_function_results.csv` | 93,937 |
| `experiments/feature_ablation/mechanism_validation_checks.json` | 652 |
| `experiments/keep_alive/aggregate_fixed_218.csv` | 10,220 |
| `experiments/keep_alive/aggregate_full_replay.csv` | 10,371 |
| `experiments/keep_alive/no_prewarm_reference.csv` | 234 |
| `experiments/keep_alive/parity_90s_check.csv` | 1,980 |
| `experiments/keep_alive/statistical_comparisons_between_methods.csv` | 78,178 |
| `experiments/keep_alive/statistical_comparisons_within_method.csv` | 38,760 |
| `experiments/keep_alive/validation_checks.json` | 1,064 |
| `experiments/README.md` | 5,184 |
| `experiments/results/consolidated_key_metrics.csv` | 10,933 |
| `GITHUB_PUBLISHING_INSTRUCTIONS.md` | 1,897 |
| `LICENSE_STATUS.md` | 2,116 |
| `ml/configs/ablation_feature_groups.csv` | 5,186 |
| `ml/configs/ablation_feature_groups.json` | 17,145 |
| `ml/configs/dom_hover_config.json` | 1,755 |
| `ml/configs/feature_decomposition_config.json` | 2,969 |
| `ml/configs/feature_decomposition_subset_definitions.csv` | 2,600 |
| `ml/configs/feature_decomposition_subset_definitions.json` | 3,258 |
| `ml/configs/feature_entanglement_stats.json` | 1,292 |
| `ml/configs/keep_alive_config.json` | 1,966 |
| `ml/README.md` | 7,107 |
| `ml/scripts/ablation/run_ablation_sk161.py` | 86,031 |
| `ml/scripts/audit/diagnose_oof_logloss_v1.py` | 22,605 |
| `ml/scripts/audit/posthoc_oof_probability_audit_v1_2.py` | 83,720 |
| `ml/scripts/audit/posthoc_reconstruct_v2_1.py` | 105,254 |
| `ml/scripts/dom_hover_only/dom_hover_baseline.py` | 11,988 |
| `ml/scripts/dom_hover_only/run_dom_hover_lopo.py` | 36,481 |
| `ml/scripts/feature_decomposition/run_feature_decomposition.py` | 45,018 |
| `ml/scripts/feature_mechanism_analysis/run_feature_mechanism_analysis.py` | 37,631 |
| `ml/scripts/keep_alive_sensitivity/export_rule_ka.mjs` | 1,643 |
| `ml/scripts/keep_alive_sensitivity/run_keep_alive_sensitivity.py` | 43,089 |
| `ml/source/ml/__init__.py` | 46 |
| `ml/source/ml/baselines.py` | 4,344 |
| `ml/source/ml/config.py` | 1,319 |
| `ml/source/ml/features.py` | 8,620 |
| `ml/source/ml/simulator.py` | 11,072 |
| `ml/source/ml/train_eval.py` | 2,252 |
| `paper/figures/fig1_pareto_tradeoff.png` | 259,227 |
| `paper/figures/fig2_p95_latency_comparison.png` | 244,878 |
| `paper/figures/fig3_device_comparison.png` | 147,746 |
| `paper/figures/fig4_feature_importance.png` | 178,387 |
| `paper/figures/fig5_rtt_sensitivity.png` | 168,051 |
| `paper/final_paper.pdf` | 1,391,356 |
| `paper/main.tex` | 137,407 |
| `paper/README.md` | 3,305 |
| `paper/references.bib` | 6,071 |
| `presentation/AI2_Research_Presentation.pdf` | 1,439,950 |
| `presentation/AI2_Research_Presentation.pptx` | 1,143,303 |
| `presentation/README.md` | 938 |
| `proposal/build_proposal_pdf.ps1` | 2,048 |
| `proposal/project_proposal.html` | 83,290 |
| `proposal/project_proposal.pdf` | 648,211 |
| `proposal/README.md` | 1,762 |
| `README.md` | 15,252 |
| `requirements.txt` | 179 |
| `scripts/README.md` | 1,724 |
