# AI Assistance Disclosure

> **[PENDING AUTHOR REVIEW BEFORE PUBLICATION]:** This disclosure summarizes AI-assisted engineering, editing, and verification tasks observed during preparation of the research package and repository. The author (Khaled Mohamed Taha) must review, edit, and approve this text prior to any public release or AI-2 form submission.

## Scope of Human Research Ownership

- **Research Conception, Study Design, and Final Scientific Decisions:** Formulated and approved by the author (Khaled Mohamed Taha), including the research questions (RQ1–RQ4), Shadow Mode study design, 22-participant data collection, selection of the authoritative 15-reference corpus, and final approval of all claims, tables, and submission boundaries.
- **No Autonomous Research Claims:** AI tools did not independently conduct the research, recruit participants, collect human telemetry, or make final scientific decisions.

## Areas of AI Assistance

1. **Literature Exploration & Reference Verification:**
   - Assisted in organizing bibliographic metadata, verifying DOIs/venues against the author's local 15-paper corpus, and auditing `main.tex` / `references.bib` to enforce strict alignment with the original 15 references (`[1]`–`[15]`).
2. **Coding, Refactoring & Debugging:**
   - Assisted in writing, refactoring, and debugging offline Python evaluation, ablation, keep-alive sensitivity, and post-hoc verification scripts (`ml/scripts/`), as well as unit/integration verification around the bookstore exporter and rule-parity checks.
3. **Experimental Audits & Statistical Verification:**
   - Assisted in running independent verification scripts (boundary-clean temporal filtering, out-of-fold probability calibration audits, strict 5 s vs. 90 s horizon separation, and independent two-sided paired Wilcoxon / bootstrap recomputations).
4. **Manuscript Editing & LaTeX Hygiene:**
   - Assisted in polishing prose, checking table/text numerical parity, tightening claims to match empirical evidence and implementation boundaries, and fixing LaTeX cross-reference/formatting issues.
5. **Presentation & Repository Preparation:**
   - Assisted in assembling the editable OpenXML presentation deck (`AI2_Research_Presentation.pptx`), curating this repository, sanitizing local machine paths, running privacy/security scans, and documenting reproducibility instructions.
