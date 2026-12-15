# Research Proposal

**Repository:** https://github.com/Khaled-Megahed/Browser_to_FaaS_Prewarming

This directory contains the revised research proposal aligned with the finalized 15-reference paper, methodology, implementation boundaries, and offline trace-driven evaluation.

## Files

| File | Description |
|---|---|
| [project_proposal.html](project_proposal.html) | Maintainable editable HTML5/CSS3/inline-SVG proposal source |
| [project_proposal.pdf](project_proposal.pdf) | 14-page compiled proposal PDF generated from `project_proposal.html` |
| [build_proposal_pdf.ps1](build_proposal_pdf.ps1) | Local PowerShell script compiling `project_proposal.html` to `project_proposal.pdf` via headless Microsoft Edge/Chrome |

## Alignment and Scientific Accuracy

- **Title & Scope:** Matches [*Browser-Side Interaction and Context Signals for Proactive FaaS Prewarming: A Trace-Driven Evaluation*](../paper/main.tex), explicitly separating implemented Shadow Mode collection (`22` participants, `81,228` raw / `74,226` clean eligible samples, `691` requests, `99` features) and offline Python ML/simulation from unimplemented live in-browser inference and live Knative/OpenWhisk deployment (see [`../docs/implementation_boundaries.md`](../docs/implementation_boundaries.md)).
- **Bibliography:** Lists strictly the authoritative 15 references (`[1]`–`[15]`) in the exact citation order of [`../paper/final_paper.pdf`](../paper/final_paper.pdf) and [`../CITATION_AND_REFERENCES.md`](../CITATION_AND_REFERENCES.md).
- **Original Proposal Backup:** Preserved untouched outside this repository in the parent research package (`13_PROPOSAL/backup_original_proposal/project_proposal_original.pdf`) and documented in `13_PROPOSAL/PROPOSAL_REVISION_CHANGELOG.md`.
