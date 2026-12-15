# Research Paper

## Title

**Browser-Side Interaction and Context Signals for Proactive FaaS Prewarming: A Trace-Driven Evaluation**

## Author

Khaled Mohamed Taha  
Department of Computer Science, Mansoura University, Egypt

## Abstract Summary

Cold-start latency degrades interactive Function-as-a-Service (FaaS) web applications, yet reviewed server-side and coarse client prewarming policies leave intra-page user behavior unobserved until an HTTP request arrives. Using Shadow Mode browser telemetry collected from 22 participants on an eight-function bookstore web application (81,228 raw samples, 74,226 boundary-clean eligible samples, 99 viewport-normalized features, 691 deduplicated requests), this study evaluates 9-class next-function prediction within a strict 5,000 ms horizon under 22-fold Nested Leave-One-Participant-Out (LOPO) cross-validation and an offline trace-driven serverless simulator (`1800–2500 ms` configured cold starts, `256 MB` uniform tier, `maxWarm = 2`, `15–90 s` keep-alive). Random Forest is selected unanimously in 22/22 outer folds, achieving 82.6% operational recall, 81.8% precision, 1463.8 ms mean simulated latency saved, and 1915.0 ms p95 latency at 90 s keep-alive, while keep-alive tightening (90 s → 15 s) and 242 outer ablation folds separate short-horizon prediction from multi-second warm-pool retention and isolate the complementary roles of static DOM proximity, hover dwell, and application context.

## Directory Contents

| File | Description |
|---|---|
| [final_paper.pdf](final_paper.pdf) | Authoritative 19-page Overleaf-compiled PDF containing strictly references `[1]`–`[15]` |
| [main.tex](main.tex) | Authoritative IEEEtran LaTeX manuscript source (848 lines) |
| [references.bib](references.bib) | Authoritative BibTeX database containing strictly the 15 original references |
| [figures/](figures/) | All 5 manuscript PNG figures (`fig1_pareto_tradeoff.png` through `fig5_rtt_sensitivity.png`) |

## Bibliography Policy

This manuscript uses **strictly the original 15 references** (`[1]`–`[15]`) matching the project proposal (`../proposal/project_proposal.pdf`). All 15 BibTeX entries in `references.bib` are cited in `main.tex` with zero uncited or undefined keys.

## Compilation Instructions

### Local `pdflatex` + `bibtex` (TeX Live / MiKTeX)

```bash
cd paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

### Overleaf

1. Upload `main.tex`, `references.bib`, and the `figures/` directory preserving relative structure (`main.tex` uses `\graphicspath{{./}{figures/}}`).
2. Set the compiler to `pdfLaTeX` (TeX Live 2023+ / IEEEtran).
3. Clear cached intermediate files if re-compiling after bibliography updates, then compile.

### Compilation Notes

- The submitted Overleaf build (`final_paper.pdf`) compiled cleanly to **19 pages** (`18` body pages + `1` References page) with **zero Overfull warnings** and only benign `Underfull` box warnings, which are normal in two-column IEEEtran layouts and do not indicate compilation failure.
- Note: A local TeX compiler (`pdflatex` / `tectonic`) was not installed on the authoring Windows machine, so `final_paper.pdf` was compiled via Overleaf and verified page-by-page.
