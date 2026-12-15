# GitHub Publishing Instructions

**Target Public Repository:** `https://github.com/Khaled-Megahed/Browser_to_FaaS_Prewarming`  
**Remote URL:** `https://github.com/Khaled-Megahed/Browser_to_FaaS_Prewarming.git`  
**Target Branch:** `main`

---

## 1. Publication Status

With explicit author authorization (`2026-12-15`), the curated 227-file aggregate-only research package (plus `SHA256_MANIFEST.json`) replaces the superseded remote upload on `origin main`, scrubbing the historical `notebooks/Untitled1.ipynb` file that contained participant-level outputs while preserving a local backup of the prior remote repository outside this Git tree.

---

## 2. Standard Synchronization & Push Workflow

When pushing updates from a local clone of `https://github.com/Khaled-Megahed/Browser_to_FaaS_Prewarming.git`:

```powershell
git checkout main
git pull origin main
git status
git push origin main
```

---

## 3. Author Governance Reminders

Even after publishing the curated repository for academic review, the following author governance items remain open for explicit decision:

1. **License Selection ([`LICENSE_STATUS.md`](LICENSE_STATUS.md)):** Currently All Rights Reserved / no open-source license selected. Choose and commit an explicit license (e.g., MIT or Apache-2.0 for code, CC-BY-4.0 for documentation) if open reuse is desired.
2. **AI Usage Disclosure ([`docs/ai_usage.md`](docs/ai_usage.md)):** Review, edit if needed, and approve the disclosure text (currently marked pending author review).
3. **Author Correspondence Email:** Confirm keeping the correspondence email inside [`paper/main.tex`](paper/main.tex) and [`paper/final_paper.pdf`](paper/final_paper.pdf).
4. **GitHub Repository Description:** Confirm the GitHub repository **About / Description** field matches: *Browser-Side Interaction and Context Signals for Proactive FaaS Prewarming: A Trace-Driven Evaluation*.
