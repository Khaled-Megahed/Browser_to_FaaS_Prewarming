# License Status

**Current Status:** **No open-source reuse license has been selected yet (Pending Author Approval).**

## 1. Repository Copyright and Pending License Decision

- **Author:** Khaled Mohamed Taha, Department of Computer Science, Mansoura University, Egypt.
- **Status:** Until the author explicitly selects and commits an open-source license (such as MIT, Apache-2.0, or CC-BY-4.0 for documentation/artifacts), all rights remain reserved by the author for academic review and evaluation purposes.
- **Public Release Note:** Before switching this repository from private to public visibility, the author must decide on the appropriate software and documentation license(s) and confirm institutional/course submission requirements for the AI-2 Projects 2026 program.

## 2. Third-Party Dependencies and Notices

This repository does not redistribute third-party dependency source code (`node_modules/` and Python virtual environments are excluded). External dependencies are referenced only by manifest (`package.json`, `package-lock.json`, `requirements.txt`) or LaTeX class imports (`paper/main.tex`) under their respective owners' licenses:

- **Python scientific stack** (`requirements.txt`): `scikit-learn`, `numpy`, `pandas`, `scipy`, `joblib`, `cloudpickle`, `threadpoolctl`, `python-dateutil`, `pytz`, `tzdata`.
- **Node.js application manifests** (`application/source/package.json`): `firebase-admin` (runtime dependency for optional Firebase workflows; local server and unit tests use built-in `node:*` modules only), `puppeteer-core` (devDependency for optional browser E2E testing).
- **LaTeX template** (`paper/main.tex`): `IEEEtran` conference document class and standard packages (`cite`, `amsmath`, `amssymb`, `graphicx`, `booktabs`, `tikz`, `url`, `hyperref`).
- **Bookstore sample catalog assets** (`application/source/public/covers/` and `public/js/data.js`): Sample catalog images and metadata used solely within the experimental *Al-Warraq* testbed.

No third-party copyright notices have been removed, and no ownership is claimed over third-party tools, libraries, or frameworks.
