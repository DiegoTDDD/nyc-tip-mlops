# Spec: a dashboard a reader does not have to decode

## Problem
The live dashboard showed raw field names as table headers (`trained_on`, `champion_eval_auc`,
`gain_ci`, `drift_score`), emoji in the title and alerts, and no test opened it.

## Requirement
- Every table header is plain English in sentence case: Version, Trained on, AUC gain, 95% CI,
  Drift score, and so on; the AUC chart legend reads AUC and Floor.
- No emoji in the title, the browser tab or the alerts.
- `tests/test_dashboard.py` renders the dashboard with Streamlit's AppTest from the committed
  files and fails on an exception or on a header that is a raw field name.

## Tasks
- [x] T1 Rename headers and legend; drop the emoji
- [x] T2 Render test in CI
- [x] T3 Check the live app after the deploy
