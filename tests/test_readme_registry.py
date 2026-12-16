import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

import readme_registry as rr  # noqa: E402

HISTORY = [
    {"version": 2, "is_champion": False},
    {
        "version": 3,
        "trained_on": "2026-08",
        "evaluated_on": "2026-09",
        "eval_auc": 0.6251,
        "champion_version": 2,
        "champion_eval_auc": 0.6153,
        "gain_ci": [0.0082, 0.0112],
        "eval_rows": 500000,
        "promoted": True,
        "decided_at": "2026-11-27",
        "is_champion": True,
    },
]


def test_render_names_the_champion_and_the_last_decision():
    out = rr.render(HISTORY)
    assert "v3 (XGBoost), trained on August 2026" in out
    assert "AUC **0.625** against 0.615 for v2" in out
    assert "500,000 September 2026 trips" in out
    assert "[+0.008, +0.011], promoted" in out


def test_a_rejected_challenger_keeps_the_champion():
    rejected = {
        **HISTORY[1],
        "version": 4,
        "promoted": False,
        "is_champion": False,
        "trained_on": "2026-09",
        "evaluated_on": "2026-10",
        "champion_version": 3,
        "gain_ci": [-0.002, 0.001],
        "decided_at": "2026-12-20",
    }
    out = rr.render([*HISTORY, rejected])
    assert "| Champion | `nyc_tip_classifier` v3" in out
    assert "Last monthly decision (2026-12-20) | Challenger v4" in out
    assert "not promoted, the champion stays" in out


def test_update_replaces_only_the_block():
    readme = f"top\n{rr.START}\nold\n{rr.END}\nbottom\n"
    assert rr.update(readme, "new") == f"top\n{rr.START}\nnew\n{rr.END}\nbottom\n"


def test_the_committed_readme_matches_the_committed_history():
    import json

    history = json.loads(rr.HISTORY.read_text())
    readme = rr.README.read_text()
    assert rr.update(readme, rr.render(history)) == readme
