"""Rewrite the README's champion block from serving_model/registry_history.json.

    python training/readme_registry.py

The monthly retrain workflow runs this after every decision, so the README states the
champion and the last comparison as they are, not as they were when written by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "serving_model" / "registry_history.json"
README = ROOT / "README.md"
START, END = "<!-- REGISTRY:START -->", "<!-- REGISTRY:END -->"
MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


def month_name(month: str) -> str:
    year, m = month.split("-")
    return f"{MONTHS[int(m) - 1]} {year}"


def render(history: list[dict]) -> str:
    champion = next(r for r in history if r["is_champion"])
    decisions = [r for r in history if "decided_at" in r]
    lines = ["| | |", "|---|---|"]
    trained = (
        f", trained on {month_name(champion['trained_on'])}" if "trained_on" in champion else ""
    )
    lines.append(f"| Champion | `nyc_tip_classifier` v{champion['version']} (XGBoost){trained} |")
    if decisions:
        last = decisions[-1]
        low, high = last["gain_ci"]
        outcome = "promoted" if last["promoted"] else "not promoted, the champion stays"
        lines.append(
            f"| Last monthly decision ({last['decided_at']}) | Challenger v{last['version']} "
            f"(trained on {month_name(last['trained_on'])}): "
            f"AUC **{last['eval_auc']:.3f}** against "
            f"{last['champion_eval_auc']:.3f} for v{last['champion_version']} on the same "
            f"{last['eval_rows']:,} {month_name(last['evaluated_on'])} trips; gain interval "
            f"[{low:+.3f}, {high:+.3f}], {outcome} |"
        )
    return "\n".join(lines)


def update(readme: str, block: str) -> str:
    head, rest = readme.split(START, 1)
    _, tail = rest.split(END, 1)
    return f"{head}{START}\n{block}\n{END}{tail}"


def main() -> None:
    history = json.loads(HISTORY.read_text())
    README.write_text(update(README.read_text(), render(history)))


if __name__ == "__main__":
    main()
