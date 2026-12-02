#!/usr/bin/env python3
"""Aggregate only the independent learners (ql, dqn, ippo) on grid4x4.

Writes NEW files and never touches main_grid4x4.tex or bars_grid4x4.png:
    results/tables/independent_grid4x4.tex
    results/figures/bars_independent_grid4x4.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from aggregate_results import FIGURES, METRICS, TABLES, bar_chart, load_results  # noqa: E402
from src.evaluation.plot_style import label_for  # noqa: E402
from src.evaluation.stats import summarize, to_latex_table  # noqa: E402

SCENARIO = "grid4x4"
DEMAND = "default"
METHODS = ["ql", "dqn", "ippo"]


def main() -> None:
    df = load_results(SCENARIO, DEMAND)
    df = df[df["method"].isin(METHODS)]
    if df.empty:
        raise SystemExit("No ql, dqn or ippo results found in results/raw/grid4x4/default.")
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    summary = pd.concat([summarize(df, metric) for metric in METRICS], ignore_index=True)
    caption = (
        f"Independent learners on {SCENARIO} ({DEMAND} demand), mean $\\pm$ 95\\% CI over "
        "training seeds 0--2, evaluated on test seeds 10--14."
    )
    labelled = summary.assign(method=summary["method"].map(label_for))
    table = TABLES / "independent_grid4x4.tex"
    table.write_text(to_latex_table(labelled, METRICS, caption, "tab:independent_grid4x4"), encoding="utf-8")
    figure = FIGURES / "bars_independent_grid4x4.png"
    bar_chart(summary, SCENARIO, DEMAND, figure)
    wide = summary.pivot_table(index="method", columns="metric", values="mean")[METRICS]
    print(wide.round(2).to_string())
    print(f"wrote {table.relative_to(REPO_ROOT)} and {figure.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()