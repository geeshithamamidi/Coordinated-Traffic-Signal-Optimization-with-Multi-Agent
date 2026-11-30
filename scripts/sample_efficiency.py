#!/usr/bin/env python3
"""Sample-efficiency table and figure: episodes needed to match Max-Pressure.

    python scripts/sample_efficiency.py
    python scripts/sample_efficiency.py --scenario single grid4x4

For each learned method and scenario, reads per-seed training curves under
``results/raw/train_curves/`` and Max-Pressure's mean test waiting time from
``results/raw/<scenario>/default/max_pressure.csv``. Per seed, finds the first
episode where the trailing 5-episode rolling mean waiting time is <= the
Max-Pressure target (or records ``not reached``). Writes
``results/tables/sample_efficiency.tex`` and
``results/figures/sample_efficiency.png``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ablation_table import variant_alphas  # noqa: E402
from scripts.plot_train_curves import (  # noqa: E402
    CURVE_COLUMNS,
    SEED_NAME,
    curve_pattern,
    max_pressure_mean,
)
from src.agents.coordinated_ppo import ABLATIONS, FROZEN_PATH  # noqa: E402
from src.evaluation.plot_style import color_for, label_for  # noqa: E402
from src.evaluation.stats import ci95  # noqa: E402

RAW_DIR = REPO_ROOT / "results" / "raw"
CURVES_DIR = RAW_DIR / "train_curves"
TABLES_DIR = REPO_ROOT / "results" / "tables"
FIGURES_DIR = REPO_ROOT / "results" / "figures"

DEFAULT_SCENARIOS = ("single", "grid4x4")
DEFAULT_METHODS = ("ql", "dqn", "ippo", "shared_ppo", "coordinated_ppo")
DEFAULT_WINDOW = 5


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute episodes to match Max-Pressure waiting time across learned methods."
    )
    parser.add_argument("--scenario", nargs="+", default=list(DEFAULT_SCENARIOS))
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW, help="Trailing rolling mean window.")
    parser.add_argument("--curves-dir", type=Path, default=CURVES_DIR)
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--frozen", type=Path, default=FROZEN_PATH)
    parser.add_argument("--table", type=Path, default=TABLES_DIR / "sample_efficiency.tex")
    parser.add_argument("--figure", type=Path, default=FIGURES_DIR / "sample_efficiency.png")
    args = parser.parse_args(argv)
    if args.window < 1:
        raise ValueError(f"--window must be at least 1, got {args.window}.")
    return args


def find_curve_files(
    curves_dir: Path,
    method: str,
    scenario: str,
    alphas: dict[str, float | None] | None = None,
) -> list[Path]:
    """Return sorted per-seed training curve CSVs for ``method`` and ``scenario``."""
    patterns: list[str] = []
    if method in ABLATIONS:
        pattern, _alpha = curve_pattern(method, scenario, alphas)
        if pattern is not None:
            patterns.append(pattern)
    patterns.append(f"{method}_{scenario}_seed*.csv")

    for pattern in dict.fromkeys(patterns):
        paths = [path for path in sorted(curves_dir.glob(pattern)) if SEED_NAME.search(path.name)]
        if paths:
            return paths
    return []


def first_episode_to_target(
    episodes: Sequence[float | int],
    waiting: Sequence[float],
    target: float,
    window: int = DEFAULT_WINDOW,
) -> int | None:
    """First episode where the trailing ``window``-episode rolling mean <= ``target``."""
    ep = np.asarray(episodes, dtype=float)
    wt = np.asarray(waiting, dtype=float)
    if ep.size == 0 or wt.size == 0:
        return None
    order = np.argsort(ep)
    ep = ep[order]
    wt = wt[order]
    rolling = pd.Series(wt).rolling(window=window, min_periods=1).mean().to_numpy()
    hits = np.flatnonzero(np.isfinite(rolling) & (rolling <= target))
    if hits.size == 0:
        return None
    return int(round(float(ep[hits[0]])))


def evaluate_method_curves(
    paths: list[Path],
    target: float,
    window: int = DEFAULT_WINDOW,
) -> dict[str, Any]:
    """Compute per-seed episodes-to-target and summary statistics for one method."""
    per_seed: dict[int, int | None] = {}
    max_ep = 0
    for path in paths:
        frame = pd.read_csv(path)
        if not set(CURVE_COLUMNS) <= set(frame.columns) or frame.empty:
            continue
        seed = int(SEED_NAME.search(path.name).group("seed"))
        max_ep = max(max_ep, int(frame["episode"].max()))
        per_seed[seed] = first_episode_to_target(
            frame["episode"].to_numpy(),
            frame["mean_system_waiting_time"].to_numpy(dtype=float),
            target,
            window=window,
        )

    reached = [ep for ep in per_seed.values() if ep is not None]
    n_seeds = len(per_seed)
    n_reached = len(reached)
    mean_ep = float(np.mean(reached)) if reached else float("nan")
    ci = ci95(reached) if n_reached >= 2 else float("nan")
    return {
        "n_seeds": n_seeds,
        "n_reached": n_reached,
        "mean_episode": mean_ep,
        "ci95": ci,
        "max_episode": max_ep,
        "per_seed": per_seed,
    }


def collect_results(
    scenarios: Sequence[str],
    methods: Sequence[str],
    curves_dir: Path,
    raw_dir: Path,
    window: int = DEFAULT_WINDOW,
    frozen_path: Path = FROZEN_PATH,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Collect sample-efficiency stats across ``scenarios`` and ``methods``."""
    alphas = variant_alphas(frozen_path) if any(m in ABLATIONS for m in methods) else None
    targets: dict[str, float] = {}
    rows: list[dict[str, Any]] = []

    for scenario in scenarios:
        mp_path = raw_dir / scenario / "default" / "max_pressure.csv"
        target = max_pressure_mean(mp_path)
        if target is None:
            print(f"[{scenario}] missing Max-Pressure target ({_display(mp_path)}); skipping scenario")
            continue
        targets[scenario] = target

        for method in methods:
            paths = find_curve_files(curves_dir, method, scenario, alphas)
            if not paths:
                print(f"[{scenario}] missing {method} training curves in {_display(curves_dir)}")
                continue
            stats = evaluate_method_curves(paths, target, window=window)
            if stats["n_seeds"] == 0:
                continue
            rows.append(
                {
                    "scenario": scenario,
                    "method": method,
                    "target": target,
                    "n_seeds": stats["n_seeds"],
                    "n_reached": stats["n_reached"],
                    "mean_episode": stats["mean_episode"],
                    "ci95": stats["ci95"],
                    "max_episode": stats["max_episode"],
                }
            )

    columns = [
        "scenario",
        "method",
        "target",
        "n_seeds",
        "n_reached",
        "mean_episode",
        "ci95",
        "max_episode",
    ]
    return (pd.DataFrame(rows, columns=columns), targets)


def _format_cell(row: pd.Series) -> str:
    n_reached = int(row["n_reached"])
    n_seeds = int(row["n_seeds"])
    if n_reached == 0:
        return f"Not reached (0/{n_seeds})"
    mean = float(row["mean_episode"])
    ci = float(row["ci95"])
    base = f"{mean:.1f}" if np.isnan(ci) else f"{mean:.1f} $\\pm$ {ci:.1f}"
    if n_reached < n_seeds:
        return f"{base} ({n_reached}/{n_seeds})"
    return base


def build_latex_table(
    df: pd.DataFrame,
    scenarios: Sequence[str],
    methods: Sequence[str],
    window: int = DEFAULT_WINDOW,
) -> str | None:
    """Booktabs LaTeX table of episodes to match Max-Pressure per scenario."""
    if df.empty:
        return None
    present_scenarios = [s for s in scenarios if s in set(df["scenario"])]
    present_methods = [m for m in methods if m in set(df["method"])]
    if not present_scenarios or not present_methods:
        return None

    best_by_scenario: dict[str, str | None] = {}
    for scenario in present_scenarios:
        sub = df[(df["scenario"] == scenario) & (df["n_reached"] > 0)]
        if sub.empty:
            best_by_scenario[scenario] = None
            continue
        full = sub[sub["n_reached"] == sub["n_seeds"]]
        pool = full if not full.empty else sub
        best_row = pool.loc[pool["mean_episode"].idxmin()]
        best_by_scenario[scenario] = str(best_row["method"])

    header = " & ".join(["Method", *[s.replace("_", "\\_") for s in present_scenarios]])
    caption = (
        f"Sample efficiency: first training episode where the trailing {window}-episode "
        "rolling mean waiting time reaches or improves on Max-Pressure's mean test waiting time "
        "(mean $\\pm$ 95\\% CI over seeds that reached the target). Best per column in bold."
    )
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        "\\label{tab:sample_efficiency}",
        "\\resizebox{\\columnwidth}{!}{%",
        f"\\begin{{tabular}}{{l{'c' * len(present_scenarios)}}}",
        "\\toprule",
        header + " \\\\",
        "\\midrule",
    ]
    for method in present_methods:
        cells = [label_for(method)]
        for scenario in present_scenarios:
            sub = df[(df["scenario"] == scenario) & (df["method"] == method)]
            if sub.empty:
                cells.append("--")
                continue
            text = _format_cell(sub.iloc[0])
            if best_by_scenario.get(scenario) == method:
                text = f"\\textbf{{{text}}}"
            cells.append(text)
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def plot_sample_efficiency(
    df: pd.DataFrame,
    scenarios: Sequence[str],
    methods: Sequence[str],
    targets: dict[str, float],
    out: Path,
    window: int = DEFAULT_WINDOW,
) -> bool:
    """Bar chart of episodes to reach Max-Pressure per scenario."""
    if df.empty:
        return False
    present_scenarios = [s for s in scenarios if s in set(df["scenario"])]
    if not present_scenarios:
        return False

    fig, axes = plt.subplots(
        1,
        len(present_scenarios),
        figsize=(4.8 * len(present_scenarios), 3.8),
        squeeze=False,
    )
    for ax, scenario in zip(axes[0], present_scenarios):
        sub = df[df["scenario"] == scenario]
        order = [m for m in methods if m in set(sub["method"])]
        xs = np.arange(len(order))
        heights = []
        yerrs = []
        colors = []
        labels = []
        annotations: list[tuple[int, str]] = []

        for idx, method in enumerate(order):
            row = sub[sub["method"] == method].iloc[0]
            n_reached = int(row["n_reached"])
            n_seeds = int(row["n_seeds"])
            mean = float(row["mean_episode"])
            ci = float(row["ci95"])
            heights.append(0.0 if np.isnan(mean) else mean)
            yerrs.append(0.0 if np.isnan(ci) else ci)
            colors.append(color_for(method, idx))
            labels.append(label_for(method))
            if n_reached == 0:
                annotations.append((idx, "Not reached"))
            elif n_reached < n_seeds:
                annotations.append((idx, f"{n_reached}/{n_seeds}"))

        ax.bar(xs, heights, yerr=yerrs, capsize=3, color=colors)
        top = max((h + e for h, e in zip(heights, yerrs)), default=1.0)
        top = max(top, 1.0)
        for idx, note in annotations:
            y_pos = heights[idx] + yerrs[idx] + 0.04 * top
            ax.text(idx, y_pos, note, ha="center", va="bottom", fontsize=8)

        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.set_ylabel(f"Episodes to reach Max-Pressure ({window}-ep avg)")
        ax.set_ylim(0, top * 1.2)
        target = targets.get(scenario)
        title = f"{scenario} (target: {target:.2f} s)" if target is not None else scenario
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {_display(out)}")
    return True


def _display(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    df, targets = collect_results(
        args.scenario,
        args.methods,
        args.curves_dir,
        args.raw,
        window=args.window,
        frozen_path=args.frozen,
    )
    if df.empty:
        print("no sample-efficiency results computed; skipping table and figure.")
        return

    latex = build_latex_table(df, args.scenario, args.methods, window=args.window)
    if latex is not None:
        args.table.parent.mkdir(parents=True, exist_ok=True)
        args.table.write_text(latex, encoding="utf-8")
        print(f"wrote {_display(args.table)}")

    plot_sample_efficiency(df, args.scenario, args.methods, targets, args.figure, window=args.window)


if __name__ == "__main__":
    main()
