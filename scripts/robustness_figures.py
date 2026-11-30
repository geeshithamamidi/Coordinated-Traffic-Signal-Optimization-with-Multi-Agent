#!/usr/bin/env python3
"""Robustness figures and LaTeX table for demand scaling, surge recovery, and regimes.

    python scripts/robustness_figures.py
    python scripts/robustness_figures.py --scenario grid4x4

Outputs (for scenario ``grid4x4``):
- ``results/figures/robust_scaling_grid4x4.png``: light/default/heavy mean waiting time (95% CI).
- ``results/figures/robust_surge_grid4x4.png``: system stopped vehicles over t=1000-2800 s
  on the surge test route (seed 10) with the surge window shaded.
- ``results/tables/robust_grid4x4.tex``: waiting time under default/heavy/surge/unbalanced,
  best per column in bold.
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

from scripts.run_experiment import _policy_factory  # noqa: E402
from scripts.run_robustness import env_kwargs_for, model_file_for  # noqa: E402
from src.envs.make_env import _DELTA_TIME, make_env  # noqa: E402
from src.evaluation.metrics import run_episode  # noqa: E402
from src.evaluation.plot_style import color_for, label_for  # noqa: E402
from src.evaluation.stats import summarize  # noqa: E402
from src.utils.config import load_config  # noqa: E402

RAW_DIR = REPO_ROOT / "results" / "raw"
CACHE_DIR = RAW_DIR / "heatmaps"
FIGURES_DIR = REPO_ROOT / "results" / "figures"
TABLES_DIR = REPO_ROOT / "results" / "tables"

SCALING_DEMANDS = ("light", "default", "heavy")
TABLE_DEMANDS = ("default", "heavy", "surge", "unbalanced")
SURGE_METHODS = ("fixed_time", "max_pressure", "shared_ppo", "coordinated_ppo")
DEFAULT_METHODS = (
    "fixed_time",
    "fixed_cycle",
    "max_pressure",
    "ql",
    "dqn",
    "ippo",
    "shared_ppo",
    "coordinated_ppo",
)
DEMAND_LABELS = {
    "light": "Light",
    "default": "Default",
    "heavy": "Heavy",
    "surge": "Surge",
    "unbalanced": "Unbalanced",
}
SURGE_WINDOW = (1200, 2100)
SURGE_PLOT_RANGE = (1000, 2800)
TRAIN_SEED = 0
TEST_SEED = 10
REQUIRED_EVAL_COLS = {"train_seed", "avg_waiting_time"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build robustness demand-scaling plot, surge-recovery plot, and LaTeX table."
    )
    parser.add_argument("--scenario", default="grid4x4")
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--figures", type=Path, default=FIGURES_DIR)
    parser.add_argument("--tables", type=Path, default=TABLES_DIR)
    parser.add_argument("--config", help="YAML merged over configs/base.yaml")
    return parser.parse_args(argv)


def load_demand_summaries(
    raw_dir: Path,
    scenario: str,
    demands: Sequence[str],
    methods: Sequence[str],
) -> pd.DataFrame:
    """Summarize ``avg_waiting_time`` from evaluation CSVs across ``demands``."""
    frames: list[pd.DataFrame] = []
    for demand in demands:
        for method in methods:
            path = raw_dir / scenario / demand / f"{method}.csv"
            if not path.is_file():
                continue
            frame = pd.read_csv(path)
            if not REQUIRED_EVAL_COLS <= set(frame.columns):
                continue
            frame = frame.copy()
            frame["method"] = method
            frame["scenario"] = scenario
            frame["demand"] = demand
            frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["method", "scenario", "demand", "metric", "mean", "std", "n", "ci95", "ci_unit"])
    combined = pd.concat(frames, ignore_index=True)
    return summarize(combined, "avg_waiting_time")


def plot_demand_scaling(
    summary: pd.DataFrame,
    scenario: str,
    methods: Sequence[str],
    out: Path,
) -> bool:
    """Plot light/default/heavy demand vs mean waiting time with 95% CI."""
    block = summary[summary["demand"].isin(SCALING_DEMANDS)]
    present = [method for method in methods if method in set(block["method"])]
    if not present:
        print(f"[{scenario}] no demand-scaling CSVs found for {SCALING_DEMANDS}; skipping {_display(out)}")
        return False

    x_positions = {demand: idx for idx, demand in enumerate(SCALING_DEMANDS)}
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for idx, method in enumerate(present):
        sub = block[block["method"] == method].set_index("demand")
        xs: list[int] = []
        means: list[float] = []
        cis: list[float] = []
        for demand in SCALING_DEMANDS:
            if demand not in sub.index:
                continue
            mean = float(sub.loc[demand, "mean"])
            if np.isnan(mean):
                continue
            ci = float(sub.loc[demand, "ci95"])
            xs.append(x_positions[demand])
            means.append(mean)
            cis.append(0.0 if np.isnan(ci) else ci)
        if not xs:
            continue
        ax.errorbar(
            xs,
            means,
            yerr=cis,
            marker="o",
            capsize=3,
            linewidth=1.8,
            color=color_for(method, idx),
            label=label_for(method),
        )

    ax.set_xticks(range(len(SCALING_DEMANDS)))
    ax.set_xticklabels([DEMAND_LABELS[d] for d in SCALING_DEMANDS])
    ax.set_xlabel("Demand level")
    ax.set_ylabel("Avg waiting time per vehicle (s)")
    ax.set_title(f"{scenario}: demand scaling (mean ± 95% CI)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {_display(out)}")
    return True


def build_robust_table(
    summary: pd.DataFrame,
    scenario: str,
    methods: Sequence[str],
) -> str | None:
    """Booktabs LaTeX table of waiting time across default/heavy/surge/unbalanced."""
    block = summary[summary["demand"].isin(TABLE_DEMANDS)]
    present = [method for method in methods if method in set(block["method"])]
    if not present:
        return None

    best_by_demand: dict[str, str | None] = {}
    for demand in TABLE_DEMANDS:
        sub = block[block["demand"] == demand].set_index("method")
        means = sub["mean"].dropna() if not sub.empty else pd.Series(dtype=float)
        best_by_demand[demand] = str(means.idxmin()) if not means.empty else None

    header = " & ".join(["Method", *[DEMAND_LABELS[d] for d in TABLE_DEMANDS]])
    caption = (
        f"Mean waiting time (s, mean $\\pm$ 95\\% CI) on {scenario} across demand regimes. "
        "Learned controllers are trained on default demand only. Best per column in bold."
    )
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{tab:robust_{scenario}}}",
        "\\resizebox{\\columnwidth}{!}{%",
        f"\\begin{{tabular}}{{l{'c' * len(TABLE_DEMANDS)}}}",
        "\\toprule",
        header + " \\\\",
        "\\midrule",
    ]

    for method in present:
        cells = [label_for(method)]
        for demand in TABLE_DEMANDS:
            sub = block[(block["method"] == method) & (block["demand"] == demand)]
            if sub.empty or np.isnan(float(sub["mean"].iloc[0])):
                cells.append("--")
                continue
            mean = float(sub["mean"].iloc[0])
            half = float(sub["ci95"].iloc[0])
            text = f"{mean:.2f}" if np.isnan(half) else f"{mean:.2f} $\\pm$ {half:.2f}"
            if best_by_demand.get(demand) == method:
                text = f"\\textbf{{{text}}}"
            cells.append(text)
        lines.append(" & ".join(cells) + " \\\\")

    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def surge_cache_path(
    cache_dir: Path,
    scenario: str,
    method: str,
    train_seed: int = TRAIN_SEED,
    test_seed: int = TEST_SEED,
) -> Path:
    return cache_dir / f"{scenario}_surge_{method}_train{train_seed}_test{test_seed}.csv"


def simulate_surge(
    scenario: str,
    method: str,
    config: dict[str, Any],
    train_seed: int = TRAIN_SEED,
    test_seed: int = TEST_SEED,
) -> pd.DataFrame:
    """Roll out one surge test episode and return per-step metrics."""
    policy = _policy_factory(method, scenario, config)(train_seed)
    env = make_env(
        scenario,
        demand="surge",
        split="test",
        seed=test_seed,
        additional_sumo_cmd="--no-step-log --no-warnings",
        **(env_kwargs_for(method) or {}),
    )
    steps = run_episode(env, policy, test_seed)["steps"].copy()
    if "time_s" not in steps.columns:
        steps.insert(0, "time_s", np.arange(len(steps)) * _DELTA_TIME)
    return steps


def load_surge_traces(
    scenario: str,
    cache_dir: Path,
    config: dict[str, Any],
    methods: Sequence[str] = SURGE_METHODS,
    *,
    simulate_fn=simulate_surge,
    model_path_fn=model_file_for,
    route_file: Path | None = None,
) -> list[tuple[str, pd.DataFrame]]:
    """Load cached surge traces or simulate them when route and models exist."""
    route = route_file if route_file is not None else REPO_ROOT / "scenarios" / scenario / "surge_test.rou.xml"
    traces: list[tuple[str, pd.DataFrame]] = []
    for method in methods:
        cache = surge_cache_path(cache_dir, scenario, method)
        if cache.is_file():
            steps = pd.read_csv(cache)
            if "time_s" not in steps.columns:
                steps.insert(0, "time_s", np.arange(len(steps)) * _DELTA_TIME)
            traces.append((method, steps))
            continue

        if not route.is_file():
            print(f"missing surge route {_display(route)}; skipping surge trace for {method}")
            continue

        try:
            model = model_path_fn(method, scenario, TRAIN_SEED, config, None)
        except FileNotFoundError as exc:
            print(f"skip surge {method}: {exc}")
            continue
        if model is not None and not model.is_file():
            print(f"skip surge {method}: missing model {_display(model)}")
            continue

        steps = simulate_fn(scenario, method, config, TRAIN_SEED, TEST_SEED)
        if "time_s" not in steps.columns:
            steps = steps.copy()
            steps.insert(0, "time_s", np.arange(len(steps)) * _DELTA_TIME)
        cache.parent.mkdir(parents=True, exist_ok=True)
        steps.to_csv(cache, index=False)
        print(f"wrote {_display(cache)}")
        traces.append((method, steps))
    return traces


def plot_surge_recovery(
    traces: list[tuple[str, pd.DataFrame]],
    scenario: str,
    out: Path,
) -> bool:
    """Plot system stopped vehicles over t=1000-2800 s with surge window shaded."""
    if not traces:
        print(f"[{scenario}] no surge traces available; skipping {_display(out)}")
        return False

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.axvspan(
        SURGE_WINDOW[0],
        SURGE_WINDOW[1],
        color="grey",
        alpha=0.18,
        label=f"Surge window ({SURGE_WINDOW[0]}–{SURGE_WINDOW[1]} s)",
    )
    for idx, (method, steps) in enumerate(traces):
        if "time_s" not in steps.columns or "system_total_stopped" not in steps.columns:
            continue
        window = steps[
            (steps["time_s"] >= SURGE_PLOT_RANGE[0]) & (steps["time_s"] <= SURGE_PLOT_RANGE[1])
        ]
        if window.empty:
            continue
        ax.plot(
            window["time_s"],
            window["system_total_stopped"],
            color=color_for(method, idx),
            label=label_for(method),
            linewidth=1.8,
        )

    ax.set_xlim(*SURGE_PLOT_RANGE)
    ax.set_xlabel("Simulation time (s)")
    ax.set_ylabel("System stopped vehicles")
    ax.set_title(f"{scenario}: surge recovery (test seed {TEST_SEED})")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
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
    config = load_config(args.config)
    all_demands = list(dict.fromkeys([*SCALING_DEMANDS, *TABLE_DEMANDS]))
    summary = load_demand_summaries(args.raw, args.scenario, all_demands, args.methods)

    scaling_out = args.figures / f"robust_scaling_{args.scenario}.png"
    plot_demand_scaling(summary, args.scenario, args.methods, scaling_out)

    table_out = args.tables / f"robust_{args.scenario}.tex"
    latex = build_robust_table(summary, args.scenario, args.methods)
    if latex is None:
        print(f"[{args.scenario}] no robustness table CSVs found; skipping {_display(table_out)}")
    else:
        table_out.parent.mkdir(parents=True, exist_ok=True)
        table_out.write_text(latex, encoding="utf-8")
        print(f"wrote {_display(table_out)}")

    surge_out = args.figures / f"robust_surge_{args.scenario}.png"
    traces = load_surge_traces(args.scenario, args.cache_dir, config, SURGE_METHODS)
    plot_surge_recovery(traces, args.scenario, surge_out)


if __name__ == "__main__":
    main()
