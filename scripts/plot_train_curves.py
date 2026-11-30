#!/usr/bin/env python3
"""Mean training curves with a 95% t-interval across seeds.

    python scripts/plot_train_curves.py --scenario grid4x4 --method ql dqn ippo shared_ppo coordinated_ppo obs_only reward_only

Reads results/raw/train_curves/<method>_<scenario>_seed*.csv for standard
methods and coordinated_ppo_<scenario>_obs_<on|off>_alpha<tag>_seed*.csv for
coordinated_ppo, obs_only, and reward_only (using alphas from configs/frozen.yaml).
A method with no files is printed and skipped. Max-Pressure's test mean, when
results/raw/<scenario>/default/max_pressure.csv exists, is a dashed line.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ablation_table import variant_alphas  # noqa: E402
from src.agents.coordinated_ppo import ABLATIONS, FROZEN_PATH, alpha_tag  # noqa: E402
from src.evaluation.plot_style import color_for, label_for  # noqa: E402
from src.evaluation.stats import ci95  # noqa: E402

RAW = REPO_ROOT / "results" / "raw"
FIGURES = REPO_ROOT / "results" / "figures"
CURVE_COLUMNS = ("episode", "mean_system_waiting_time")
SEED_NAME = re.compile(r"_seed(?P<seed>\d+)\.csv$")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot mean training curves across seeds.")
    parser.add_argument("--method", nargs="+", required=True, help="One or more method names.")
    parser.add_argument("--scenario", required=True)
    parser.add_argument(
        "--out",
        type=Path,
        help="Figure path. Defaults to results/figures/curves_<scenario>.png.",
    )
    parser.add_argument("--smooth", type=int, default=5, help="Rolling window applied per seed. Default 5.")
    parser.add_argument("--curves-dir", type=Path, default=RAW / "train_curves")
    parser.add_argument("--raw", type=Path, default=RAW, help="Root of evaluate() CSVs.")
    parser.add_argument("--frozen", type=Path, default=FROZEN_PATH, help="Frozen alpha config for coordinated ablations.")
    args = parser.parse_args(argv)
    if args.smooth < 1:
        raise ValueError(f"--smooth must be at least 1, got {args.smooth}.")
    if args.out is None:
        args.out = FIGURES / f"curves_{args.scenario}.png"
    return args


def smooth_series(values: np.ndarray, window: int) -> np.ndarray:
    """Centered rolling mean. A window of 1 leaves the series unchanged."""
    if window <= 1 or values.size == 0:
        return np.asarray(values, dtype=float)
    return (
        pd.Series(np.asarray(values, dtype=float))
        .rolling(window, min_periods=1, center=True)
        .mean()
        .to_numpy()
    )


def curve_pattern(
    method: str,
    scenario: str,
    alphas: dict[str, float | None] | None = None,
) -> tuple[str | None, float | None]:
    """Return ``(glob_pattern, alpha)`` for ``method`` on ``scenario``."""
    if method not in ABLATIONS:
        return f"{method}_{scenario}_seed*.csv", None
    spec = ABLATIONS[method]
    obs = "on" if spec["neighbor_obs"] else "off"
    if spec["alpha_key"] is None:
        alpha: float | None = 0.0
    else:
        alpha = None if alphas is None else alphas.get(method)
    if alpha is None:
        print(f"missing frozen alpha for {method}; skipping")
        return None, None
    return f"coordinated_ppo_{scenario}_obs_{obs}_alpha{alpha_tag(alpha)}_seed*.csv", alpha


def _load_paths(paths: list[Path], window: int) -> pd.DataFrame | None:
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        missing = [column for column in CURVE_COLUMNS if column not in frame.columns]
        if missing:
            print(f"{_display(path)} is missing columns: {', '.join(missing)}")
            continue
        ordered = frame.sort_values("episode")
        frames.append(
            pd.DataFrame(
                {
                    "episode": ordered["episode"].to_numpy(),
                    "waiting": smooth_series(ordered["mean_system_waiting_time"].to_numpy(dtype=float), window),
                    "seed": int(SEED_NAME.search(path.name).group("seed")),
                }
            )
        )
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def load_method(
    curves_dir: Path,
    method: str,
    scenario: str,
    window: int,
    alphas: dict[str, float | None] | None = None,
) -> pd.DataFrame | None:
    """One row per episode and seed, after the per-seed rolling mean."""
    pattern, _alpha = curve_pattern(method, scenario, alphas)
    if pattern is None:
        return None
    paths = [path for path in sorted(curves_dir.glob(pattern)) if SEED_NAME.search(path.name)]
    if not paths:
        print(f"missing {method} curves matching {pattern} in {_display(curves_dir)}")
        return None
    return _load_paths(paths, window)


def combined_label(methods: list[str], alpha: float | None) -> str:
    """Readable legend label for one method or merged methods sharing the same files."""
    if len(methods) == 1:
        return label_for(methods[0])
    joined = " = ".join(label_for(method) for method in methods)
    if alpha is not None:
        return f"{joined} (alpha {alpha_tag(alpha)})"
    return joined


def summarize_curves(frame: pd.DataFrame) -> pd.DataFrame:
    """Mean and 95% t-interval half-width of the smoothed curves at each episode."""
    rows = []
    for episode, group in frame.groupby("episode"):
        values = group["waiting"].to_numpy(dtype=float)
        rows.append(
            {
                "episode": episode,
                "mean": float(np.mean(values)),
                "half": ci95(values),
                "n": int(values.size),
            }
        )
    return pd.DataFrame(rows).sort_values("episode")


def max_pressure_mean(path: Path) -> float | None:
    """Mean test ``avg_waiting_time`` for Max-Pressure. None when the file is absent."""
    if not path.is_file():
        print(f"missing {_display(path)}")
        return None
    frame = pd.read_csv(path)
    if "avg_waiting_time" not in frame.columns or frame.empty:
        print(f"{_display(path)} has no avg_waiting_time rows")
        return None
    if "train_seed" in frame.columns and frame["train_seed"].nunique() > 1:
        values = frame.groupby("train_seed")["avg_waiting_time"].mean()
    else:
        values = frame["avg_waiting_time"]
    return float(values.mean())


def save_figure(
    summaries: list[tuple[str, str, pd.DataFrame, int]],
    scenario: str,
    reference: float | None,
    path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for index, (color_key, label, summary, n_seeds) in enumerate(summaries):
        color = color_for(color_key, index)
        episode = summary["episode"].to_numpy()
        mean = summary["mean"].to_numpy()
        half = summary["half"].to_numpy(dtype=float)
        ax.plot(episode, mean, color=color, label=f"{label} (n={n_seeds})")
        ax.fill_between(
            episode,
            mean - half,
            mean + half,
            where=np.isfinite(half),
            color=color,
            alpha=0.2,
        )
    if reference is not None:
        ax.axhline(
            reference,
            color=color_for("max_pressure"),
            linestyle="--",
            label=label_for("max_pressure"),
        )
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Mean waiting time (s)")
    ax.set_title(f"{scenario} training curves, mean ± 95% CI")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    needs_frozen = any(
        method in ABLATIONS and ABLATIONS[method]["alpha_key"] is not None
        for method in args.method
    )
    alphas = variant_alphas(args.frozen) if needs_frozen else None

    grouped: list[dict[str, object]] = []
    by_paths: dict[tuple[Path, ...], dict[str, object]] = {}
    for method in args.method:
        pattern, alpha = curve_pattern(method, args.scenario, alphas)
        if pattern is None:
            continue
        paths = [path for path in sorted(args.curves_dir.glob(pattern)) if SEED_NAME.search(path.name)]
        if not paths:
            print(f"missing {method} curves matching {pattern} in {_display(args.curves_dir)}")
            continue
        key = tuple(path.resolve() for path in paths)
        if key in by_paths:
            entry = by_paths[key]
            methods = entry["methods"]
            assert isinstance(methods, list)
            if method not in methods:
                methods.append(method)
            continue
        loaded = _load_paths(paths, args.smooth)
        if loaded is None:
            continue
        entry = {
            "methods": [method],
            "alpha": alpha,
            "pattern": pattern,
            "summary": summarize_curves(loaded),
            "n_seeds": int(loaded["seed"].nunique()),
        }
        by_paths[key] = entry
        grouped.append(entry)

    summaries: list[tuple[str, str, pd.DataFrame, int]] = []
    for entry in grouped:
        methods = entry["methods"]
        assert isinstance(methods, list)
        alpha = entry["alpha"]
        label = combined_label(methods, alpha if isinstance(alpha, float) else None)
        if len(methods) > 1:
            print(
                f"note: {', '.join(methods)} resolve to the same files "
                f"({entry['pattern']}); plotting once as '{label}'"
            )
        summaries.append((methods[0], label, entry["summary"], entry["n_seeds"]))

    reference_path = args.raw / args.scenario / "default" / "max_pressure.csv"
    reference = max_pressure_mean(reference_path)
    if reference is not None:
        print(f"max_pressure test mean={reference:.6f}")
    if not summaries:
        print("no training curves found, so no figure was written.")
        return
    save_figure(summaries, args.scenario, reference, args.out)
    print(f"wrote {_display(args.out)}")


def _display(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    main()
