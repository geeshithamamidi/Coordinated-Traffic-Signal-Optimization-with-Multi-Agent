#!/usr/bin/env python3
"""Evaluate default-demand models and baselines across robustness demand routes.

    python scripts/run_robustness.py --scenario grid4x4

Loads each learned controller trained on default demand via the policy factories
in ``scripts/run_experiment.py`` (no retraining), evaluates on
``scenarios/<scenario>/<demand>_test.rou.xml`` across the config test seeds
(10-14), and writes ``results/raw/<scenario>/<demand>/<method>.csv``.
Missing models are skipped and reported in the summary.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_experiment import _policy_factory  # noqa: E402
from src.baselines.fixed_time import FIXED_TIME_ENV_KWARGS  # noqa: E402
from src.evaluation.metrics import SUMMARY_COLUMNS, evaluate  # noqa: E402
from src.utils.config import load_config  # noqa: E402

DEFAULT_METHODS = (
    "fixed_time",
    "max_pressure",
    "shared_ppo",
    "coordinated_ppo",
    "ql",
    "dqn",
    "ippo",
)
DEFAULT_DEMANDS = ("light", "heavy", "surge", "unbalanced")
DEFAULT_SEEDS = (0, 1, 2)
BASELINE_METHODS = frozenset({"fixed_time", "max_pressure"})
RAW_DIR = REPO_ROOT / "results" / "raw"

ModelPathFn = Callable[[str, str, int, dict[str, Any] | None, float | None], Path | None]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate default-demand controllers on robustness test routes."
    )
    parser.add_argument("--scenario", required=True, help="Scenario name, e.g. grid4x4")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(DEFAULT_METHODS),
        help="Controllers to evaluate.",
    )
    parser.add_argument(
        "--demands",
        nargs="+",
        default=list(DEFAULT_DEMANDS),
        help="Demand regimes with scenarios/<scenario>/<demand>_test.rou.xml routes.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_SEEDS),
        help="Training seeds to load for learned methods.",
    )
    parser.add_argument("--config", help="YAML merged over configs/base.yaml")
    parser.add_argument(
        "--alpha",
        type=float,
        help="Optional spatial-reward alpha override for coordinated_ppo.",
    )
    return parser.parse_args(argv)


def model_file_for(
    method: str,
    scenario: str,
    seed: int,
    config: dict[str, Any] | None = None,
    alpha: float | None = None,
) -> Path | None:
    """Return the saved default-demand model path for ``method``, or None for baselines."""
    if method in BASELINE_METHODS:
        return None
    if method == "shared_ppo":
        from src.agents.shared_ppo import model_path

        return model_path(scenario, seed)
    if method == "coordinated_ppo" and alpha is not None:
        from src.agents.coordinated_ppo import canonical_alpha, model_path

        return model_path(scenario, seed, True, canonical_alpha(alpha))
    if method in ("coordinated_ppo", "obs_only", "reward_only"):
        from src.agents.coordinated_ppo import ablation_settings, model_path

        neighbor_obs, chosen = ablation_settings(method, config=config)
        return model_path(scenario, seed, neighbor_obs, chosen)
    if method == "ql":
        from src.baselines.independent_ql import model_path

        return model_path(scenario, seed)
    if method == "dqn":
        from src.agents.independent_dqn import model_path

        return model_path(scenario, seed)
    if method == "ippo":
        from src.agents.independent_ppo import model_path

        return model_path(scenario, seed)
    raise ValueError(f"Unknown method {method!r}.")


def env_kwargs_for(method: str) -> dict[str, Any] | None:
    if method == "fixed_time":
        return dict(FIXED_TIME_ENV_KWARGS)
    return None


def available_seeds(
    method: str,
    scenario: str,
    seeds: list[int],
    config: dict[str, Any] | None = None,
    alpha: float | None = None,
    model_path_fn: ModelPathFn = model_file_for,
) -> tuple[list[int], list[tuple[int, str]]]:
    """Split ``seeds`` into those with an existing model file and those to skip."""
    if method in BASELINE_METHODS:
        return [0], []

    ready: list[int] = []
    skipped: list[tuple[int, str]] = []
    method_alpha = alpha if method == "coordinated_ppo" else None
    for seed in seeds:
        try:
            path = model_path_fn(method, scenario, seed, config, method_alpha)
        except FileNotFoundError as exc:
            skipped.append((seed, str(exc)))
            continue
        if path is not None and not path.is_file():
            skipped.append((seed, f"missing model {_display(path)}"))
            continue
        ready.append(seed)
    return ready, skipped


def _fresh_csv(raw_dir: Path, scenario: str, demand: str, method: str) -> None:
    path = raw_dir / scenario / demand / f"{method}.csv"
    if path.exists():
        path.unlink()


def _display(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _print_summary(
    scenario: str,
    records: list[dict[str, Any]],
    skipped_by_method: dict[str, list[tuple[int, str]]],
) -> None:
    print(f"\nRobustness summary ({scenario}):")
    if records:
        table = pd.DataFrame(records)
        print(table.to_string(index=False))
    else:
        print("No evaluations ran.")

    skipped_lines = [
        f"  {method} seed {seed}: {reason}"
        for method, items in skipped_by_method.items()
        for seed, reason in items
    ]
    if skipped_lines:
        print("Skipped missing models:")
        print("\n".join(skipped_lines))


def run(
    args: argparse.Namespace,
    *,
    evaluate_fn=evaluate,
    policy_factory_fn=_policy_factory,
    model_path_fn: ModelPathFn = model_file_for,
    raw_dir: Path = RAW_DIR,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    config = load_config(args.config)
    test_seeds = [int(seed) for seed in config["seeds"]["test"]]

    ready_by_method: dict[str, list[int]] = {}
    skipped_by_method: dict[str, list[tuple[int, str]]] = {}
    for method in args.methods:
        ready, skipped = available_seeds(
            method,
            args.scenario,
            args.seeds,
            config=config,
            alpha=args.alpha,
            model_path_fn=model_path_fn,
        )
        ready_by_method[method] = ready
        skipped_by_method[method] = skipped
        for seed, reason in skipped:
            print(f"skip {method} seed={seed}: {reason}")

    frames: list[pd.DataFrame] = []
    summary_records: list[dict[str, Any]] = []

    for demand in args.demands:
        for method in args.methods:
            ready = ready_by_method[method]
            if not ready:
                summary_records.append(
                    {
                        "demand": demand,
                        "method": method,
                        "status": "skipped",
                        "train_seeds": "-",
                        "rows": 0,
                        "mean_wait": float("nan"),
                    }
                )
                continue

            _fresh_csv(raw_dir, args.scenario, demand, method)
            method_alpha = args.alpha if method == "coordinated_ppo" else None
            factory = policy_factory_fn(method, args.scenario, config, method_alpha)
            env_kwargs = env_kwargs_for(method)

            method_frames: list[pd.DataFrame] = []
            for train_seed in ready:
                print(
                    f"evaluate method={method} scenario={args.scenario} demand={demand} "
                    f"train_seed={train_seed} test_seeds={test_seeds}"
                )
                frame = evaluate_fn(
                    method,
                    args.scenario,
                    demand,
                    factory,
                    train_seed,
                    test_seeds,
                    env_kwargs=env_kwargs,
                )
                method_frames.append(frame)

            combined_method = pd.concat(method_frames, ignore_index=True)
            frames.append(combined_method)
            mean_wait = (
                float(combined_method["avg_waiting_time"].mean())
                if not combined_method.empty and "avg_waiting_time" in combined_method
                else float("nan")
            )
            summary_records.append(
                {
                    "demand": demand,
                    "method": method,
                    "status": "evaluated",
                    "train_seeds": ",".join(str(seed) for seed in ready),
                    "rows": len(combined_method),
                    "mean_wait": round(mean_wait, 4),
                }
            )

    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=SUMMARY_COLUMNS)
    _print_summary(args.scenario, summary_records, skipped_by_method)
    return combined, summary_records


def main(argv: list[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
