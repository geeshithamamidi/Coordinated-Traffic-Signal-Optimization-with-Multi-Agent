"""Argument parsing and missing-model skip logic for scripts/run_robustness.py. No SUMO."""

from pathlib import Path

import pandas as pd
import pytest

from scripts.run_robustness import (
    DEFAULT_DEMANDS,
    DEFAULT_METHODS,
    DEFAULT_SEEDS,
    available_seeds,
    env_kwargs_for,
    parse_args,
    run,
)
from src.evaluation.metrics import SUMMARY_COLUMNS


def _fake_eval_frame(method: str, scenario: str, demand: str, train_seed: int, test_seeds: list[int]) -> pd.DataFrame:
    rows = [
        {
            "method": method,
            "scenario": scenario,
            "demand": demand,
            "train_seed": train_seed,
            "test_seed": test_seed,
            "avg_waiting_time": 1.0 + train_seed,
            "avg_queue": 0.5,
            "avg_trip_duration": 100.0,
            "avg_time_loss": 10.0,
            "throughput": 1200.0,
            "avg_speed": 6.0,
            "teleports": 0.0,
        }
        for test_seed in test_seeds
    ]
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def test_parse_args_defaults():
    args = parse_args(["--scenario", "grid4x4"])
    assert args.scenario == "grid4x4"
    assert args.methods == list(DEFAULT_METHODS)
    assert args.methods == [
        "fixed_time",
        "max_pressure",
        "shared_ppo",
        "coordinated_ppo",
        "ql",
        "dqn",
        "ippo",
    ]
    assert args.demands == list(DEFAULT_DEMANDS)
    assert args.demands == ["light", "heavy", "surge", "unbalanced"]
    assert args.seeds == list(DEFAULT_SEEDS)
    assert args.seeds == [0, 1, 2]
    assert args.alpha is None
    assert args.config is None


def test_parse_args_custom_values():
    args = parse_args(
        [
            "--scenario",
            "single",
            "--methods",
            "shared_ppo",
            "coordinated_ppo",
            "--demands",
            "light",
            "surge",
            "--seeds",
            "1",
            "3",
            "--alpha",
            "0.25",
        ]
    )
    assert args.scenario == "single"
    assert args.methods == ["shared_ppo", "coordinated_ppo"]
    assert args.demands == ["light", "surge"]
    assert args.seeds == [1, 3]
    assert args.alpha == pytest.approx(0.25)


def test_parse_args_requires_scenario():
    with pytest.raises(SystemExit):
        parse_args([])


def test_available_seeds_skips_missing_and_keeps_baselines(tmp_path):
    present = tmp_path / "seed0.zip"
    present.write_text("model", encoding="utf-8")
    missing = tmp_path / "seed1.zip"

    def fake_model_path(method, scenario, seed, config, alpha):
        return present if seed == 0 else missing

    ready, skipped = available_seeds("shared_ppo", "grid4x4", [0, 1], model_path_fn=fake_model_path)
    assert ready == [0]
    assert len(skipped) == 1
    assert skipped[0][0] == 1
    assert "missing model" in skipped[0][1]

    base_ready, base_skipped = available_seeds("fixed_time", "grid4x4", [0, 1, 2], model_path_fn=fake_model_path)
    assert base_ready == [0]
    assert base_skipped == []


def test_available_seeds_skips_when_frozen_config_missing():
    def missing_frozen(method, scenario, seed, config, alpha):
        raise FileNotFoundError("Missing configs/frozen.yaml")

    ready, skipped = available_seeds("coordinated_ppo", "grid4x4", [0, 1], model_path_fn=missing_frozen)
    assert ready == []
    assert [seed for seed, _ in skipped] == [0, 1]
    assert all("frozen.yaml" in reason for _, reason in skipped)


def test_run_evaluates_present_models_and_skips_missing(tmp_path, capsys):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    for seed in (0, 2):
        (models_dir / f"shared_ppo_seed{seed}.zip").write_text("ok", encoding="utf-8")

    def fake_model_path(method, scenario, seed, config, alpha):
        if method in ("fixed_time", "max_pressure"):
            return None
        return models_dir / f"{method}_seed{seed}.zip"

    factory_calls: list[tuple[str, str, float | None]] = []

    def fake_policy_factory(method, scenario, config=None, alpha=None):
        factory_calls.append((method, scenario, alpha))
        return lambda train_seed: (method, train_seed)

    eval_calls: list[dict] = []

    def fake_evaluate(method, scenario, demand, factory, train_seed, test_seeds, env_kwargs=None):
        eval_calls.append(
            {
                "method": method,
                "scenario": scenario,
                "demand": demand,
                "train_seed": train_seed,
                "test_seeds": list(test_seeds),
                "env_kwargs": env_kwargs,
            }
        )
        return _fake_eval_frame(method, scenario, demand, train_seed, test_seeds)

    args = parse_args(
        [
            "--scenario",
            "grid4x4",
            "--methods",
            "fixed_time",
            "shared_ppo",
            "dqn",
            "--demands",
            "light",
            "surge",
            "--seeds",
            "0",
            "1",
            "2",
        ]
    )
    combined, summary = run(
        args,
        evaluate_fn=fake_evaluate,
        policy_factory_fn=fake_policy_factory,
        model_path_fn=fake_model_path,
        raw_dir=tmp_path / "raw",
    )

    out = capsys.readouterr().out
    assert "skip shared_ppo seed=1:" in out
    assert "skip dqn seed=0:" in out
    assert "Robustness summary (grid4x4):" in out
    assert "Skipped missing models:" in out

    # fixed_time ran once per demand with train_seed=0 and fixed_ts=True.
    fixed_calls = [call for call in eval_calls if call["method"] == "fixed_time"]
    assert len(fixed_calls) == 2
    assert all(call["train_seed"] == 0 for call in fixed_calls)
    assert all(call["env_kwargs"] == {"fixed_ts": True} for call in fixed_calls)

    # shared_ppo ran for seeds 0 and 2 on both demands, never seed 1.
    ppo_calls = [call for call in eval_calls if call["method"] == "shared_ppo"]
    assert [(call["demand"], call["train_seed"]) for call in ppo_calls] == [
        ("light", 0),
        ("light", 2),
        ("surge", 0),
        ("surge", 2),
    ]
    assert all(call["test_seeds"] == [10, 11, 12, 13, 14] for call in ppo_calls)
    assert all(call["env_kwargs"] is None for call in ppo_calls)

    # dqn had no models so neither policy_factory nor evaluate was called for it.
    assert all(call["method"] != "dqn" for call in eval_calls)
    assert all(method != "dqn" for method, _, _ in factory_calls)

    # 2 demands * (1 baseline seed + 2 shared_ppo seeds) * 5 test seeds = 30 rows.
    assert len(combined) == 30
    statuses = {(rec["demand"], rec["method"]): rec["status"] for rec in summary}
    assert statuses[("light", "fixed_time")] == "evaluated"
    assert statuses[("light", "shared_ppo")] == "evaluated"
    assert statuses[("light", "dqn")] == "skipped"
    assert statuses[("surge", "dqn")] == "skipped"


def test_run_clears_stale_csv_only_for_evaluated_methods(tmp_path):
    raw_dir = tmp_path / "raw"
    demand_dir = raw_dir / "grid4x4" / "light"
    demand_dir.mkdir(parents=True)
    stale_eval = demand_dir / "max_pressure.csv"
    stale_eval.write_text("old\n", encoding="utf-8")
    preserved_skipped = demand_dir / "ql.csv"
    preserved_skipped.write_text("keep\n", encoding="utf-8")

    def fake_model_path(method, scenario, seed, config, alpha):
        if method == "max_pressure":
            return None
        return tmp_path / "missing.pkl"

    def fake_evaluate(method, scenario, demand, factory, train_seed, test_seeds, env_kwargs=None):
        assert not stale_eval.exists()
        return _fake_eval_frame(method, scenario, demand, train_seed, test_seeds)

    args = parse_args(
        [
            "--scenario",
            "grid4x4",
            "--methods",
            "max_pressure",
            "ql",
            "--demands",
            "light",
            "--seeds",
            "0",
        ]
    )
    run(
        args,
        evaluate_fn=fake_evaluate,
        policy_factory_fn=lambda m, s, c=None, a=None: (lambda seed: None),
        model_path_fn=fake_model_path,
        raw_dir=raw_dir,
    )
    assert preserved_skipped.is_file()
    assert preserved_skipped.read_text(encoding="utf-8") == "keep\n"
    assert env_kwargs_for("fixed_time") == {"fixed_ts": True}
    assert env_kwargs_for("max_pressure") is None
