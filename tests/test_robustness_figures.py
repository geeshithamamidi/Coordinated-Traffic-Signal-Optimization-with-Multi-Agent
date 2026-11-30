"""Robustness plots and LaTeX table from fake CSVs. No SUMO."""

import numpy as np
import pandas as pd

from scripts.robustness_figures import (
    SURGE_METHODS,
    build_robust_table,
    load_demand_summaries,
    load_surge_traces,
    main,
    plot_demand_scaling,
    plot_surge_recovery,
    surge_cache_path,
)


def _write_eval_csv(raw_dir, scenario: str, demand: str, method: str, base_wait: float, n_seeds: int = 3) -> None:
    folder = raw_dir / scenario / demand
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(n_seeds):
        for test_seed in (10, 11, 12, 13, 14):
            rows.append(
                {
                    "method": method,
                    "scenario": scenario,
                    "demand": demand,
                    "train_seed": seed,
                    "test_seed": test_seed,
                    "avg_waiting_time": base_wait + 0.1 * seed + 0.05 * (test_seed - 10),
                    "avg_queue": 1.0,
                    "avg_trip_duration": 100.0,
                    "avg_time_loss": 10.0,
                    "throughput": 1400.0,
                    "avg_speed": 6.0,
                    "teleports": 0.0,
                }
            )
    pd.DataFrame(rows).to_csv(folder / f"{method}.csv", index=False)


def _write_surge_cache(cache_dir, scenario: str, method: str, peak: float) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    times = np.arange(0, 3600, 5)
    stopped = np.where((times >= 1200) & (times <= 2100), peak, peak * 0.2)
    pd.DataFrame({"time_s": times, "system_total_stopped": stopped}).to_csv(
        surge_cache_path(cache_dir, scenario, method),
        index=False,
    )


def test_demand_scaling_and_robust_table(tmp_path):
    raw = tmp_path / "raw"
    # fixed_time worse everywhere; shared_ppo best on default/unbalanced; coordinated_ppo best on heavy/surge
    for demand, wait in (("light", 10.0), ("default", 20.0), ("heavy", 40.0), ("surge", 35.0), ("unbalanced", 25.0)):
        _write_eval_csv(raw, "grid4x4", demand, "fixed_time", wait, n_seeds=1)
    for demand, wait in (("light", 2.0), ("default", 3.0), ("heavy", 8.0), ("surge", 9.0), ("unbalanced", 4.0)):
        _write_eval_csv(raw, "grid4x4", demand, "shared_ppo", wait, n_seeds=3)
    for demand, wait in (("light", 2.5), ("default", 4.0), ("heavy", 6.0), ("surge", 5.0)):
        _write_eval_csv(raw, "grid4x4", demand, "coordinated_ppo", wait, n_seeds=3)

    methods = ["fixed_time", "shared_ppo", "coordinated_ppo"]
    summary = load_demand_summaries(raw, "grid4x4", ["light", "default", "heavy", "surge", "unbalanced"], methods)

    scaling_png = tmp_path / "robust_scaling_grid4x4.png"
    assert plot_demand_scaling(summary, "grid4x4", methods, scaling_png) is True
    assert scaling_png.is_file() and scaling_png.stat().st_size > 0

    latex = build_robust_table(summary, "grid4x4", methods)
    assert latex is not None
    assert "\\label{tab:robust_grid4x4}" in latex
    assert "Method & Default & Heavy & Surge & Unbalanced \\\\" in latex

    rows_by_label = {}
    for line in latex.splitlines():
        if " & " in line and line.endswith("\\\\") and not line.startswith("Method"):
            parts = [cell.strip() for cell in line.removesuffix("\\\\").split(" & ")]
            rows_by_label[parts[0]] = parts[1:]

    # Best per column in bold:
    # Default -> Shared PPO, Heavy -> Coordinated PPO, Surge -> Coordinated PPO, Unbalanced -> Shared PPO
    assert rows_by_label["Shared PPO"][0].startswith("\\textbf{")
    assert not rows_by_label["Coordinated PPO"][0].startswith("\\textbf{")
    assert rows_by_label["Coordinated PPO"][1].startswith("\\textbf{")
    assert rows_by_label["Coordinated PPO"][2].startswith("\\textbf{")
    assert rows_by_label["Shared PPO"][3].startswith("\\textbf{")
    # Missing unbalanced for coordinated_ppo renders as --
    assert rows_by_label["Coordinated PPO"][3] == "--"


def test_surge_recovery_from_cache(tmp_path):
    cache_dir = tmp_path / "heatmaps"
    for method, peak in zip(SURGE_METHODS, (40.0, 20.0, 12.0, 9.0)):
        _write_surge_cache(cache_dir, "grid4x4", method, peak)

    traces = load_surge_traces(
        "grid4x4",
        cache_dir,
        config={},
        methods=SURGE_METHODS,
        simulate_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should use cache")),
        route_file=tmp_path / "nonexistent.rou.xml",
    )
    assert [method for method, _ in traces] == list(SURGE_METHODS)

    surge_png = tmp_path / "robust_surge_grid4x4.png"
    assert plot_surge_recovery(traces, "grid4x4", surge_png) is True
    assert surge_png.is_file() and surge_png.stat().st_size > 0


def test_main_skips_gracefully_when_inputs_missing(tmp_path, capsys):
    figures = tmp_path / "figures"
    tables = tmp_path / "tables"
    main(
        [
            "--scenario",
            "grid4x4",
            "--raw",
            str(tmp_path / "raw"),
            "--cache-dir",
            str(tmp_path / "heatmaps"),
            "--figures",
            str(figures),
            "--tables",
            str(tables),
        ]
    )
    out = capsys.readouterr().out
    assert "skipping" in out
    assert not (figures / "robust_scaling_grid4x4.png").exists()
    assert not (figures / "robust_surge_grid4x4.png").exists()
    assert not (tables / "robust_grid4x4.tex").exists()
