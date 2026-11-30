"""Training-curve figure from fake CSVs. No SUMO."""

import numpy as np
import pandas as pd
import pytest

from scripts.plot_train_curves import (
    combined_label,
    curve_pattern,
    load_method,
    main,
    max_pressure_mean,
    parse_args,
    smooth_series,
    summarize_curves,
)
from src.evaluation.plot_style import color_for, label_for
from src.evaluation.stats import ci95


def _curve(folder, method, scenario, seed, values):
    pd.DataFrame(
        {"episode": list(range(1, len(values) + 1)), "mean_system_waiting_time": values}
    ).to_csv(folder / f"{method}_{scenario}_seed{seed}.csv", index=False)


def _coordinated_curve(folder, scenario, obs, alpha_text, seed, values):
    pd.DataFrame(
        {"episode": list(range(1, len(values) + 1)), "mean_system_waiting_time": values}
    ).to_csv(
        folder / f"coordinated_ppo_{scenario}_obs_{obs}_alpha{alpha_text}_seed{seed}.csv",
        index=False,
    )


def test_default_out_path_uses_the_scenario():
    args = parse_args(["--scenario", "grid4x4", "--method", "ql"])
    assert args.out.name == "curves_grid4x4.png"
    assert args.smooth == 5


def test_smooth_window_is_centered():
    smoothed = smooth_series(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 3)
    np.testing.assert_allclose(smoothed, [1.5, 2.0, 3.0, 4.0, 4.5])
    np.testing.assert_allclose(smooth_series(np.array([1.0, 2.0]), 1), [1.0, 2.0])


def test_mean_and_interval_across_seeds(tmp_path):
    _curve(tmp_path, "ql", "single", 0, [1.0, 2.0, 3.0])
    _curve(tmp_path, "ql", "single", 1, [3.0, 4.0, 5.0])
    loaded = load_method(tmp_path, "ql", "single", window=1)
    summary = summarize_curves(loaded)
    np.testing.assert_allclose(summary["mean"], [2.0, 3.0, 4.0])
    assert summary["half"].iloc[0] == pytest.approx(ci95([1.0, 3.0]))
    assert int(loaded["seed"].nunique()) == 2


def test_missing_curves_are_printed_and_do_not_fail(tmp_path, capsys):
    out = tmp_path / "curves_single.png"
    main(
        [
            "--scenario",
            "single",
            "--method",
            "ql",
            "shared_ppo",
            "--curves-dir",
            str(tmp_path / "curves"),
            "--raw",
            str(tmp_path / "raw"),
            "--out",
            str(out),
            "--smooth",
            "1",
        ]
    )
    text = capsys.readouterr().out
    assert "missing ql curves" in text
    assert "missing shared_ppo curves" in text
    assert "missing" in text and "max_pressure.csv" in text
    assert "no training curves found" in text
    assert not out.exists()


def test_figure_uses_shared_colors_and_the_max_pressure_mean(tmp_path, capsys):
    curves = tmp_path / "curves"
    curves.mkdir()
    _curve(curves, "ql", "single", 0, [1.0, 2.0, 3.0])
    _curve(curves, "ql", "single", 1, [3.0, 4.0, 5.0])
    _curve(curves, "shared_ppo", "single", 0, [8.0, 7.0, 6.0])
    raw = tmp_path / "raw" / "single" / "default"
    raw.mkdir(parents=True)
    pd.DataFrame(
        {
            "method": ["max_pressure", "max_pressure"],
            "train_seed": [0, 0],
            "avg_waiting_time": [1.0, 3.0],
        }
    ).to_csv(raw / "max_pressure.csv", index=False)
    assert max_pressure_mean(raw / "max_pressure.csv") == pytest.approx(2.0)
    out = tmp_path / "curves_single.png"
    main(
        [
            "--scenario",
            "single",
            "--method",
            "ql",
            "shared_ppo",
            "--curves-dir",
            str(curves),
            "--raw",
            str(tmp_path / "raw"),
            "--out",
            str(out),
            "--smooth",
            "1",
        ]
    )
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert "max_pressure test mean=2.000000" in capsys.readouterr().out
    assert color_for("ql") != color_for("shared_ppo")
    assert color_for("max_pressure") == "#E69F00"


def test_coordinated_patterns_and_merged_duplicate_files(tmp_path, monkeypatch, capsys):
    curves = tmp_path / "curves"
    curves.mkdir()
    _curve(curves, "shared_ppo", "grid4x4", 0, [6.0, 4.0, 2.0])
    _curve(curves, "shared_ppo", "grid4x4", 1, [8.0, 6.0, 4.0])
    _coordinated_curve(curves, "grid4x4", "on", "0", 0, [5.0, 3.0, 1.5])
    _coordinated_curve(curves, "grid4x4", "on", "0", 1, [7.0, 5.0, 2.5])
    _coordinated_curve(curves, "grid4x4", "off", "0.25", 0, [4.5, 3.5, 2.0])

    frozen = tmp_path / "frozen.yaml"
    frozen.write_text(
        "alpha: 0.0\nreward_alpha: 0.25\nvalidation_seeds: [5, 6, 7, 8, 9]\n",
        encoding="utf-8",
    )

    assert curve_pattern("shared_ppo", "grid4x4") == ("shared_ppo_grid4x4_seed*.csv", None)
    assert curve_pattern("obs_only", "grid4x4", {"obs_only": 0.0}) == (
        "coordinated_ppo_grid4x4_obs_on_alpha0_seed*.csv",
        0.0,
    )
    assert curve_pattern("reward_only", "grid4x4", {"reward_only": 0.25}) == (
        "coordinated_ppo_grid4x4_obs_off_alpha0.25_seed*.csv",
        0.25,
    )
    assert combined_label(["obs_only", "coordinated_ppo"], 0.0) == (
        f"{label_for('obs_only')} = {label_for('coordinated_ppo')} (alpha 0)"
    )

    captured = []
    import scripts.plot_train_curves as mod

    real_save = mod.save_figure

    def spy_save(summaries, scenario, reference, path):
        captured.extend(summaries)
        real_save(summaries, scenario, reference, path)

    monkeypatch.setattr(mod, "save_figure", spy_save)

    out = tmp_path / "curves_grid4x4.png"
    main(
        [
            "--scenario",
            "grid4x4",
            "--method",
            "shared_ppo",
            "obs_only",
            "coordinated_ppo",
            "reward_only",
            "--curves-dir",
            str(curves),
            "--raw",
            str(tmp_path / "raw"),
            "--frozen",
            str(frozen),
            "--out",
            str(out),
            "--smooth",
            "1",
        ]
    )
    output = capsys.readouterr().out
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert "resolve to the same files" in output
    assert len(captured) == 3
    labels = [entry[1] for entry in captured]
    assert labels == [
        "Shared PPO",
        "Obs-only = Coordinated PPO (alpha 0)",
        "Reward-only",
    ]
    assert [entry[3] for entry in captured] == [2, 2, 1]
