"""Sample-efficiency calculation, table, and figure from fake CSVs. No SUMO."""

import pandas as pd

from scripts.sample_efficiency import (
    first_episode_to_target,
    main,
)


def _write_mp(raw_dir, scenario: str, waits: list[float]) -> None:
    folder = raw_dir / scenario / "default"
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "method": ["max_pressure"] * len(waits),
            "scenario": [scenario] * len(waits),
            "demand": ["default"] * len(waits),
            "train_seed": [0] * len(waits),
            "test_seed": list(range(10, 10 + len(waits))),
            "avg_waiting_time": waits,
        }
    ).to_csv(folder / "max_pressure.csv", index=False)


def _write_curve(curves_dir, filename: str, values: list[float]) -> None:
    curves_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "episode": list(range(1, len(values) + 1)),
            "mean_system_waiting_time": values,
        }
    ).to_csv(curves_dir / filename, index=False)


def _write_frozen(path) -> None:
    path.write_text(
        "alpha: 0.0\nreward_alpha: 0.25\nvalidation_seeds: [5, 6, 7, 8, 9]\n",
        encoding="utf-8",
    )


def test_first_episode_to_target_trailing_five_episode_mean():
    # Trailing 5-ep rolling means for [10, 10, 10, 10, 10, 2, 2, 2, 2, 2]:
    # ep1..5: 10.0, ep6: 8.4, ep7: 6.8, ep8: 5.2, ep9: 3.6, ep10: 2.0
    episodes = list(range(1, 11))
    waits = [10.0] * 5 + [2.0] * 5
    assert first_episode_to_target(episodes, waits, target=5.5, window=5) == 8
    assert first_episode_to_target(episodes, waits, target=3.6, window=5) == 9
    assert first_episode_to_target(episodes, waits, target=1.5, window=5) is None


def test_main_writes_table_and_figure_with_reached_and_not_reached(tmp_path):
    raw = tmp_path / "raw"
    curves = tmp_path / "curves"
    frozen = tmp_path / "frozen.yaml"
    table = tmp_path / "sample_efficiency.tex"
    figure = tmp_path / "sample_efficiency.png"

    _write_frozen(frozen)
    _write_mp(raw, "grid4x4", [5.0, 5.0, 5.0])  # target = 5.0

    # shared_ppo reaches quickly on both seeds (ep 6 and ep 8 -> mean 7.0)
    _write_curve(curves, "shared_ppo_grid4x4_seed0.csv", [10.0, 10.0, 4.0, 4.0, 4.0, 2.0, 2.0, 2.0])
    _write_curve(curves, "shared_ppo_grid4x4_seed1.csv", [10.0, 10.0, 10.0, 4.0, 4.0, 4.0, 4.0, 2.0])

    # coordinated_ppo (obs_on_alpha0 naming) reaches only on seed 0 (1/2)
    _write_curve(curves, "coordinated_ppo_grid4x4_obs_on_alpha0_seed0.csv", [10.0] * 5 + [2.0] * 5)
    _write_curve(curves, "coordinated_ppo_grid4x4_obs_on_alpha0_seed1.csv", [10.0] * 10)

    # ql never reaches (0/2)
    _write_curve(curves, "ql_grid4x4_seed0.csv", [20.0] * 10)
    _write_curve(curves, "ql_grid4x4_seed1.csv", [18.0] * 10)

    main(
        [
            "--scenario",
            "grid4x4",
            "--methods",
            "ql",
            "shared_ppo",
            "coordinated_ppo",
            "--curves-dir",
            str(curves),
            "--raw",
            str(raw),
            "--frozen",
            str(frozen),
            "--table",
            str(table),
            "--figure",
            str(figure),
        ]
    )

    assert table.is_file()
    assert figure.is_file() and figure.stat().st_size > 0
    tex = table.read_text(encoding="utf-8")
    assert "\\label{tab:sample_efficiency}" in tex
    assert "Not reached (0/2)" in tex
    assert "(1/2)" in tex
    assert "\\textbf{" in tex
    # Shared PPO is best (all seeds reached) so its cell is bold
    shared_line = [line for line in tex.splitlines() if line.startswith("Shared PPO")][0]
    assert "\\textbf{" in shared_line


def test_main_skips_when_max_pressure_missing(tmp_path, capsys):
    table = tmp_path / "sample_efficiency.tex"
    figure = tmp_path / "sample_efficiency.png"
    main(
        [
            "--scenario",
            "grid4x4",
            "--curves-dir",
            str(tmp_path / "curves"),
            "--raw",
            str(tmp_path / "raw"),
            "--table",
            str(table),
            "--figure",
            str(figure),
        ]
    )
    out = capsys.readouterr().out
    assert "missing Max-Pressure target" in out
    assert not table.exists()
    assert not figure.exists()
