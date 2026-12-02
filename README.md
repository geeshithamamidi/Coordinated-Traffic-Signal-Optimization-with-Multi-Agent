# Coordinated Traffic Signal Optimization with Multi-Agent RL

Reproducibility guide for the course project report.

- Repo: https://github.com/geeshithamamidi/Coordinated-Traffic-Signal-Optimization-with-Multi-Agent
- Report PDF: [report/main.pdf](https://github.com/geeshithamamidi/Coordinated-Traffic-Signal-Optimization-with-Multi-Agent/blob/main/report/main.pdf)
- Drive folder (models, raw results, figures, tables): https://drive.google.com/drive/u/0/folders/0AHZPnMnLpLvkUk9PVA
- Share links for each archive: [ARTIFACTS.md](ARTIFACTS.md)

Team: geeshithamamidi, rudolfbertin, laharipydikondala-byte.

## Summary

We study coordinated traffic-signal control with multi-agent reinforcement learning. Intersections run in Eclipse SUMO and are exposed as a PettingZoo environment through sumo-rl. We train policies with Stable-Baselines3 and our own independent learners, and compare them with fixed-time, max-pressure and tuned fixed-cycle baselines. Every scenario uses one protocol: 3600 s episodes, `delta_time=5`, `yellow_time=2`, `min_green=5`. Route seeds are train 0-4, validation 5-9 and test 10-14. The spatial-reward alpha is chosen on validation seeds only and stored in `configs/frozen.yaml`.

Methods: fixed-time, tuned fixed-cycle, max-pressure, independent Q-learning, independent DQN, independent PPO, shared PPO, and coordinated PPO with ablations (neighbor observations, spatial reward).

## Headline results

All numbers are copied from `results/tables/`. Cells are mean ± 95% CI. Wait is average waiting time per vehicle, Queue is average queue length, Trip is average trip duration and Throughput is vehicles completed. Lower is better, except throughput. The best value in each column is bold.

**Single intersection** (`main_single.tex`, default demand)

| Method | Wait (s) | Queue (veh) | Trip (s) | Throughput (veh) |
|---|---|---|---|---|
| Fixed-time | 7.06 ± 0.32 | 16.28 ± 1.25 | 56.72 ± 1.93 | 2405.20 ± 51.66 |
| Independent DQN | 0.51 ± 0.03 | 4.05 ± 2.37 | 42.76 ± 17.45 | 2486.47 ± 14.16 |
| Independent PPO | **0.48 ± 0.06** | **2.27 ± 0.09** | **32.33 ± 0.65** | **2496.80 ± 1.79** |
| Independent Q-learning | 0.51 ± 0.04 | 3.40 ± 0.33 | 37.95 ± 1.73 | 2491.33 ± 2.91 |
| Max-Pressure | 0.53 ± 0.01 | 6.36 ± 0.15 | 65.25 ± 0.92 | 2127.80 ± 61.72 |
| Shared PPO | 0.53 ± 0.43 | 2.33 ± 0.26 | 32.55 ± 0.71 | 2496.40 ± 0.50 |
| Tuned fixed-cycle | 0.58 ± 0.01 | 7.07 ± 0.12 | 71.42 ± 1.01 | 1954.60 ± 48.51 |

**4x4 grid, baselines** (`main_grid4x4.tex`, default demand)

| Method | Wait (s) | Queue (veh) | Trip (s) | Throughput (veh) |
|---|---|---|---|---|
| fixed_cycle | 3.96 ± 0.05 | 20.01 ± 0.15 | 186.38 ± 0.71 | 1444.60 ± 1.42 |
| fixed_time | 6.45 ± 0.08 | 26.93 ± 0.24 | 203.29 ± 0.72 | 1439.80 ± 1.36 |
| max_pressure | **1.09 ± 0.05** | **10.63 ± 0.36** | **165.06 ± 1.03** | **1453.00 ± 1.96** |

**4x4 grid, independent learners** (`independent_grid4x4.tex`, training seeds 0-2, 100 episodes, test seeds 10-14)

| Method | Wait (s) | Queue (veh) | Trip (s) | Throughput (veh) |
|---|---|---|---|---|
| Independent DQN | 176.27 ± 206.76 | 107.17 ± 118.93 | 250.90 ± 27.71 | 1234.80 ± 350.76 |
| Independent PPO | 200.85 ± 40.62 | 46.87 ± 11.40 | 208.24 ± 25.62 | 1393.73 ± 31.27 |
| Independent Q-learning | **26.38 ± 45.09** | **19.47 ± 4.67** | **182.64 ± 10.29** | **1443.47 ± 4.14** |

On the grid, independent Q-learning is the best of the three, and the intervals are wide because only three training seeds were run. Independent DQN and PPO had not converged after 100 episodes.

**4x4 grid, coordinated PPO ablation** (`ablation_grid4x4.tex`, p is the Holm-adjusted test of waiting time against shared PPO)

| Variant | Neighbor obs | Alpha | Wait (s) | Queue (veh) | Trip (s) | Throughput (veh) | p |
|---|---|---|---|---|---|---|---|
| Shared PPO | off | 0 | 0.39 ± 0.06 | 5.07 ± 0.42 | 145.11 ± 1.58 | **1458.80 ± 1.72** | --- |
| Obs only | on | 0 | 0.51 ± 0.05 | 5.81 ± 0.34 | 147.57 ± 1.18 | 1458.27 ± 1.43 | 0.009 |
| Reward only | off | 0.25 | **0.39 ± 0.03** | **5.02 ± 0.29** | **144.79 ± 1.83** | 1458.53 ± 1.03 | 0.836 |
| Coordinated PPO | on | 0 | 0.51 ± 0.05 | 5.81 ± 0.34 | 147.57 ± 1.18 | 1458.27 ± 1.43 | 0.009 |

Adding neighbor observations did not help (waiting time rose from 0.39 s to 0.51 s, p = 0.009). The spatial reward alone was statistically indistinguishable from shared PPO (p = 0.836). The tables come from separate runs, so compare methods within a table rather than across tables.

## Install

Python 3.11 in conda, with SUMO pinned at 1.27.1 and PettingZoo at 1.24.3. These pins matter: sumo-rl 1.4.5 breaks with PettingZoo 1.25 or later, and SUMO 1.28 needs macOS 15.

```bash
conda create -n traffic python=3.11 -y
conda activate traffic
pip install -r requirements.txt        # or: pip install -r requirements-lock.txt
pip install libsumo==1.27.1            # fast SUMO bindings used for all training runs
conda env config vars set SUMO_HOME="$(python -c 'import sumo; print(sumo.SUMO_HOME)')" LIBSUMO_AS_TRACI=1
conda deactivate && conda activate traffic
```

`requirements.txt` holds the pinned core packages. `requirements-lock.txt` is the full `pip freeze` of the environment that produced the results.

Check the install and run the tests:

```bash
python scripts/check_install.py
pytest -q
```

Known issues with `scripts/check_install.py`: it looks for `bin/sumo`, which is `sumo.exe` on Windows, and its PettingZoo shim imports `AgentSelector`, which does not exist in PettingZoo 1.24.3. The training and evaluation scripts are not affected.

## Reproduce the report

Training and evaluation append to `results/raw/<scenario>/<demand>/<method>.csv`. Delete a method's CSV before re-running it, or the rows will be duplicated. Trained models go to `results/models/`. Both folders are gitignored; the archives are on the Drive folder above.

**1. Demand routes** (writes `results/figures/demand_profiles.png`)

```bash
python scenarios/generate_demand.py
```

**2. Baselines** (fixed-time, tuned fixed-cycle, max-pressure)

```bash
python scripts/run_baselines.py --scenario single
python scripts/run_baselines.py --scenario grid4x4
```

**3. Independent learners** (`ql`, `dqn`, `ippo`; seeds 0-2). Repeat for each method and seed. Use `--scenario single` with the budget from `hpc/jobs.txt`, or the grid command below:

```bash
python scripts/run_experiment.py --method ql --scenario grid4x4 --demand default --seed 0 --episodes 100
```

**4. Shared PPO and the coordinated ablations on the grid**

```bash
bash scripts/run_grid_batch.sh
```

The full job list for the cluster is in `hpc/jobs.txt` and runs through `hpc/train_array.slurm`. See `hpc/README.md`.

**5. One command per table or figure**

| Output | Command |
|---|---|
| `main_single.tex`, `main_grid4x4.tex`, `bars_single.png`, `bars_grid4x4.png` | `python scripts/aggregate_results.py --scenario single grid4x4` |
| `independent_grid4x4.tex`, `bars_independent_grid4x4.png` | `python scripts/aggregate_independent.py` |
| `curves_grid4x4.png` | `python scripts/plot_train_curves.py --scenario grid4x4 --method ql dqn ippo shared_ppo coordinated_ppo obs_only reward_only` |
| `curves_independent_grid4x4.png` | `python scripts/plot_train_curves.py --scenario grid4x4 --method ql dqn ippo --out results/figures/curves_independent_grid4x4.png` |
| `ablation_grid4x4.tex`, `ablation_grid4x4.png` | `python scripts/ablation_table.py` |
| `heatmap_grid4x4.png` | `python scripts/queue_heatmaps.py` |
| `robust_*_grid4x4.*` | `python scripts/run_robustness.py --scenario grid4x4` then `python scripts/robustness_figures.py` |
| `sample_efficiency.*` | `python scripts/sample_efficiency.py` |
| Curves for every method | `make curves` |
| All of the above in one go | `make results` |
| `report/main.pdf` | `make report` (needs a TeX distribution with IEEEtran) |

`make results` rebuilds `main_grid4x4.tex` and the other tables from whatever is in `results/raw`. Run it only after every method's raw results are present, or the tables will list only the methods you have.

The alpha sweep and the notebook figures (`02_*`, `04_*` in `results/figures/`) come from `configs/sweeps/alpha_grid4x4.yaml` and the notebooks in `notebooks/`.

## Project tree

```
.
├── AGENTS.md, CLAUDE.md      contributor and agent notes
├── ARTIFACTS.md              Drive share links for models, raw results, figures and tables
├── Makefile                  make report | curves | results
├── README.md
├── requirements.txt          pinned core packages
├── requirements-lock.txt     full pip freeze
├── configs/                  base.yaml, frozen.yaml (validation-chosen alpha), sweeps/
├── hpc/                      SLURM array, env setup, jobs.txt
├── notebooks/                environment, baselines, shared and coordinated PPO
├── report/                   main.tex, refs.bib, main.pdf
├── results/
│   ├── figures/              report figures
│   ├── tables/               report tables (.tex)
│   ├── raw/                  evaluation CSVs and training curves (gitignored)
│   └── models/               trained models (gitignored)
├── scenarios/                demand generator and route files
├── scripts/                  run_experiment, run_baselines, run_grid_batch.sh,
│                             aggregate_results, aggregate_independent, plot_train_curves,
│                             ablation_table, queue_heatmaps, robustness and sample-efficiency
├── src/
│   ├── agents/               shared, coordinated and independent PPO, independent DQN
│   ├── baselines/            fixed-time, max-pressure, independent Q-learning
│   ├── envs/                 make_env, neighbor graph, coordination wrappers
│   ├── evaluation/           metrics, statistics, plot style
│   └── utils/                config loading
└── tests/                    pytest suite (SUMO tests marked `sumo`)
```

## Credits

- [sumo-rl](https://github.com/LucasAlegre/sumo-rl) by Lucas N. Alegre provides the SUMO and PettingZoo environment and the 4x4 grid network we build on. We import it and do not copy its source.
- [RESCO](https://github.com/Pi-Star-Lab/RESCO) (Ault and Sharon, "Reinforcement Learning Benchmarks for Traffic Signal Control", NeurIPS 2021 Datasets and Benchmarks) supplies the benchmark networks that ship with sumo-rl.
- Simulation: [Eclipse SUMO](https://eclipse.dev/sumo/). Training: Stable-Baselines3, PettingZoo and SuperSuit.
