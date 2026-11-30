#!/usr/bin/env bash
# Train shared PPO and the three coordinated ablations on grid4x4.
# EPISODES overrides the 100-episode default. A run is skipped when its model zip exists.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export LIBSUMO_AS_TRACI=1
EPISODES="${EPISODES:-100}"
mkdir -p hpc/logs

model_file() {
  local method="$1"
  local seed="$2"
  python - "$method" "$seed" <<'PY'
import sys

from src.agents.coordinated_ppo import ablation_settings, model_path as coordinated_model_path
from src.agents.shared_ppo import model_path as shared_model_path

method = sys.argv[1]
seed = int(sys.argv[2])
scenario = "grid4x4"
if method == "shared_ppo":
    print(shared_model_path(scenario, seed))
else:
    neighbor_obs, alpha = ablation_settings(method)
    print(coordinated_model_path(scenario, seed, neighbor_obs, alpha))
PY
}

for method in shared_ppo coordinated_ppo obs_only reward_only; do
  for seed in 0 1 2; do
    log="hpc/logs/${method}_grid4x4_seed${seed}.log"
    model="$(model_file "$method" "$seed")"
    if [[ -f "$model" ]]; then
      echo "${method} seed ${seed}: skip, model exists (${model})"
      continue
    fi
    echo "${method} seed ${seed}: start, episodes=${EPISODES}, log=${log}"
    start=$(date +%s)
    set +e
    python scripts/run_experiment.py \
      --method "$method" \
      --scenario grid4x4 \
      --demand default \
      --seed "$seed" \
      --episodes "$EPISODES" \
      >"$log" 2>&1
    status=$?
    set -e
    elapsed=$(( $(date +%s) - start ))
    echo "${method} seed ${seed}: ${elapsed}s, exit ${status}"
    if [[ "$status" -ne 0 ]]; then
      exit "$status"
    fi
  done
done
