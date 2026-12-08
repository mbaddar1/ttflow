#!/usr/bin/env bash
# NN expressiveness sweep: train the NN vector-field model (vt_trainer.py) on the
# many-well dim-8 snapshot for each hidden dim, N_RUNS times per hidden dim
# (independent runs: training is unseeded, so each run gets a different init/shuffle).
# Loop order is run -> depth -> hidden dim, so if the sweep is stopped early every config
# still has the same number of finished runs.
# All console output goes to logs/experiment_nn_expressiveness_<TIMESTAMP>.log (and is shown live).
#
# Usage (from anywhere):
#   scripts/experiment_nn_expressiveness.sh [extra args passed to vt_trainer.py...]
#
# Environment overrides:
#   N_RUNS=5                                   # runs per hidden dim (default 5)
#   HIDDEN_DIMS="32 64 128 256 512"            # widths to sweep
#   NN_DEPTHS="2"                              # network depth(s) to sweep (default 2)
#   OUTPUT_MODEL_DIR=models/experimental/...   # where the model artifacts go
#                                              # (default: models/experimental/nn_expressiveness_depth_<D>)
#   PYTHON=/path/to/python                     # default .venv/bin/python

set -uo pipefail

EXTRA_ARGS=("$@")

# Repo root = parent dir of this script's folder
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT" || exit 1

PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
DATA_SNAPSHOT="data-snapshots/experimental/data_snapshot_many_well_data_dim_8_many_well_dim_8_n_train_500000_n_test_200000_n_eval_200000_timestamp_2026-11-18T20:31:13.605688.pkl"
read -r -a HIDDEN_DIMS <<< "${HIDDEN_DIMS:-32 64 128 256 512}"
N_RUNS="${N_RUNS:-5}"
read -r -a NN_DEPTHS <<< "${NN_DEPTHS:-${NN_DEPTH:-2}}"

if [[ ! -f "$DATA_SNAPSHOT" ]]; then
    echo "Data snapshot not found: $DATA_SNAPSHOT (paths are relative to $REPO_ROOT)" >&2
    exit 1
fi

mkdir -p logs
LOG_FILE="logs/experiment_nn_expressiveness_$(date +%Y-%m-%dT%H-%M-%S).log"

# Send everything below (stdout + stderr) to the console and the log file
exec > >(tee -a "$LOG_FILE") 2>&1

TOTAL=$(( N_RUNS * ${#NN_DEPTHS[@]} * ${#HIDDEN_DIMS[@]} ))
echo "Data snapshot: $DATA_SNAPSHOT"
echo "Hidden dims:   ${HIDDEN_DIMS[*]}"
echo "Depths:        ${NN_DEPTHS[*]}"
echo "Runs per cfg:  $N_RUNS   (total $TOTAL trainings)"
echo "Models dir:    ${OUTPUT_MODEL_DIR:-models/experimental/nn_expressiveness_depth_<D>}"
echo "Log:           $LOG_FILE"

FAILED=()
k=0
for RUN in $(seq 1 "$N_RUNS"); do
  for NN_DEPTH in "${NN_DEPTHS[@]}"; do
    MODEL_DIR="${OUTPUT_MODEL_DIR:-models/experimental/nn_expressiveness_depth_${NN_DEPTH}}"
    mkdir -p "$MODEL_DIR"
    for HD in "${HIDDEN_DIMS[@]}"; do
        k=$((k + 1))
        echo
        echo "=================================================================="
        echo " [$k/$TOTAL] run = $RUN/$N_RUNS   nn-hidden-dim = $HD   depth = $NN_DEPTH   ($(date))"
        echo "=================================================================="
        if ! "$PYTHON" -m ttflow.training.nn.vt_trainer \
            --data-snapshot-filepath "$DATA_SNAPSHOT" \
            --vt-model "nn" \
            --vt-opt "adam" \
            --trajectory-model "global" \
            --prior "gaussian" \
            --reflow-iterations 0 \
            --nn-hidden-dim "$HD" \
            --nn-depth "$NN_DEPTH" \
            --output-model-dir "$MODEL_DIR" \
            "${EXTRA_ARGS[@]}"; then
            echo "!!! Run $RUN with nn-hidden-dim=$HD depth=$NN_DEPTH FAILED"
            FAILED+=("run${RUN}/d${NN_DEPTH}/hd${HD}")
        fi
    done
  done
done

echo
echo "Sweep finished at $(date)"
if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "Failed runs: ${FAILED[*]}"
    exit 1
fi
echo "All $TOTAL runs succeeded."
