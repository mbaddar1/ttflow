#!/usr/bin/env bash
# Experiment 6: how does the number of inference (ODE) steps affect sample quality,
# for 1-RecFlow vs 2-RecFlow, on many-well d/d for d in DIMS (default 4 8 16)?
#
# Per dimension d:
#   * 1-RecFlow model: width 256, depth 2 (the best configuration from Experiment 4).
#       d = 8 reuses the Experiment 5 teacher (median Experiment 4 run). Other d: trained here (one run).
#   * 2-RecFlow model: width 256, depth 2 student trained with vt_trainer's fixed-teacher mode on the
#       1-RecFlow model's dopri8 couplings. d = 8 reuses the median width-256 student of Experiment 5.
#   * Inference: euler with STEPS solver steps (n_time_points = steps + 1), plus one dopri8 reference run,
#       all with --skip-figures. Everything goes to one log, one header line per run:
#       "### run d=<d> model=<1-RF|2-RF> solver=<solver> steps=<steps> artifact=<path>"
#
# Usage (from anywhere):
#   scripts/experiment_inference_steps.sh
#
# Environment overrides:
#   DIMS="4 8 16"
#   STEPS="2 4 8 16 32 64 128 256 512 1024"
#   SKIP_TRAINING=1        reuse models already in models/experimental/inference_steps/
#   PYTHON=/path/to/python

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT" || exit 1

PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
read -r -a DIMS <<< "${DIMS:-4 8 16}"
read -r -a STEPS <<< "${STEPS:-2 4 8 16 32 64 128 256 512 1024}"
OUT_ROOT="models/experimental/inference_steps"
TS="$(date +%Y-%m-%dT%H-%M-%S)"
LOG_FILE="logs/experiment_inference_steps_${TS}.log"
SUCCESS_MSG="Inference and evaluation process finished successfully!"

# d = 8 reuses Experiment 5's models
D8_TEACHER="models/experimental/nn_expressiveness_depth_2/vt_dataset_many_well_data_params_many_well_total_data_dim_8_many_well_dim_8_trajectory_model_global_func_model_nn_model_hyperparams_hidden_dim_256_depth_2_opt_adam_nn_hidden_dim_256_timestamp_2026-11-26T15:01:07.764511.pkl"
D8_STUDENT="models/experimental/smaller_student_teacher_w256_d2/vt_dataset_many_well_data_params_many_well_total_data_dim_8_many_well_dim_8_trajectory_model_global_func_model_nn_model_hyperparams_hidden_dim_256_depth_2_student_reflows_1_opt_adam_nn_hidden_dim_256_timestamp_2026-12-13T15:46:54.653706.pkl"

snapshot_for() {  # newest many-well d/d snapshot
    ls -t data-snapshots/experimental/data_snapshot_many_well_data_dim_"$1"_many_well_dim_"$1"_n_train_*.pkl 2>/dev/null | head -1
}
newest() { ls -t "$1"/$2 2>/dev/null | head -1; }

mkdir -p logs
exec > >(tee -a "$LOG_FILE") 2>&1
echo "Dims: ${DIMS[*]}   Euler steps: ${STEPS[*]}   Log: $LOG_FILE"

COMMON=(--vt-model nn --vt-opt adam --trajectory-model global --prior gaussian --nn-hidden-dim 256 --nn-depth 2)
declare -A TEACHER STUDENT
for d in "${DIMS[@]}"; do
    if [[ "$d" == "8" ]]; then
        TEACHER[$d]="$D8_TEACHER"; STUDENT[$d]="$D8_STUDENT"; continue
    fi
    snap="$(snapshot_for "$d")"
    [[ -n "$snap" ]] || { echo "No many-well $d/$d snapshot found" >&2; exit 1; }
    dir="$OUT_ROOT/d${d}"; mkdir -p "$dir/1rf" "$dir/2rf"
    if [[ "${SKIP_TRAINING:-0}" != "1" ]]; then
        echo; echo "=== d=$d: training 1-RecFlow (width 256, depth 2) on $snap  ($(date))"
        "$PYTHON" -m ttflow.training.nn.vt_trainer --data-snapshot-filepath "$snap" "${COMMON[@]}" \
            --reflow-iterations 0 --output-model-dir "$dir/1rf" || { echo "1-RF training failed for d=$d"; exit 1; }
    fi
    TEACHER[$d]="$(newest "$dir/1rf" 'vt_*.pkl')"
    if [[ "${SKIP_TRAINING:-0}" != "1" ]]; then
        echo; echo "=== d=$d: training 2-RecFlow student (width 256, depth 2) from ${TEACHER[$d]}  ($(date))"
        "$PYTHON" -m ttflow.training.nn.vt_trainer --data-snapshot-filepath "$snap" "${COMMON[@]}" \
            --teacher-artifact-path "${TEACHER[$d]}" --ode-solver-method dopri8 \
            --reflow-couplings-file "$dir/teacher_couplings_dopri8.pkl" --output-model-dir "$dir/2rf" \
            || { echo "2-RF training failed for d=$d"; exit 1; }
    fi
    STUDENT[$d]="$(newest "$dir/2rf" 'vt_*student_reflows_*.pkl')"
done

N_OK=0; N_ALL=0; FAILED=()
run_inference() {  # d model solver steps artifact
    local d=$1 model=$2 solver=$3 steps=$4 art=$5 ntp out
    if [[ "$steps" == "adaptive" ]]; then ntp=1000; else ntp=$((steps + 1)); fi
    echo; echo "### run d=$d model=$model solver=$solver steps=$steps artifact=$art  ($(date))"
    out="$(mktemp)"
    PYTHONPATH="$REPO_ROOT" "$PYTHON" ttflow/inference/inference_and_evaluation.py \
        --vt-artifact-file-path "$art" --ode-solver-method "$solver" --n-time-points "$ntp" --skip-figures \
        2>&1 | tee "$out"
    N_ALL=$((N_ALL + 1))
    # success = the script's own message (it may still segfault at interpreter shutdown)
    if grep -q "$SUCCESS_MSG" "$out"; then N_OK=$((N_OK + 1)); else FAILED+=("d=$d $model $solver $steps"); fi
    rm -f "$out"
}

for d in "${DIMS[@]}"; do
    for model in 1-RF 2-RF; do
        if [[ "$model" == "1-RF" ]]; then art="${TEACHER[$d]}"; else art="${STUDENT[$d]}"; fi
        [[ -f "$art" ]] || { echo "Missing $model model for d=$d: $art" >&2; exit 1; }
        for s in "${STEPS[@]}"; do run_inference "$d" "$model" euler "$s" "$art"; done
        run_inference "$d" "$model" dopri8 adaptive "$art"
    done
done

echo; echo "Finished at $(date): $N_OK/$N_ALL inference runs printed the success message"
[[ ${#FAILED[@]} -eq 0 ]] || echo "Failed: ${FAILED[*]}"
