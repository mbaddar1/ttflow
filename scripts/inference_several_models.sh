#!/usr/bin/env bash
# Run inference_and_evaluation.py on several VT model artifacts, one after another,
# with the same ODE solver (dopri8 by default). All console output goes to
# logs/inference_several_models_<TIMESTAMP>.log (and is shown live).
#
# Usage (from anywhere):
#   scripts/inference_several_models.sh                      # the default MODELS list below
#   scripts/inference_several_models.sh m1.pkl m2.pkl ...    # your own list of models
#
# Environment overrides:
#   SOLVER=rk4 scripts/inference_several_models.sh           # euler | rk4 | dopri8 (default dopri8)
#   PYTHON=/path/to/python                                   # default .venv/bin/python
#   LOG_FILE=logs/my_run.log                                 # single log file for all models (appended)

set -uo pipefail

# Repo root = parent dir of this script's folder
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT" || exit 1

# Default: the NN expressiveness sweep models (hidden dim 32..512), trained 2026-11-25
DEFAULT_MODELS=(
    "models/experimental/vt_dataset_many_well_data_params_many_well_total_data_dim_8_many_well_dim_8_trajectory_model_global_func_model_nn_model_hyperparams_hidden_dim_32_depth_2_opt_adam_nn_hidden_dim_32_timestamp_2026-11-25T19:31:01.340594.pkl"
    "models/experimental/vt_dataset_many_well_data_params_many_well_total_data_dim_8_many_well_dim_8_trajectory_model_global_func_model_nn_model_hyperparams_hidden_dim_64_depth_2_opt_adam_nn_hidden_dim_64_timestamp_2026-11-25T19:48:07.019652.pkl"
    "models/experimental/vt_dataset_many_well_data_params_many_well_total_data_dim_8_many_well_dim_8_trajectory_model_global_func_model_nn_model_hyperparams_hidden_dim_128_depth_2_opt_adam_nn_hidden_dim_128_timestamp_2026-11-25T20:05:01.765689.pkl"
    "models/experimental/vt_dataset_many_well_data_params_many_well_total_data_dim_8_many_well_dim_8_trajectory_model_global_func_model_nn_model_hyperparams_hidden_dim_256_depth_2_opt_adam_nn_hidden_dim_256_timestamp_2026-11-25T20:22:00.316077.pkl"
    "models/experimental/vt_dataset_many_well_data_params_many_well_total_data_dim_8_many_well_dim_8_trajectory_model_global_func_model_nn_model_hyperparams_hidden_dim_512_depth_2_opt_adam_nn_hidden_dim_512_timestamp_2026-11-25T20:38:59.242199.pkl"
)

if [[ $# -gt 0 ]]; then
    MODELS=("$@")
else
    MODELS=("${DEFAULT_MODELS[@]}")
fi

PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
SOLVER="${SOLVER:-dopri8}"

# Fail fast if any model is missing
for m in "${MODELS[@]}"; do
    if [[ ! -f "$m" ]]; then
        echo "VT artifact not found: $m (paths are relative to $REPO_ROOT)" >&2
        exit 1
    fi
done

mkdir -p logs
LOG_FILE="${LOG_FILE:-logs/inference_several_models_$(date +%Y-%m-%dT%H-%M-%S).log}"

# Send everything below (stdout + stderr) to the console and the log file
exec > >(tee -a "$LOG_FILE") 2>&1

echo "Solver: $SOLVER"
echo "Models: ${#MODELS[@]}"
echo "Log:    $LOG_FILE"

SUCCESS_MSG="Inference and evaluation process finished successfully!"
SUMMARY=()
FAILED=0
NOTE_EXIT=0
for i in "${!MODELS[@]}"; do
    m="${MODELS[$i]}"
    echo
    echo "=================================================================="
    echo " [$((i + 1))/${#MODELS[@]}] $(basename "$m")   ($(date))"
    echo "=================================================================="
    start=$(date +%s)
    RUN_OUT="$(mktemp)"
    PYTHONPATH="$REPO_ROOT" "$PYTHON" ttflow/inference/inference_and_evaluation.py \
        --vt-artifact-file-path "$m" \
        --ode-solver-method "$SOLVER" 2>&1 | tee "$RUN_OUT"
    rc=${PIPESTATUS[0]}
    # Success = the script's own success message. The exit code alone is not reliable:
    # the process segfaults during interpreter shutdown (exit 139) after finishing.
    if grep -q "$SUCCESS_MSG" "$RUN_OUT"; then
        if [[ $rc -eq 0 ]]; then status="OK    "; else status="OK*   "; NOTE_EXIT=1; fi
    else
        status="FAILED"
        FAILED=$((FAILED + 1))
    fi
    rm -f "$RUN_OUT"
    SUMMARY+=("$status exit=$rc time=$(( $(date +%s) - start ))s  $(basename "$m")")
done

echo
echo "==================== summary ===================="
printf '%s\n' "${SUMMARY[@]}"
[[ $NOTE_EXIT -eq 1 ]] && echo "(OK* = success message printed, but the process exited non-zero afterwards, e.g. segfault at shutdown)"
echo "Finished at $(date): $(( ${#MODELS[@]} - FAILED ))/${#MODELS[@]} succeeded"
[[ $FAILED -eq 0 ]]
