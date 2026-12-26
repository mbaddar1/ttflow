#!/usr/bin/env bash
# Smaller-student reflow experiment (fixed teacher).
#
# Question: how does 2-RecFlow quality change as the student network gets narrower,
# when the teacher (and so the reflow couplings) stays fixed?
#
# 1. Training: for each width in WIDTHS, N_RUNS students are trained with vt_trainer's
#    fixed-teacher mode (--teacher-artifact-path, see its module docstring). The teacher
#    couplings are generated once with COUPLING_SOLVER and cached in COUPLINGS_FILE, so every
#    student trains on exactly the same couplings. Uses scripts/experiment_nn_expressiveness.sh.
# 2. Inference: dopri8 inference + Sinkhorn evaluation on every student, all output in
#    INFERENCE_LOG (scripts/inference_several_models.sh).
#
# Usage (from anywhere):
#   scripts/experiment_smaller_student.sh
#
# Environment overrides:
#   TEACHER=...            1-RecFlow teacher artifact (default: median-Sinkhorn width-256/depth-2 run of Exp. 4)
#   WIDTHS="256 128 64 32 16"
#   DEPTH=2
#   N_RUNS=5
#   COUPLING_SOLVER=dopri8  solver used by the teacher to generate the couplings
#   INFERENCE_SOLVER=dopri8
#   OUT_DIR=models/experimental/smaller_student_teacher_w256_d2
#   SKIP_TRAINING=1        only run inference on the students already in OUT_DIR

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT" || exit 1

TEACHER="${TEACHER:-models/experimental/nn_expressiveness_depth_2/vt_dataset_many_well_data_params_many_well_total_data_dim_8_many_well_dim_8_trajectory_model_global_func_model_nn_model_hyperparams_hidden_dim_256_depth_2_opt_adam_nn_hidden_dim_256_timestamp_2026-11-26T15:01:07.764511.pkl}"
WIDTHS="${WIDTHS:-256 128 64 32 16}"
DEPTH="${DEPTH:-2}"
N_RUNS="${N_RUNS:-5}"
COUPLING_SOLVER="${COUPLING_SOLVER:-dopri8}"
INFERENCE_SOLVER="${INFERENCE_SOLVER:-dopri8}"
OUT_DIR="${OUT_DIR:-models/experimental/smaller_student_teacher_w256_d2}"
COUPLINGS_FILE="$OUT_DIR/teacher_couplings_${COUPLING_SOLVER}.pkl"
TS="$(date +%Y-%m-%dT%H-%M-%S)"
INFERENCE_LOG="logs/inference_eval_smaller_student_${TS}.log"

[[ -f "$TEACHER" ]] || { echo "Teacher not found: $TEACHER" >&2; exit 1; }
mkdir -p "$OUT_DIR" logs

echo "Teacher:          $TEACHER"
echo "Student widths:   $WIDTHS (depth $DEPTH), $N_RUNS runs each"
echo "Coupling solver:  $COUPLING_SOLVER   (cache: $COUPLINGS_FILE)"
echo "Models dir:       $OUT_DIR"

# ---- 1. training ----
if [[ "${SKIP_TRAINING:-0}" != "1" ]]; then
    N_RUNS="$N_RUNS" HIDDEN_DIMS="$WIDTHS" NN_DEPTHS="$DEPTH" OUTPUT_MODEL_DIR="$OUT_DIR" \
        scripts/experiment_nn_expressiveness.sh \
        --teacher-artifact-path "$TEACHER" \
        --ode-solver-method "$COUPLING_SOLVER" \
        --reflow-couplings-file "$COUPLINGS_FILE"
    echo "Training finished with exit code $? at $(date)"
fi

# ---- 2. inference ----
mapfile -t STUDENTS < <(ls "$OUT_DIR"/vt_*student_reflows_*.pkl 2>/dev/null | sort)
if [[ ${#STUDENTS[@]} -eq 0 ]]; then
    echo "No student models found in $OUT_DIR" >&2
    exit 1
fi
echo "Running $INFERENCE_SOLVER inference on ${#STUDENTS[@]} students -> $INFERENCE_LOG"
SOLVER="$INFERENCE_SOLVER" LOG_FILE="$INFERENCE_LOG" scripts/inference_several_models.sh "${STUDENTS[@]}"
echo "All done at $(date). Inference log: $INFERENCE_LOG"
