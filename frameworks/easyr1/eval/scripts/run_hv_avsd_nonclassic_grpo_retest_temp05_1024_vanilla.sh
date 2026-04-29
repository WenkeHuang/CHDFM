#!/bin/bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,2,3,4}"
WAIT_PID="${WAIT_PID:-}"

if [[ -n "${WAIT_PID}" ]]; then
    echo "Waiting for PID ${WAIT_PID} to finish before starting queued evaluations..."
    while kill -0 "${WAIT_PID}" 2>/dev/null; do
        sleep 30
    done
fi

cd "${PROJECT_ROOT}"
TASK_NAME="qwen3_vl_4b_hv_avsd_nonclassic_math_grpo_vanilla_gbs64_r8_e10" \
HF_MODEL_PATH="${CHDFM_REPO_ROOT}/frameworks/easyr1/checkpoints/qwen3_vl_4b_hv_avsd_nonclassic_math_grpo_vanilla_gbs64_r8_e10/global_step_40/actor/huggingface" \
RESULTS_BASE="${CHDFM_REPO_ROOT}/frameworks/easyr1/eval/grpo/hv_avsd_nonclassic_math_vanilla_step40/temp0.5_max1024" \
TEMPERATURE=0.5 \
TOP_P=1.0 \
MAX_TOKENS=1024 \
TENSOR_PARALLEL_SIZE=4 \
RUN_TEST=1 \
RUN_OOD=1 \
bash "${SCRIPT_DIR}/example_eval.sh"

${CHDFM_EASYR1_PYTHON:-python} \
    "${SCRIPT_DIR}/summarize_chd_eval.py" \
    --base-dir "${CHDFM_REPO_ROOT}/frameworks/easyr1/eval/grpo/hv_avsd_nonclassic_math_vanilla_step40/temp0.5_max1024"
