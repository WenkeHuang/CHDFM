#!/bin/bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"

export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-fork}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-1}"

PYTHON_BIN="${PYTHON_BIN:-${CHDFM_EASYR1_PYTHON:-python}}"
DATA_ROOT="${DATA_ROOT:-${CHDFM_DATA_ROOT}}"

TASK_NAME="${TASK_NAME:-Qwen3-VL-4B-Instruct_8_grpo_chd_hv_avsd_nonclassic_chd_v18_4gpu_visual_backbone_only}"
HF_MODEL_PATH="${HF_MODEL_PATH:-${CHDFM_REPO_ROOT}/frameworks/easyr1/checkpoints/${TASK_NAME}/global_step_40/actor/huggingface}"

CHD_DATASET_ROOT="${CHD_DATASET_ROOT:-${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/processed_datasets/hv_avsd_nonclassic_gold_metrics_newextbjfc_301_zzd_xbfn}"
TEST_DATA_PATH="${TEST_DATA_PATH:-${CHD_DATASET_ROOT}/hf_rl_style/test}"
OOD_DATA_PATH="${OOD_DATA_PATH:-${CHD_DATASET_ROOT}/hf_rl_style/ood}"

RESULTS_BASE="${RESULTS_BASE:-${CHDFM_REPO_ROOT}/frameworks/easyr1/eval/grpo/${TASK_NAME}/default}"

TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-4}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.7}"
EVAL_THREADS="${EVAL_THREADS:-24}"
MAX_TOKENS="${MAX_TOKENS:-256}"
MIN_PIXELS="${MIN_PIXELS:-262144}"
MAX_PIXELS="${MAX_PIXELS:-4194304}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
TEMPERATURE="${TEMPERATURE:-0.0}"
TOP_P="${TOP_P:-1.0}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.0}"
RUN_TEST="${RUN_TEST:-1}"
RUN_OOD="${RUN_OOD:-1}"

if [[ -z "${SYSTEM_PROMPT:-}" ]]; then
    SYSTEM_PROMPT='You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The reasoning process MUST BE enclosed within <thinking> </thinking> tags. The final answer MUST BE put in \boxed{}.'
fi

echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "TASK_NAME=${TASK_NAME}"
echo "HF_MODEL_PATH=${HF_MODEL_PATH}"
echo "TEST_DATA_PATH=${TEST_DATA_PATH}"
echo "OOD_DATA_PATH=${OOD_DATA_PATH}"
echo "RESULTS_BASE=${RESULTS_BASE}"
echo "TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE}"
echo "GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION}"
echo "TEMPERATURE=${TEMPERATURE}"

cd "${SCRIPT_DIR}"

run_eval() {
    local split_name="$1"
    local split_path="$2"
    local output_dir="${RESULTS_BASE}/${split_name}"

    mkdir -p "${output_dir}"

    echo "===== Running ${split_name} evaluation ====="
    echo "data=${split_path}"
    echo "output=${output_dir}"

    "${PYTHON_BIN}" main.py \
        --model "${HF_MODEL_PATH}" \
        --output-dir "${output_dir}" \
        --data-path "${DATA_ROOT}" \
        --datasets chd \
        --chd-data-path "${split_path}" \
        --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
        --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
        --system-prompt "${SYSTEM_PROMPT}" \
        --min-pixels "${MIN_PIXELS}" \
        --max-pixels "${MAX_PIXELS}" \
        --max-model-len "${MAX_MODEL_LEN}" \
        --max-tokens "${MAX_TOKENS}" \
        --temperature "${TEMPERATURE}" \
        --top-p "${TOP_P}" \
        --repetition-penalty "${REPETITION_PENALTY}" \
        --eval-threads "${EVAL_THREADS}"
}

if [[ "${RUN_TEST}" == "1" ]]; then
    run_eval "test" "${TEST_DATA_PATH}"
fi

if [[ "${RUN_OOD}" == "1" ]]; then
    run_eval "ood" "${OOD_DATA_PATH}"
fi
