#!/bin/bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,2,3,4}"

STEP="${STEP:-40}"
TASK_NAME="${TASK_NAME:-qwen3_vl_4b_hv_avsd_nonclassic_chd_v21_sft_vbo_e5_gbs64_r8_e10_w118}"
HF_MODEL_PATH="${HF_MODEL_PATH:-${CHDFM_REPO_ROOT}/frameworks/easyr1/checkpoints/${TASK_NAME}/global_step_${STEP}/actor/huggingface}"
RESULTS_BASE="${RESULTS_BASE:-${CHDFM_REPO_ROOT}/frameworks/easyr1/eval/grpo/hv_avsd_nonclassic_chd_v21_sft_vbo_e5_step${STEP}/temp0.5_max1024}"

SYSTEM_PROMPT="${SYSTEM_PROMPT:-You should FIRST perform a concept-level diagnostic assessment based on the color Doppler echocardiography image and identify the following three cardiac concepts: Chamber Number in {4, 3, 2, 1}, Flow Number in {Two, Single}, Flow Pattern in {Equal, Unequal}. Use the following gold-standard rule-of-thumb constraints as strong guidance when making final decisions unless the visual evidence clearly contradicts them: Normal requires Chamber Number=4, Flow Number=Two, Flow Pattern=Equal. If Flow Number=Single, predict from {Functional Single Ventricle, Atrioventricular Septal Defect}; if Chamber Number in {3,4}, favor Atrioventricular Septal Defect; if Chamber Number in {1,2}, favor Functional Single Ventricle. If Flow Number=Two, predict from {Hypoplastic Ventricles, Normal}; if Flow Pattern=Unequal, favor Hypoplastic Ventricles; if Flow Pattern=Equal, favor Normal. The output format MUST be exactly: <concept_thinking>...</concept_thinking><chamber_num>4|3|2|1</chamber_num><flow_num>Two|Single</flow_num><flow_pattern>Equal|Unequal</flow_pattern><answer>Normal|Functional Single Ventricle|Atrioventricular Septal Defect|Hypoplastic Ventricles</answer>}"

cd "${PROJECT_ROOT}"
TASK_NAME="${TASK_NAME}" \
HF_MODEL_PATH="${HF_MODEL_PATH}" \
RESULTS_BASE="${RESULTS_BASE}" \
SYSTEM_PROMPT="${SYSTEM_PROMPT}" \
TEMPERATURE="${TEMPERATURE:-0.5}" \
TOP_P="${TOP_P:-1.0}" \
MAX_TOKENS="${MAX_TOKENS:-1024}" \
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-4}" \
RUN_TEST="${RUN_TEST:-1}" \
RUN_OOD="${RUN_OOD:-1}" \
bash "${SCRIPT_DIR}/example_eval.sh"

${CHDFM_EASYR1_PYTHON:-python} \
    "${SCRIPT_DIR}/summarize_chd_eval.py" \
    --base-dir "${RESULTS_BASE}"
