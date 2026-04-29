#!/bin/bash

set -euo pipefail
set -x

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3,4,5,6}
export ROLLOUT_NUMBER=${ROLLOUT_NUMBER:-12}
export GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-64}
export ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-512}
export TRAIN_EPOCHS=${TRAIN_EPOCHS:-10}
export DATASET_NAME=${DATASET_NAME:-hv_avsd_nonclassic_gold_metrics}
export TRAIN_FILES=${TRAIN_FILES:-${CHDFM_DATA_ROOT}/processed_datasets/${DATASET_NAME}/hf_rl_style_parquet@train}
export VAL_FILES=${VAL_FILES:-${CHDFM_DATA_ROOT}/processed_datasets/${DATASET_NAME}/hf_rl_style_parquet@test}
export MODEL_PATH=${MODEL_PATH:-${CHDFM_SFT_OUTPUT_ROOT:-${CHDFM_REPO_ROOT}/outputs/sft}/qwen3vl4b_visual_backbone_only_epoch5}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3_vl_4b_hv_avsd_nonclassic_math_grpo_sft_vbo_e5_gbs${GLOBAL_BATCH_SIZE}_r${ROLLOUT_NUMBER}_e${TRAIN_EPOCHS}}

bash "${SCRIPT_DIR}/run_grpo_math_template.sh"
