#!/bin/bash

# 用法示例:
# CUDA_VISIBLE_DEVICES=0,1,2,3 \
# DATASET_NAME=hv_avsd_nonclassic \
# TRAIN_FILES=${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/processed_datasets/hv_avsd_nonclassic_gold_metrics_newextbjfc_301_zzd_xbfn/hf_rl_style_parquet@train \
# VAL_FILES=${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/processed_datasets/hv_avsd_nonclassic_gold_metrics_newextbjfc_301_zzd_xbfn/hf_rl_style_parquet@test \
# MODEL_PATH=${CHDFM_MODEL_ROOT}/Qwen3-VL-4B-Instruct \
# EXPERIMENT_NAME=qwen3_vl_4b_hv_avsd_nonclassic_math_grpo_vanilla \
# bash examples/qwen3_vl_chd_grpo_4gpu_math_template.sh

set -euo pipefail
set -x

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../.." PROJECT_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)PROJECT_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd) pwd)
cd "${PROJECT_ROOT}"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
export VLLM_WORKER_MULTIPROC_METHOD=${VLLM_WORKER_MULTIPROC_METHOD:-fork}
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}
export NCCL_SHM_DISABLE=${NCCL_SHM_DISABLE:-1}

PYTHON_BIN=${PYTHON_BIN:-${CHDFM_EASYR1_PYTHON:-python}}
MODEL_NAME=${MODEL_NAME:-Qwen3-VL-4B-Instruct}
MODEL_PATH=${MODEL_PATH:-${CHDFM_MODEL_ROOT}/Qwen3-VL-4B-Instruct}
TOKENIZER_PATH=${TOKENIZER_PATH:-${CHDFM_MODEL_ROOT}/${MODEL_NAME}}
FORMAT_PROMPT=${FORMAT_PROMPT:-examples/format_prompt/math.jinja}
REWARD_FUNCTION=${REWARD_FUNCTION:-examples/reward_function/math.py:compute_score}

DATASET_NAME=${DATASET_NAME:-hv_avsd_nonclassic}
TRAIN_FILES=${TRAIN_FILES:-${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/processed_datasets/${DATASET_NAME}_gold_metrics_newextbjfc_301_zzd_xbfn/hf_rl_style_parquet@train}
VAL_FILES=${VAL_FILES:-${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/processed_datasets/${DATASET_NAME}_gold_metrics_newextbjfc_301_zzd_xbfn/hf_rl_style_parquet@test}

ROLLOUT_NUMBER=${ROLLOUT_NUMBER:-8}
TRAIN_EPOCHS=${TRAIN_EPOCHS:-10}
ADV_ESTIMATOR=${ADV_ESTIMATOR:-grpo}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-64}
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-$((GLOBAL_BATCH_SIZE * ROLLOUT_NUMBER))}
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.20}

# 4 卡时保持每卡 8 个 sample 做 experience/update，整体 batch 和你当前口径一致。
MICRO_BATCH_UPDATE=${MICRO_BATCH_UPDATE:-8}
MICRO_BATCH_EXPERIENCE=${MICRO_BATCH_EXPERIENCE:-8}
MINI_ROLLOUT_BATCH_SIZE=${MINI_ROLLOUT_BATCH_SIZE:-}
CLIP_RATIO_LOW=${CLIP_RATIO_LOW:-}
CLIP_RATIO_HIGH=${CLIP_RATIO_HIGH:-}
CLIP_RATIO_DUAL=${CLIP_RATIO_DUAL:-}
DISABLE_KL=${DISABLE_KL:-false}
ONLINE_FILTERING=${ONLINE_FILTERING:-false}
FILTER_KEY=${FILTER_KEY:-overall}
FILTER_LOW=${FILTER_LOW:-0.01}
FILTER_HIGH=${FILTER_HIGH:-0.99}

EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3_vl_4b_${DATASET_NAME}_${ADV_ESTIMATOR}_math_4gpu_gbs${GLOBAL_BATCH_SIZE}_r${ROLLOUT_NUMBER}_e${TRAIN_EPOCHS}}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-${CHDFM_REPO_ROOT}/frameworks/easyr1/checkpoints/${EXPERIMENT_NAME}}
LOAD_CHECKPOINT_PATH=${LOAD_CHECKPOINT_PATH:-}

CMD=(
    "${PYTHON_BIN}" -m verl.trainer.main
    config=examples/config.yaml
    data.train_files=${TRAIN_FILES}
    data.val_files=${VAL_FILES}
    data.format_prompt=${FORMAT_PROMPT}
    worker.actor.model.model_path=${MODEL_PATH}
    worker.actor.model.tokenizer_path=${TOKENIZER_PATH}
    worker.actor.model.trust_remote_code=true
    data.rollout_batch_size=${ROLLOUT_BATCH_SIZE}
    worker.actor.global_batch_size=${GLOBAL_BATCH_SIZE}
    worker.actor.micro_batch_size_per_device_for_update=${MICRO_BATCH_UPDATE}
    worker.actor.micro_batch_size_per_device_for_experience=${MICRO_BATCH_EXPERIENCE}
    worker.rollout.n=${ROLLOUT_NUMBER}
    worker.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION}
    worker.rollout.tensor_parallel_size=1
    worker.reward.reward_function=${REWARD_FUNCTION}
    algorithm.adv_estimator=${ADV_ESTIMATOR}
    algorithm.disable_kl=${DISABLE_KL}
    algorithm.online_filtering=${ONLINE_FILTERING}
    algorithm.filter_key=${FILTER_KEY}
    algorithm.filter_low=${FILTER_LOW}
    algorithm.filter_high=${FILTER_HIGH}
    trainer.n_gpus_per_node=4
    trainer.total_epochs=${TRAIN_EPOCHS}
    trainer.experiment_name=${EXPERIMENT_NAME}
    trainer.save_checkpoint_path=${CHECKPOINT_PATH}
)

if [[ -n "${MINI_ROLLOUT_BATCH_SIZE}" ]]; then
    CMD+=(data.mini_rollout_batch_size=${MINI_ROLLOUT_BATCH_SIZE})
fi

if [[ -n "${CLIP_RATIO_LOW}" ]]; then
    CMD+=(worker.actor.clip_ratio_low=${CLIP_RATIO_LOW})
fi

if [[ -n "${CLIP_RATIO_HIGH}" ]]; then
    CMD+=(worker.actor.clip_ratio_high=${CLIP_RATIO_HIGH})
fi

if [[ -n "${CLIP_RATIO_DUAL}" ]]; then
    CMD+=(worker.actor.clip_ratio_dual=${CLIP_RATIO_DUAL})
fi

if [[ -n "${LOAD_CHECKPOINT_PATH}" ]]; then
    CMD+=(trainer.load_checkpoint_path=${LOAD_CHECKPOINT_PATH})
fi

"${CMD[@]}"
