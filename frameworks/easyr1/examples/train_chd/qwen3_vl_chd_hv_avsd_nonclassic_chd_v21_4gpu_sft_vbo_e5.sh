#!/bin/bash

set -euo pipefail
set -x

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../.." PROJECT_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)PROJECT_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd) pwd)
cd "${PROJECT_ROOT}"

export WANDB_API_KEY="${WANDB_API_KEY:-}"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
export VLLM_WORKER_MULTIPROC_METHOD=${VLLM_WORKER_MULTIPROC_METHOD:-fork}
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}
export NCCL_SHM_DISABLE=${NCCL_SHM_DISABLE:-1}

PYTHON_BIN=${PYTHON_BIN:-${CHDFM_EASYR1_PYTHON:-python}}
MODEL_NAME=${MODEL_NAME:-Qwen3-VL-4B-Instruct}
MODEL_PATH=${MODEL_PATH:-${CHDFM_REPO_ROOT}/frameworks/llamafactory/saves/qwen3-vl-chd/full/gold_metrics_newextbjfc_301_zzd_xbfn_sft/hv_avsd_nonclassic_visual_backbone_only_5epoch/checkpoint-695}
TOKENIZER_PATH=${TOKENIZER_PATH:-${CHDFM_MODEL_ROOT}/${MODEL_NAME}}

DATASET_NAME=${DATASET_NAME:-hv_avsd_nonclassic}
TRAIN_FILES=${TRAIN_FILES:-${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/processed_datasets/${DATASET_NAME}_gold_metrics_newextbjfc_301_zzd_xbfn/hf_rl_style_parquet@train}
VAL_FILES=${VAL_FILES:-${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/processed_datasets/${DATASET_NAME}_gold_metrics_newextbjfc_301_zzd_xbfn/hf_rl_style_parquet@test}

ROLLOUT_NUMBER=${ROLLOUT_NUMBER:-12}
TRAIN_EPOCHS=${TRAIN_EPOCHS:-10}
ADV_ESTIMATOR=${ADV_ESTIMATOR:-grpo}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-64}
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-512}
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.20}
MICRO_BATCH_UPDATE=${MICRO_BATCH_UPDATE:-8}
MICRO_BATCH_EXPERIENCE=${MICRO_BATCH_EXPERIENCE:-8}

EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3_vl_4b_${DATASET_NAME}_chd_v21_sft_vbo_e5_gbs${GLOBAL_BATCH_SIZE}_r${ROLLOUT_NUMBER}_e${TRAIN_EPOCHS}_w118}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-${CHDFM_REPO_ROOT}/frameworks/easyr1/checkpoints/${EXPERIMENT_NAME}}
LOAD_CHECKPOINT_PATH=${LOAD_CHECKPOINT_PATH:-}

CMD=(
    "${PYTHON_BIN}" -m verl.trainer.main
    config=examples/config.yaml
    data.train_files=${TRAIN_FILES}
    data.val_files=${VAL_FILES}
    data.format_prompt=examples/format_prompt/chd/chd_v21.jinja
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
    worker.reward.reward_function=examples/reward_function/chd/chd_v21.py:compute_score_118
    algorithm.adv_estimator=${ADV_ESTIMATOR}
    trainer.n_gpus_per_node=4
    trainer.total_epochs=${TRAIN_EPOCHS}
    trainer.experiment_name=${EXPERIMENT_NAME}
    trainer.save_checkpoint_path=${CHECKPOINT_PATH}
)

if [[ -n "${LOAD_CHECKPOINT_PATH}" ]]; then
    CMD+=(trainer.load_checkpoint_path=${LOAD_CHECKPOINT_PATH})
fi

"${CMD[@]}"
