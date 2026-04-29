#!/bin/bash

set -euo pipefail
set -x

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3,4,5,6}
export ROLLOUT_NUMBER=${ROLLOUT_NUMBER:-12}
export GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-64}
export ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-512}
export TRAIN_EPOCHS=${TRAIN_EPOCHS:-10}
export DATASET_NAME=hv_avsd_nonclassic
export TRAIN_FILES=${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/processed_datasets/hv_avsd_nonclassic_gold_metrics_newextbjfc_301_zzd_xbfn/hf_rl_style_parquet@train
export VAL_FILES=${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/processed_datasets/hv_avsd_nonclassic_gold_metrics_newextbjfc_301_zzd_xbfn/hf_rl_style_parquet@test
export MODEL_PATH=${CHDFM_REPO_ROOT}/frameworks/llamafactory/saves/qwen3-vl-chd/full/gold_metrics_newextbjfc_301_zzd_xbfn_sft/hv_avsd_nonclassic_visual_backbone_only_5epoch/checkpoint-695
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3_vl_4b_hv_avsd_nonclassic_math_grpo_sft_vbo_e5_gbs${GLOBAL_BATCH_SIZE}_r${ROLLOUT_NUMBER}_e${TRAIN_EPOCHS}}

bash "${SCRIPT_DIR}/qwen3_vl_chd_grpo_4gpu_math_template.sh"
