#!/usr/bin/env bash
set -euo pipefail

GPU_CSV="${1:-0,1,2,3}"
ROOT="${CHDFM_REPO_ROOT}/frameworks/easyr1"
PYTHON_BIN="${CHDFM_EASYR1_PYTHON:-python}"
LOG_DIR="${ROOT}/logs/grpo_seq_remaining"
mkdir -p "${LOG_DIR}"

export CUDA_VISIBLE_DEVICES="${GPU_CSV}"
export WANDB_MODE=offline
export VLLM_WORKER_MULTIPROC_METHOD=fork
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_SHM_DISABLE=1
export no_proxy="${no_proxy:-127.0.0.1,localhost}"
export NO_PROXY="${NO_PROXY:-${no_proxy}}"

wait_base_done() {
  while pgrep -f 'Qwen3-VL-4B-Instruct_8_grpo_chd_classic_base_train_gpu0123' >/dev/null 2>&1; do
    echo "[$(date '+%F %T')] waiting current base GRPO on ${GPU_CSV} to finish..."
    sleep 60
  done
}

run_one() {
  local model_path="$1"
  local exp_name="$2"
  local save_path="${ROOT}/checkpoints/${exp_name}"
  local log_path="${LOG_DIR}/${exp_name}.log"

  echo "[$(date '+%F %T')] START ${exp_name}" | tee -a "${log_path}"
  cd "${ROOT}"
  "${PYTHON_BIN}" -m verl.trainer.main \
    config=examples/config.yaml \
    data.train_files=${CHDFM_DATA_ROOT}/chd_mixup_split/hf_chd_datasets/hf_chd_classic_rl_style_parquet@train \
    data.val_files=${CHDFM_DATA_ROOT}/chd_mixup_split/hf_chd_datasets/hf_chd_classic_rl_style_parquet@test \
    worker.actor.model.model_path="${model_path}" \
    worker.actor.model.tokenizer_path="${model_path}" \
    worker.rollout.n=8 \
    algorithm.adv_estimator=grpo \
    trainer.n_gpus_per_node=4 \
    trainer.total_epochs=15 \
    trainer.experiment_name="${exp_name}" \
    trainer.save_checkpoint_path="${save_path}" \
    trainer.logger='["file"]' 2>&1 | tee -a "${log_path}"
  echo "[$(date '+%F %T')] DONE ${exp_name}" | tee -a "${log_path}"
}

wait_base_done

run_one \
  ${CHDFM_REPO_ROOT}/frameworks/easyr1/tmp_models/hv_nonclassic_only_sft145_eval_compat \
  Qwen3-VL-4B-Instruct_8_grpo_chd_classic_sft145_train_gpu0123

run_one \
  ${CHDFM_REPO_ROOT}/frameworks/easyr1/tmp_models/hv_nonclassic_only_sft725_eval_compat \
  Qwen3-VL-4B-Instruct_8_grpo_chd_classic_sft725_train_gpu0123
