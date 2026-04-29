#!/usr/bin/env bash
set -euo pipefail

LLAMA_SFT_BIN="${CHDFM_LLAMAFACTORY_BIN}"

GPU_SET="${1:-}"
if [[ -z "${GPU_SET}" ]]; then
  GPU_SET=$("${LLAMA_SFT_BIN}/python" scripts/chd_pick_idle_gpus.py --num-gpus 4)
fi

set +u
source ${CONDA_SH:-/path/to/conda.sh}
conda activate llama_sft
set -u
export PATH="${LLAMA_SFT_BIN}:${PATH}"
export PYTHONPATH=src
export FORCE_TORCHRUN=1
export CUDA_VISIBLE_DEVICES="${GPU_SET}"

TEST_JSONL="${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_70_30_sft/test.jsonl"
OOD_JSONL="${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_70_30_sft/ood.jsonl"

CONFIGS=(
  "examples/train_full/qwen3vl_chd_fullft_baseline.yaml"
  "examples/train_full/qwen3vl_chd_fullft_class_quota.yaml"
  "examples/train_full/qwen3vl_chd_fullft_weighted_sampler.yaml"
  "examples/train_full/qwen3vl_chd_fullft_difficulty_sampler.yaml"
)

for cfg in "${CONFIGS[@]}"; do
  ts=$(date '+%Y%m%d_%H%M%S')
  name=$(basename "${cfg}" .yaml)
  log_path="logs/${ts}_${name}.log"
  echo "[$(date '+%F %T')] START ${name} GPUs=${CUDA_VISIBLE_DEVICES}" | tee -a "${log_path}"
  "${LLAMA_SFT_BIN}/llamafactory-cli" train "${cfg}" 2>&1 | tee -a "${log_path}"
  output_dir=$("${LLAMA_SFT_BIN}/python" - <<PY
import yaml
with open('${cfg}', 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)
print(cfg['output_dir'])
PY
)
  "${LLAMA_SFT_BIN}/python" scripts/chd_eval_epoch_checkpoints.py \
    --train-output-dir "${output_dir}" \
    --test-jsonl "${TEST_JSONL}" \
    --ood-jsonl "${OOD_JSONL}" \
    --delete-checkpoints 2>&1 | tee -a "${log_path}"
  echo "[$(date '+%F %T')] DONE ${name}" | tee -a "${log_path}"
done
