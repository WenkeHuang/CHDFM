#!/usr/bin/env bash
set -euo pipefail

ROOT="${CHDFM_REPO_ROOT}/frameworks/llamafactory"
LLAMA_SFT_BIN="${CHDFM_LLAMAFACTORY_BIN}"
PY_BIN="${LLAMA_SFT_BIN}/python"
CLI_BIN="${LLAMA_SFT_BIN}/llamafactory-cli"
CONFIG_ROOT="${ROOT}/examples/train_full/generated_gold_metrics_newextbjfc_301_zzd_xbfn"
SAVE_ROOT="${ROOT}/saves/qwen3-vl-chd/full/gold_metrics_newextbjfc_301_zzd_xbfn_sft_qwen3vl8b"
LOG_ROOT="${ROOT}/logs/gold_metrics_newextbjfc_301_zzd_xbfn_sft_qwen3vl8b"
EVAL_SCRIPT="${ROOT}/scripts/chd_eval_epoch_checkpoints.py"

GPU_SET="${1:-0,2,3,4}"

mkdir -p "${SAVE_ROOT}" "${LOG_ROOT}"

set +u
source ${CONDA_SH:-/path/to/conda.sh}
conda activate llama_sft
set -u
export PATH="${LLAMA_SFT_BIN}:${PATH}"
export PYTHONPATH="${ROOT}/src"
export FORCE_TORCHRUN=1

SUITE_TS="$(date '+%Y%m%d_%H%M%S')"
SUITE_LOG="${LOG_ROOT}/${SUITE_TS}_suite.log"

JOBS=(
  "hv_avsd_nonclassic_full_5epoch_qwen3vl8b|${CONFIG_ROOT}/hv_avsd_nonclassic_full_5epoch_qwen3vl8b.yaml|${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/processed_datasets/hv_avsd_nonclassic_gold_metrics_newextbjfc_301_zzd_xbfn/test.jsonl|${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/processed_datasets/hv_avsd_nonclassic_gold_metrics_newextbjfc_301_zzd_xbfn/ood.jsonl|${SAVE_ROOT}/hv_avsd_nonclassic_full_5epoch"
  "hv_avsd_nonclassic_visual_backbone_only_5epoch_qwen3vl8b|${CONFIG_ROOT}/hv_avsd_nonclassic_visual_backbone_only_5epoch_qwen3vl8b.yaml|${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/processed_datasets/hv_avsd_nonclassic_gold_metrics_newextbjfc_301_zzd_xbfn/test.jsonl|${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/processed_datasets/hv_avsd_nonclassic_gold_metrics_newextbjfc_301_zzd_xbfn/ood.jsonl|${SAVE_ROOT}/hv_avsd_nonclassic_visual_backbone_only_5epoch"
)

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "${SUITE_LOG}"
}

launch_job() {
  local job_name="$1"
  local cfg_path="$2"
  local test_jsonl="$3"
  local ood_jsonl="$4"
  local output_dir="$5"
  local job_log="${LOG_ROOT}/${SUITE_TS}_${job_name}.log"

  printf '[%s] START job=%s gpus=%s\n' "$(date '+%F %T')" "${job_name}" "${GPU_SET}" | tee -a "${job_log}"
  CUDA_VISIBLE_DEVICES="${GPU_SET}" "${CLI_BIN}" train "${cfg_path}" 2>&1 | tee -a "${job_log}"
  "${PY_BIN}" "${EVAL_SCRIPT}" \
    --train-output-dir "${output_dir}" \
    --test-jsonl "${test_jsonl}" \
    --ood-jsonl "${ood_jsonl}" 2>&1 | tee -a "${job_log}"
  printf '[%s] DONE job=%s gpus=%s\n' "$(date '+%F %T')" "${job_name}" "${GPU_SET}" | tee -a "${job_log}"
  log "finished job=${job_name} gpus=${GPU_SET} log=${job_log}"
}

for job in "${JOBS[@]}"; do
  IFS='|' read -r job_name cfg_path test_jsonl ood_jsonl output_dir <<< "${job}"
  launch_job "${job_name}" "${cfg_path}" "${test_jsonl}" "${ood_jsonl}" "${output_dir}"
done

log "suite done"
echo "SUITE_LOG=${SUITE_LOG}"
