#!/usr/bin/env bash
set -euo pipefail

ROOT="${CHDFM_REPO_ROOT}/frameworks/llamafactory"
LLAMA_SFT_BIN="${CHDFM_LLAMAFACTORY_BIN}"
PY_BIN="${LLAMA_SFT_BIN}/python"
CLI_BIN="${LLAMA_SFT_BIN}/llamafactory-cli"
CONFIG_ROOT="${ROOT}/examples/train_full/generated_gold_metrics_newextbjfc_301_zzd_xbfn"
SAVE_ROOT="${ROOT}/saves/qwen3-vl-chd/full/gold_metrics_newextbjfc_301_zzd_xbfn_sft"
LOG_ROOT="${ROOT}/logs/gold_metrics_newextbjfc_301_zzd_xbfn_sft"
EVAL_SCRIPT="${ROOT}/scripts/chd_eval_epoch_checkpoints.py"

GPU_POOL="${1:-0,2,4,6}"
MAX_PARALLEL="${2:-2}"
FREE_MEM_THRESHOLD_MB="${FREE_MEM_THRESHOLD_MB:-4096}"
FREE_UTIL_THRESHOLD="${FREE_UTIL_THRESHOLD:-5}"
WAIT_SEC="${WAIT_SEC:-60}"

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

declare -a PIDS=()
declare -A PID_TO_GPU=()
declare -A PID_TO_JOB=()
declare -A PID_TO_LOG=()

JOBS=(
  "hv_nonclassic_only_full_5epoch|${CONFIG_ROOT}/hv_nonclassic_only_full_5epoch.yaml|${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/processed_datasets/hv_nonclassic_only_gold_metrics_newextbjfc_301_zzd_xbfn/test.jsonl|${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/processed_datasets/hv_nonclassic_only_gold_metrics_newextbjfc_301_zzd_xbfn/ood.jsonl|${SAVE_ROOT}/hv_nonclassic_only_full_5epoch"
  "hv_nonclassic_only_visual_backbone_only_5epoch|${CONFIG_ROOT}/hv_nonclassic_only_visual_backbone_only_5epoch.yaml|${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/processed_datasets/hv_nonclassic_only_gold_metrics_newextbjfc_301_zzd_xbfn/test.jsonl|${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/processed_datasets/hv_nonclassic_only_gold_metrics_newextbjfc_301_zzd_xbfn/ood.jsonl|${SAVE_ROOT}/hv_nonclassic_only_visual_backbone_only_5epoch"
  "hv_avsd_nonclassic_full_5epoch|${CONFIG_ROOT}/hv_avsd_nonclassic_full_5epoch.yaml|${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/processed_datasets/hv_avsd_nonclassic_gold_metrics_newextbjfc_301_zzd_xbfn/test.jsonl|${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/processed_datasets/hv_avsd_nonclassic_gold_metrics_newextbjfc_301_zzd_xbfn/ood.jsonl|${SAVE_ROOT}/hv_avsd_nonclassic_full_5epoch"
  "hv_avsd_nonclassic_visual_backbone_only_5epoch|${CONFIG_ROOT}/hv_avsd_nonclassic_visual_backbone_only_5epoch.yaml|${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/processed_datasets/hv_avsd_nonclassic_gold_metrics_newextbjfc_301_zzd_xbfn/test.jsonl|${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/processed_datasets/hv_avsd_nonclassic_gold_metrics_newextbjfc_301_zzd_xbfn/ood.jsonl|${SAVE_ROOT}/hv_avsd_nonclassic_visual_backbone_only_5epoch"
)

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "${SUITE_LOG}"
}

gpu_is_free() {
  local gpu="$1"
  local row mem util
  row="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F',' -v g="${gpu}" '{gsub(/ /,"",$1); gsub(/ /,"",$2); gsub(/ /,"",$3); if ($1==g) print $1 "," $2 "," $3}')"
  [[ -z "${row}" ]] && return 1
  mem="$(echo "${row}" | awk -F',' '{print $2}')"
  util="$(echo "${row}" | awk -F',' '{print $3}')"
  (( mem <= FREE_MEM_THRESHOLD_MB && util <= FREE_UTIL_THRESHOLD ))
}

gpu_claimed_by_running_job() {
  local gpu="$1"
  local pid
  for pid in "${!PID_TO_GPU[@]}"; do
    if [[ "${PID_TO_GPU[$pid]}" == "${gpu}" ]]; then
      if kill -0 "${pid}" 2>/dev/null; then
        return 0
      fi
    fi
  done
  return 1
}

pick_free_gpu() {
  IFS=',' read -r -a GPUS <<< "${GPU_POOL}"
  local gpu
  for gpu in "${GPUS[@]}"; do
    if gpu_claimed_by_running_job "${gpu}"; then
      continue
    fi
    if gpu_is_free "${gpu}"; then
      echo "${gpu}"
      return 0
    fi
  done
  return 1
}

launch_job() {
  local job_name="$1"
  local cfg_path="$2"
  local test_jsonl="$3"
  local ood_jsonl="$4"
  local output_dir="$5"
  local gpu="$6"
  local job_log="${LOG_ROOT}/${SUITE_TS}_${job_name}.log"

  (
    printf '[%s] START job=%s gpu=%s\n' "$(date '+%F %T')" "${job_name}" "${gpu}" | tee -a "${job_log}"
    CUDA_VISIBLE_DEVICES="${gpu}" "${CLI_BIN}" train "${cfg_path}" 2>&1 | tee -a "${job_log}"
    "${PY_BIN}" "${EVAL_SCRIPT}" \
      --train-output-dir "${output_dir}" \
      --test-jsonl "${test_jsonl}" \
      --ood-jsonl "${ood_jsonl}" 2>&1 | tee -a "${job_log}"
    printf '[%s] DONE job=%s gpu=%s\n' "$(date '+%F %T')" "${job_name}" "${gpu}" | tee -a "${job_log}"
  ) &

  local pid=$!
  PIDS+=("${pid}")
  PID_TO_GPU["${pid}"]="${gpu}"
  PID_TO_JOB["${pid}"]="${job_name}"
  PID_TO_LOG["${pid}"]="${job_log}"
  log "launched job=${job_name} gpu=${gpu} pid=${pid} log=${job_log}"
}

remove_pid_from_list() {
  local target_pid="$1"
  local updated=()
  local pid
  for pid in "${PIDS[@]:-}"; do
    if [[ "${pid}" != "${target_pid}" ]]; then
      updated+=("${pid}")
    fi
  done
  PIDS=("${updated[@]:-}")
}

NEXT_INDEX=0
while (( NEXT_INDEX < ${#JOBS[@]} )) || (( ${#PIDS[@]} > 0 )); do
  while (( NEXT_INDEX < ${#JOBS[@]} )) && (( ${#PIDS[@]} < MAX_PARALLEL )); do
    if gpu="$(pick_free_gpu)"; then
      IFS='|' read -r job_name cfg_path test_jsonl ood_jsonl output_dir <<< "${JOBS[$NEXT_INDEX]}"
      launch_job "${job_name}" "${cfg_path}" "${test_jsonl}" "${ood_jsonl}" "${output_dir}" "${gpu}"
      NEXT_INDEX=$((NEXT_INDEX + 1))
    else
      break
    fi
  done

  if (( ${#PIDS[@]} > 0 )); then
    finished_pid=""
    wait -n -p finished_pid || true
    if [[ -n "${finished_pid:-}" ]]; then
      log "finished job=${PID_TO_JOB[${finished_pid}]} gpu=${PID_TO_GPU[${finished_pid}]} pid=${finished_pid} log=${PID_TO_LOG[${finished_pid}]}"
      unset 'PID_TO_GPU['"${finished_pid}"']'
      unset 'PID_TO_JOB['"${finished_pid}"']'
      unset 'PID_TO_LOG['"${finished_pid}"']'
      remove_pid_from_list "${finished_pid}"
    fi
  else
    log "no free gpu, waiting ${WAIT_SEC}s"
    sleep "${WAIT_SEC}"
  fi
done

log "suite done"
echo "SUITE_LOG=${SUITE_LOG}"
