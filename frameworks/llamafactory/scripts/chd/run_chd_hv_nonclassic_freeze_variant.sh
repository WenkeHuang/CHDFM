#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <config_path> [job_name]" >&2
  exit 1
fi

CFG_PATH="$1"
JOB_NAME="${2:-$(basename "${CFG_PATH}" .yaml)}"
ROOT="${CHDFM_REPO_ROOT}/frameworks/llamafactory"
LLAMA_SFT_BIN="${CHDFM_LLAMAFACTORY_BIN}"
GPU_POOL="${GPU_POOL:-0,1,2,3,4,6,7}"
LOCK_ROOT="${ROOT}/logs/gpu_locks"
WAIT_LOG_ROOT="${ROOT}/logs/hv_nonclassic_only_freeze_variants"
WAIT_SEC="${WAIT_SEC:-60}"
FREE_MEM_THRESHOLD_MB="${FREE_MEM_THRESHOLD_MB:-4096}"
FREE_UTIL_THRESHOLD="${FREE_UTIL_THRESHOLD:-5}"

mkdir -p "${LOCK_ROOT}" "${WAIT_LOG_ROOT}"
WAIT_LOG="${WAIT_LOG_ROOT}/${JOB_NAME}.launcher.log"

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "${WAIT_LOG}"
}

cleanup() {
  if [[ -n "${CLAIMED_GPU:-}" ]]; then
    rm -f "${LOCK_ROOT}/gpu${CLAIMED_GPU}.lock"
    log "released gpu=${CLAIMED_GPU}"
  fi
}

claim_gpu() {
  IFS=',' read -r -a GPUS <<< "${GPU_POOL}"
  local gpu row mem util ecc lock_path
  for gpu in "${GPUS[@]}"; do
    [[ "${gpu}" == "5" ]] && continue
    row="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu,ecc.errors.uncorrected.volatile.total --format=csv,noheader,nounits | awk -F',' -v g="${gpu}" '{gsub(/ /,"",$1); gsub(/ /,"",$2); gsub(/ /,"",$3); gsub(/ /,"",$4); if ($1==g) print $1 "," $2 "," $3 "," $4}')"
    [[ -z "${row}" ]] && continue
    mem="$(echo "${row}" | awk -F',' '{gsub(/ /,"",$2); print $2}')"
    util="$(echo "${row}" | awk -F',' '{gsub(/ /,"",$3); print $3}')"
    ecc="$(echo "${row}" | awk -F',' '{gsub(/ /,"",$4); print $4}')"
    if (( ecc != 0 )); then
      continue
    fi
    if (( mem > FREE_MEM_THRESHOLD_MB || util > FREE_UTIL_THRESHOLD )); then
      continue
    fi
    lock_path="${LOCK_ROOT}/gpu${gpu}.lock"
    if ( set -o noclobber; echo "${JOB_NAME}:$$" > "${lock_path}" ) 2>/dev/null; then
      CLAIMED_GPU="${gpu}"
      return 0
    fi
  done
  return 1
}

trap cleanup EXIT INT TERM

set +u
source ${CONDA_SH:-/path/to/conda.sh}
conda activate llama_sft
set -u
export PATH="${LLAMA_SFT_BIN}:${PATH}"
export PYTHONPATH="${ROOT}/src"
export FORCE_TORCHRUN=1

log "launcher start cfg=${CFG_PATH} gpu_pool=${GPU_POOL}"
until claim_gpu; do
  log "waiting for free gpu"
  sleep "${WAIT_SEC}"
done

log "claimed gpu=${CLAIMED_GPU}, starting train"
CUDA_VISIBLE_DEVICES="${CLAIMED_GPU}" "${LLAMA_SFT_BIN}/llamafactory-cli" train "${CFG_PATH}" 2>&1 | tee -a "${WAIT_LOG}"
log "train finished"
