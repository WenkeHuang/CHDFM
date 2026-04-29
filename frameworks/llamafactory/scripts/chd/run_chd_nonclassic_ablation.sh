#!/usr/bin/env bash
set -euo pipefail

LLAMA_SFT_BIN="${CHDFM_LLAMAFACTORY_BIN}"
ROOT="${CHDFM_REPO_ROOT}/frameworks/llamafactory"
DATA_ROOT="${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/ablation_outputs/chd_nonclassic_ablation_normal1500"
TOKENIZED_ROOT="${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/cache_tokenized/chd_nonclassic_ablation_normal1500_tokenized"
SAVE_ROOT="${ROOT}/saves/qwen3-vl-chd/full/nonclassic_ablation_normal1500"
CONFIG_ROOT="${ROOT}/examples/train_full/generated_nonclassic_ablation_normal1500"
LOG_ROOT="${ROOT}/logs/nonclassic_ablation_normal1500"
BASE_CFG="${ROOT}/examples/train_full/qwen3vl_chd_fullft_baseline_single_nods_normal1500.yaml"
BUILD_SCRIPT="${ROOT}/scripts/chd_build_nonclassic_ablation.py"
EVAL_SCRIPT="${ROOT}/scripts/chd_eval_epoch_checkpoints.py"
WATCH_SCRIPT="${ROOT}/scripts/chd_watch_training.sh"

GPU_CSV="${1:-0,4}"
MAX_PARALLEL="${2:-2}"

IFS=',' read -r -a REQUESTED_GPUS <<< "${GPU_CSV}"
if [[ "${#REQUESTED_GPUS[@]}" -eq 0 ]]; then
  echo "No GPUs requested." >&2
  exit 1
fi

if (( MAX_PARALLEL > ${#REQUESTED_GPUS[@]} )); then
  MAX_PARALLEL="${#REQUESTED_GPUS[@]}"
fi

VARIANTS=(
  "classic_only"
  "hv_nonclassic_only"
  "avsd_nonclassic_only"
  "hv_avsd_nonclassic"
)

mkdir -p "${TOKENIZED_ROOT}" "${SAVE_ROOT}" "${CONFIG_ROOT}" "${LOG_ROOT}"

set +u
source ${CONDA_SH:-/path/to/conda.sh}
conda activate llama_sft
set -u
export PATH="${LLAMA_SFT_BIN}:${PATH}"
export PYTHONPATH="${ROOT}/src"
export FORCE_TORCHRUN=1

SUITE_TS="$(date '+%Y%m%d_%H%M%S')"
SUITE_LOG="${LOG_ROOT}/${SUITE_TS}_suite.log"
MONITOR_LOG="${LOG_ROOT}/${SUITE_TS}_suite.monitor.log"

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "${SUITE_LOG}"
}

build_datasets() {
  log "build datasets start"
  "${LLAMA_SFT_BIN}/python" "${BUILD_SCRIPT}" --register-dataset-info --overwrite 2>&1 | tee -a "${SUITE_LOG}"
  log "build datasets done"
}

generate_cfg() {
  local variant="$1"
  local mode="$2"
  local cfg_path="$3"
  local output_dir tokenized_path

  if [[ "${mode}" == "probe" ]]; then
    output_dir="${SAVE_ROOT}/${variant}_startup_probe"
    tokenized_path="${TOKENIZED_ROOT}/${variant}_probe"
  else
    output_dir="${SAVE_ROOT}/${variant}_baseline"
    tokenized_path="${TOKENIZED_ROOT}/${variant}_baseline_single"
  fi

  "${LLAMA_SFT_BIN}/python" - <<PY
from pathlib import Path
import yaml

base_cfg = Path("${BASE_CFG}")
cfg = yaml.safe_load(base_cfg.read_text(encoding="utf-8"))
variant = "${variant}"
mode = "${mode}"

cfg["dataset"] = f"chd_nonclassic_ablation_normal1500_{variant}_train"
cfg["eval_dataset"] = f"chd_nonclassic_ablation_normal1500_{variant}_test"
cfg["media_dir"] = f"${DATA_ROOT}/{variant}"
cfg["tokenized_path"] = "${tokenized_path}"
cfg["output_dir"] = "${output_dir}"

if mode == "probe":
    cfg["logging_steps"] = 1
    cfg["save_strategy"] = "no"
    cfg["plot_loss"] = False
    cfg["do_eval"] = False
    cfg["max_steps"] = 1
    cfg["num_train_epochs"] = 1.0
    cfg["save_only_model"] = True

Path("${cfg_path}").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
PY
}

run_probe() {
  local variant="$1"
  local gpu="$2"
  local cfg_path="${CONFIG_ROOT}/${variant}_startup_probe.yaml"
  local probe_log="${LOG_ROOT}/${SUITE_TS}_${variant}_startup_probe.log"

  generate_cfg "${variant}" "probe" "${cfg_path}"
  log "startup probe variant=${variant} gpu=${gpu}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${LLAMA_SFT_BIN}/llamafactory-cli" train "${cfg_path}" 2>&1 | tee -a "${probe_log}" | tee -a "${SUITE_LOG}"
  rm -rf "${SAVE_ROOT:?}/${variant}_startup_probe"
  log "startup probe done variant=${variant} gpu=${gpu}"
}

cleanup_outputs() {
  local variant="$1"
  local output_dir="${SAVE_ROOT}/${variant}_baseline"
  local tokenized_path="${TOKENIZED_ROOT}/${variant}_baseline_single"

  rm -rf "${tokenized_path}"
  rm -rf "${output_dir}"/checkpoint-*
  find "${output_dir}" -maxdepth 1 -type f \( \
    -name "*.safetensors" -o \
    -name "*.bin" -o \
    -name "optimizer.pt" -o \
    -name "scheduler.pt" -o \
    -name "rng_state.pth" \
  \) -delete || true
}

run_variant() {
  local variant="$1"
  local gpu="$2"
  local cfg_path="${CONFIG_ROOT}/${variant}.yaml"
  local log_path="${LOG_ROOT}/${SUITE_TS}_${variant}.log"
  local test_jsonl="${DATA_ROOT}/${variant}/test.jsonl"
  local ood_jsonl="${DATA_ROOT}/${variant}/ood.jsonl"
  local output_dir="${SAVE_ROOT}/${variant}_baseline"

  generate_cfg "${variant}" "train" "${cfg_path}"

  (
    printf '[%s] START variant=%s gpu=%s\n' "$(date '+%F %T')" "${variant}" "${gpu}" | tee -a "${log_path}"
    CUDA_VISIBLE_DEVICES="${gpu}" "${LLAMA_SFT_BIN}/llamafactory-cli" train "${cfg_path}" 2>&1 | tee -a "${log_path}"
    "${LLAMA_SFT_BIN}/python" "${EVAL_SCRIPT}" \
      --train-output-dir "${output_dir}" \
      --test-jsonl "${test_jsonl}" \
      --ood-jsonl "${ood_jsonl}" \
      --delete-checkpoints 2>&1 | tee -a "${log_path}"
    cleanup_outputs "${variant}"
    printf '[%s] DONE variant=%s gpu=%s\n' "$(date '+%F %T')" "${variant}" "${gpu}" | tee -a "${log_path}"
  ) &

  local pid=$!
  PIDS+=("${pid}")
  PID_TO_GPU["${pid}"]="${gpu}"
  PID_TO_VARIANT["${pid}"]="${variant}"
  log "launched variant=${variant} gpu=${gpu} pid=${pid}"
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

build_datasets

for ((i=0; i<MAX_PARALLEL; i++)); do
  run_probe "${VARIANTS[$i]}" "${REQUESTED_GPUS[$i]}"
done

CHECK_SEC=30 HEARTBEAT_SEC=120 "${WATCH_SCRIPT}" "${GPU_CSV}" "${SUITE_LOG}" "${MONITOR_LOG}" &
WATCH_PID=$!

declare -a PIDS=()
declare -a FREE_GPUS=("${REQUESTED_GPUS[@]:0:${MAX_PARALLEL}}")
declare -A PID_TO_GPU=()
declare -A PID_TO_VARIANT=()

NEXT_INDEX=0
while (( NEXT_INDEX < ${#VARIANTS[@]} )) || (( ${#PIDS[@]} > 0 )); do
  while (( NEXT_INDEX < ${#VARIANTS[@]} )) && (( ${#FREE_GPUS[@]} > 0 )); do
    gpu="${FREE_GPUS[0]}"
    FREE_GPUS=("${FREE_GPUS[@]:1}")
    run_variant "${VARIANTS[$NEXT_INDEX]}" "${gpu}"
    NEXT_INDEX=$((NEXT_INDEX + 1))
  done

  if (( ${#PIDS[@]} > 0 )); then
    finished_pid=""
    wait -n -p finished_pid
    gpu="${PID_TO_GPU[${finished_pid}]}"
    variant="${PID_TO_VARIANT[${finished_pid}]}"
    FREE_GPUS+=("${gpu}")
    log "finished variant=${variant} gpu=${gpu} pid=${finished_pid}"
    unset 'PID_TO_GPU['"${finished_pid}"']'
    unset 'PID_TO_VARIANT['"${finished_pid}"']'
    remove_pid_from_list "${finished_pid}"
  fi
done

wait "${WATCH_PID}" || true
log "suite done"
echo "SUITE_LOG=${SUITE_LOG}"
echo "MONITOR_LOG=${MONITOR_LOG}"
