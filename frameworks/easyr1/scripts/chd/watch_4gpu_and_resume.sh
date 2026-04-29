#!/bin/bash

set -euo pipefail
set -x

ROOT=${CHDFM_REPO_ROOT}/frameworks/easyr1
PYTHON_BIN=${CHDFM_EASYR1_PYTHON:-python}
LOG_DIR=${ROOT}/logs
mkdir -p "${LOG_DIR}"

POLL_SECONDS=${POLL_SECONDS:-60}
MIN_FREE_MB=${MIN_FREE_MB:-90000}
MAX_USED_MB=${MAX_USED_MB:-2000}
MAX_UTIL=${MAX_UTIL:-10}
ALLOW_GPU5=${ALLOW_GPU5:-0}

TRAIN_SCRIPT=${ROOT}/examples/qwen3_vl_chd_hv_avsd_nonclassic_math_4gpu_vanilla.sh
CHAIN_SCRIPT=${ROOT}/scripts/run_chd_gold_metrics_grpo_auto_chain.sh

pick_gpus() {
  ALLOW_GPU5_ENV="${ALLOW_GPU5}" MIN_FREE_MB_ENV="${MIN_FREE_MB}" MAX_USED_MB_ENV="${MAX_USED_MB}" MAX_UTIL_ENV="${MAX_UTIL}" \
  "${PYTHON_BIN}" - <<'PY'
import csv
import os
import subprocess

allow_gpu5 = os.environ["ALLOW_GPU5_ENV"] == "1"
min_free = int(os.environ["MIN_FREE_MB_ENV"])
max_used = int(os.environ["MAX_USED_MB_ENV"])
max_util = int(os.environ["MAX_UTIL_ENV"])

cmd = [
    "nvidia-smi",
    "--query-gpu=index,memory.used,memory.free,utilization.gpu",
    "--format=csv,noheader,nounits",
]
rows = []
for raw in subprocess.check_output(cmd, text=True).splitlines():
    index, used, free, util = [x.strip() for x in raw.split(",")]
    index = int(index)
    used = int(used)
    free = int(free)
    util = int(util)
    if index == 5 and not allow_gpu5:
        continue
    if used <= max_used and free >= min_free and util <= max_util:
        rows.append(index)

print(",".join(map(str, rows[:4])))
PY
}

while true; do
  gpu_list="$(pick_gpus)"
  if [[ -n "${gpu_list}" ]]; then
    gpu_count="$(awk -F',' '{print NF}' <<< "${gpu_list}")"
    if [[ "${gpu_count}" -ge 4 ]]; then
      export CUDA_VISIBLE_DEVICES="${gpu_list}"
      bash "${TRAIN_SCRIPT}" >> "${LOG_DIR}/watch_4gpu_and_resume.train.log" 2>&1 &
      bash "${CHAIN_SCRIPT}" >> "${LOG_DIR}/watch_4gpu_and_resume.chain.log" 2>&1 &
      exit 0
    fi
  fi
  sleep "${POLL_SECONDS}"
done
