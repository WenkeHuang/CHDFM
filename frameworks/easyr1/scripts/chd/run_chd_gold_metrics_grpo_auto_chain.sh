#!/bin/bash

set -euo pipefail
set -x

ROOT=${CHDFM_REPO_ROOT}/frameworks/easyr1
EXAMPLES_DIR=${ROOT}/examples
SEQ_SCRIPT=${ROOT}/scripts/run_chd_gold_metrics_grpo_seq.sh
PYTHON_BIN=${PYTHON_BIN:-${CHDFM_EASYR1_PYTHON:-python}}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$(
  "${PYTHON_BIN}" - <<'PY'
import csv
import subprocess

cmd = [
    "nvidia-smi",
    "--query-gpu=index,memory.free",
    "--format=csv,noheader,nounits",
]
rows = []
for index, free_mem in csv.reader(subprocess.check_output(cmd, text=True).splitlines()):
    index = int(index.strip())
    if index == 5:
        continue
    rows.append((index, int(free_mem.strip())))
rows.sort(key=lambda x: x[1], reverse=True)
print(",".join(str(index) for index, _ in rows[:4]))
PY
)}
RETRY_SLEEP=${RETRY_SLEEP:-30}

cd "${ROOT}"

EXP1_NAME=qwen3_vl_4b_hv_avsd_nonclassic_math_grpo_vanilla_gbs64_r8_e10
EXP1_SCRIPT=${EXAMPLES_DIR}/qwen3_vl_chd_hv_avsd_nonclassic_math_4gpu_vanilla.sh
EXP1_LOG=${ROOT}/checkpoints/${EXP1_NAME}/experiment_log.jsonl
EXP1_EXPECTED_STEP=${EXP1_EXPECTED_STEP:-40}

is_running() {
  pgrep -f "${1}" >/dev/null 2>&1
}

max_logged_step() {
  local log_path="$1"
  if [[ ! -f "${log_path}" ]]; then
    echo -1
    return
  fi

  "${PYTHON_BIN}" - "${log_path}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
max_step = -1
with path.open() as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        step = obj.get("step")
        if isinstance(step, int) and step > max_step:
            max_step = step
print(max_step)
PY
}

wait_or_resume_first_experiment() {
  while true; do
    if is_running "${EXP1_NAME}"; then
      sleep "${RETRY_SLEEP}"
      continue
    fi

    local last_step
    last_step=$(max_logged_step "${EXP1_LOG}")
    if [[ "${last_step}" -ge "${EXP1_EXPECTED_STEP}" ]]; then
      break
    fi

    export CUDA_VISIBLE_DEVICES
    bash "${EXP1_SCRIPT}" || true
    sleep "${RETRY_SLEEP}"
  done
}

wait_or_resume_first_experiment

export CUDA_VISIBLE_DEVICES
while true; do
  if START_FROM=2 bash "${SEQ_SCRIPT}"; then
    break
  fi
  sleep "${RETRY_SLEEP}"
done
