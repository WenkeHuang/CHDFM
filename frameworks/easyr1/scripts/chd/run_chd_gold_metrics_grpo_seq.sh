#!/bin/bash

set -euo pipefail
set -x

SCRIPT_ROOT=${CHDFM_REPO_ROOT}/frameworks/easyr1/examples
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$(
  ${CHDFM_EASYR1_PYTHON:-python} - <<'PY'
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
START_FROM=${START_FROM:-1}
RETRY_SLEEP=${RETRY_SLEEP:-15}

SCRIPTS=(
  qwen3_vl_chd_hv_avsd_nonclassic_math_4gpu_vanilla.sh
  qwen3_vl_chd_hv_avsd_nonclassic_math_4gpu_sft_vbo_e5.sh
  qwen3_vl_chd_hv_nonclassic_only_math_4gpu_vanilla.sh
  qwen3_vl_chd_hv_nonclassic_only_math_4gpu_sft_vbo_e5.sh
)

for ((i=START_FROM-1; i<${#SCRIPTS[@]}; i++)); do
  export CUDA_VISIBLE_DEVICES
  while true; do
    if bash "${SCRIPT_ROOT}/${SCRIPTS[$i]}"; then
      break
    fi
    sleep "${RETRY_SLEEP}"
  done
done
