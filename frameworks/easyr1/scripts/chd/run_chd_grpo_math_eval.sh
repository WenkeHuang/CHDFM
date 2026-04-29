#!/bin/bash

set -euo pipefail
set -x

if [ "$#" -lt 4 ]; then
  echo "Usage: $0 <model_path> <tokenizer_path> <parquet_root> <result_root> [max_samples]"
  exit 1
fi

MODEL_PATH=$1
TOKENIZER_PATH=$2
PARQUET_ROOT=$3
RESULT_ROOT=$4
MAX_SAMPLES=${5:-}

PYTHON_BIN=${PYTHON_BIN:-${CHDFM_EASYR1_PYTHON:-python}}
EVAL_PY=${CHDFM_REPO_ROOT}/frameworks/easyr1/scripts/chd_grpo_math_eval.py

mkdir -p "${RESULT_ROOT}/test" "${RESULT_ROOT}/ood"

TEST_ARGS=(
  "${PYTHON_BIN}" "${EVAL_PY}"
  --model-path "${MODEL_PATH}"
  --tokenizer-path "${TOKENIZER_PATH}"
  --data-parquet "${PARQUET_ROOT}/test.parquet"
  --output-dir "${RESULT_ROOT}/test"
)

OOD_ARGS=(
  "${PYTHON_BIN}" "${EVAL_PY}"
  --model-path "${MODEL_PATH}"
  --tokenizer-path "${TOKENIZER_PATH}"
  --data-parquet "${PARQUET_ROOT}/ood.parquet"
  --output-dir "${RESULT_ROOT}/ood"
)

if [ -n "${MAX_SAMPLES}" ]; then
  TEST_ARGS+=(--max-samples "${MAX_SAMPLES}")
  OOD_ARGS+=(--max-samples "${MAX_SAMPLES}")
fi

"${TEST_ARGS[@]}"
"${OOD_ARGS[@]}"
