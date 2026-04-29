#!/bin/bash

set -euo pipefail
set -x

PYTHON_BIN=${PYTHON_BIN:-${CHDFM_EASYR1_PYTHON:-python}}
UPLOAD=${UPLOAD:-0}
PRIVATE=${PRIVATE:-1}
CLEAR_REPO=${CLEAR_REPO:-0}
TOKEN_ARG=()

if [ -n "${HF_TOKEN:-}" ]; then
  TOKEN_ARG=(--token "${HF_TOKEN}")
fi

COMMON_ARGS=()
if [ "${UPLOAD}" = "1" ]; then
  COMMON_ARGS+=(--upload)
fi
if [ "${PRIVATE}" = "1" ]; then
  COMMON_ARGS+=(--private)
fi
if [ "${CLEAR_REPO}" = "1" ]; then
  COMMON_ARGS+=(--clear-repo)
fi

BASE=${CHDFM_DATA_ROOT}/chd_caseid_hv_avsd_nonclassic_purify_sup_bundle/processed_datasets
SCRIPT=${CHDFM_REPO_ROOT}/frameworks/llamafactory/scripts/chd_hf_rl_upload.py

${PYTHON_BIN} "${SCRIPT}" \
  --src-dir "${BASE}/hv_nonclassic_only_gold_metrics_newextbjfc_301_zzd_xbfn" \
  --out-hf-dir "${BASE}/hv_nonclassic_only_gold_metrics_newextbjfc_301_zzd_xbfn/hf_rl_style" \
  --out-parquet-dir "${BASE}/hv_nonclassic_only_gold_metrics_newextbjfc_301_zzd_xbfn/hf_rl_style_parquet" \
  --repo-id "WilliamHuang91/chd3k_hv_nonclassic_only_gold_metrics_newextbjfc_301_zzd_xbfn" \
  "${COMMON_ARGS[@]}" \
  "${TOKEN_ARG[@]}"

${PYTHON_BIN} "${SCRIPT}" \
  --src-dir "${BASE}/hv_avsd_nonclassic_gold_metrics_newextbjfc_301_zzd_xbfn" \
  --out-hf-dir "${BASE}/hv_avsd_nonclassic_gold_metrics_newextbjfc_301_zzd_xbfn/hf_rl_style" \
  --out-parquet-dir "${BASE}/hv_avsd_nonclassic_gold_metrics_newextbjfc_301_zzd_xbfn/hf_rl_style_parquet" \
  --repo-id "WilliamHuang91/chd3k_hv_avsd_nonclassic_gold_metrics_newextbjfc_301_zzd_xbfn" \
  "${COMMON_ARGS[@]}" \
  "${TOKEN_ARG[@]}"
