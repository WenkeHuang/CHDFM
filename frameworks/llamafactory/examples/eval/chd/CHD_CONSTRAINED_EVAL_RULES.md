# CHD 4-Class Constrained Eval Rules

## Goal
For CHD classification inference, force model output to be one of exactly 4 labels:

- `Normal`
- `Functional Single Ventricle`
- `Hypoplastic Ventricles`
- `Atrioventricular Septal Defect`

This removes free-form outputs and avoids `UNKNOWN` caused by empty/invalid strings.

## Core Rule
Do **not** rely on prompt wording alone.  
Use constrained decoding with `prefix_allowed_tokens_fn` in `generate`:

1. Build candidate token sequences for each allowed label.
2. At each decoding step, only allow tokens that keep output on at least one label prefix path.
3. Once a label sequence completes, only allow EOS.

## Prompt/Input Rule
- Keep the original dataset question unchanged.
- Image is passed as multimodal input (`image` field), not by text-only simulation.

## Script
Reusable script:

- `scripts/chd_constrained_choice_eval.py`

## Run Command
```bash
source ${CONDA_SH:-/path/to/conda.sh}
conda activate llama_sft
CUDA_VISIBLE_DEVICES=4 python scripts/chd_constrained_choice_eval.py \
  --model-path ${CHDFM_REPO_ROOT}/frameworks/llamafactory/saves/qwen3-vl-chd/full/sft_purify_sampler_e5/checkpoint-175 \
  --test-jsonl ${CHDFM_DATA_ROOT}/chd_mixup_split/chd_classic_purify_train_test_70_30_sft/test.jsonl \
  --output-dir ${CHDFM_REPO_ROOT}/frameworks/llamafactory/saves/qwen3-vl-chd/full/sft_purify_sampler_e5_eval_constrained_choice/checkpoint-175
```

## Output Files
Saved in `--output-dir`:

- `generated_predictions.jsonl`
- `metrics.json`

`metrics.json` contains:
- overall `accuracy`
- `unknown_pred`
- per-class `recall`
- predicted label distribution

## Notes
- This is an inference-time rule, no retraining required.
- If you change label names, pass them with `--labels ...` and keep train/eval label text consistent.
