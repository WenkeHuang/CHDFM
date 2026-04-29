# Data Format

This repository does not include data. Users must provide their own processed datasets.

## SFT

SFT examples expect LLaMA-Factory-compatible ShareGPT-style JSONL files with image references:

```json
{
  "messages": [
    {"role": "user", "content": "<image>Which heart disease best describes the echocardiography image?"},
    {"role": "assistant", "content": "Normal"}
  ],
  "images": ["relative/or/absolute/image.png"]
}
```

Set `CHDFM_DATA_ROOT` and render configs with `envsubst` before training.

## GRPO

GRPO examples expect EasyR1/verl-compatible dataset paths passed as:

```bash
TRAIN_FILES=/path/to/hf_rl_style_parquet@train
VAL_FILES=/path/to/hf_rl_style_parquet@test
```

Each item must contain the image, prompt, answer label, and phenotype fields required by the selected reward function.
