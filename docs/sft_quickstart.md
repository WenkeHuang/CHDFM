# SFT Quickstart

1. Install LLaMA-Factory dependencies inside `frameworks/llamafactory`.
2. Set `CHDFM_REPO_ROOT`, `CHDFM_DATA_ROOT`, and `CHDFM_MODEL_ROOT`.
3. Render a local YAML config with `envsubst`.
4. Run `llamafactory-cli train`.

Example:

```bash
source configs/chdfm_paths.env.example
envsubst < frameworks/llamafactory/examples/train_full/chd/hv_avsd_nonclassic_visual_backbone_only_5epoch.yaml > sft.local.yaml
cd frameworks/llamafactory
llamafactory-cli train ../../sft.local.yaml
```

The included SFT configs cover full fine-tuning and visual-backbone-only tuning for Qwen3-VL 4B and 8B.
