# Reproducibility Notes

The public repository provides code, prompt templates, reward functions, and launch configs. It does not provide private clinical data or trained checkpoints.

Recommended setup:

- Use a separate environment for SFT and GRPO.
- Keep raw data, processed data, tokenized caches, checkpoints, and evaluation outputs outside the Git tree.
- Render local configs with `envsubst` so private paths do not enter version control.
- Run `python tools/sanitize_check.py` before committing.

Core CHDFM settings:

- SFT: Qwen3-VL visual-backbone-only or full fine-tuning.
- GRPO: rollout number configurable through `ROLLOUT_NUMBER`; main CHD reward uses `compute_score_118`.
- Validation: free generation for GRPO and constrained choice for SFT.
