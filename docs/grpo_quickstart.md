# GRPO Quickstart

1. Install upstream EasyR1/verl in your GRPO environment.
2. Set `CHDFM_REPO_ROOT`, `CHDFM_DATA_ROOT`, and `CHDFM_MODEL_ROOT`.
3. Point `MODEL_PATH` to the SFT checkpoint or base model.
4. Run a CHD GRPO script.

Example:

```bash
source configs/chdfm_paths.env.example
cd frameworks/easyr1
bash examples/train_chd/run_chdfm_grpo_qwen3vl4b.sh
```

The main CHDFM setting uses `chd_v21.jinja` with `chd_v21.py:compute_score_118`. Vanilla GRPO uses the math prompt and reward function.
