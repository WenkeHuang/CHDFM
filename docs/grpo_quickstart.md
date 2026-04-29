# GRPO Quickstart

1. Install EasyR1 dependencies inside `frameworks/easyr1`.
2. Set `CHDFM_REPO_ROOT`, `CHDFM_DATA_ROOT`, and `CHDFM_MODEL_ROOT`.
3. Point `MODEL_PATH` to the SFT checkpoint or base model.
4. Run a CHD GRPO script.

Example:

```bash
source configs/chdfm_paths.env.example
cd frameworks/easyr1
bash examples/train_chd/qwen3_vl_chd_hv_avsd_nonclassic_chd_v21_4gpu_sft_vbo_e5.sh
```

The main CHDFM setting uses `chd_v21.jinja` with `chd_v21.py:compute_score_118`. Vanilla GRPO uses the math prompt and reward function.
