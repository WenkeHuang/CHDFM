# Evaluation Quickstart

SFT constrained-choice evaluation is under:

```text
frameworks/llamafactory/examples/eval/chd/
```

GRPO free-generation evaluation is under:

```text
frameworks/easyr1/eval/scripts/
```

Example:

```bash
source configs/chdfm_paths.env.example
cd frameworks/easyr1/eval/scripts
bash run_hv_avsd_nonclassic_chd_v21_eval_temp05_1024.sh
python summarize_chd_eval.py --base-dir "${CHDFM_EVAL_OUTPUT_ROOT}/grpo/chd_v21"
```

Evaluation outputs should be written outside Git-tracked paths or under ignored output directories.
