# CHD Evaluation Scripts

This directory contains the free-generation evaluation entry points used for
GRPO checkpoints. Generated predictions and summaries should be written to
`${CHDFM_EVAL_OUTPUT_ROOT}` or another ignored output directory.

Suggested output layout:

- `grpo/<experiment>/<protocol>/{test,ood}/`
- `sft/<experiment>/<protocol>/{test,ood}/`

Common protocols include `temp0.5_max1024` and `temp0_max1024`.
