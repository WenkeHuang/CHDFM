# CHD SFT 实验说明

## 任务范围

- 任务：4 类 CHD 超声图像分类
- 模型：Qwen3-VL
- 训练阶段：full SFT
- vision tower：全部参与训练
- 训练轮次：3 epochs
- 当前阶段不做 GRPO

## 数据说明

- 训练测试数据名：`chd_classic_purify_train_test_70_30_sft`
- 训练集：`${CHDFM_DATA_ROOT}/chd_mixup_split/chd_classic_purify_train_test_70_30_sft/train.jsonl`
- 测试集：`${CHDFM_DATA_ROOT}/chd_mixup_split/chd_classic_purify_train_test_70_30_sft/test.jsonl`
- 图像目录：`${CHDFM_DATA_ROOT}/chd_mixup_split/chd_classic_purify_train_test_70_30_sft`

训练集类别分布：

- `Normal`: 1049
- `Functional Single Ventricle`: 750
- `Hypoplastic Ventricles`: 162
- `Atrioventricular Septal Defect`: 248

测试集类别分布：

- `Normal`: 451
- `Functional Single Ventricle`: 441
- `Hypoplastic Ventricles`: 45
- `Atrioventricular Septal Defect`: 38

## 当前最优实验

目前已经完成的实验里，效果最好的是：

- 实验名：`round01_exp3_weighted_ce_n18_f20_h14_a12`
- 配置文件：`saves/qwen3-vl-chd/full/chd_small_loop_104408/round01_exp3_weighted_ce_n18_f20_h14_a12/config.yaml`
- 最终模型目录：`saves/qwen3-vl-chd/full/chd_small_loop_104408/round01_exp3_weighted_ce_n18_f20_h14_a12/train_output`
- 评估结果：`saves/qwen3-vl-chd/full/chd_small_loop_104408/round01_exp3_weighted_ce_n18_f20_h14_a12/eval/metrics.json`

最优指标：

- `accuracy = 0.939487`
- `HV recall = 0.333333`
- `AVSD recall = 0.736842`

后续尝试过的 `r4`、更激进 quota、weighted sampler、HV push 分支，整体都没有超过这组。

## 这组为什么最好

相对基础配置 `examples/train_full/qwen3vl_full_sft_purify_quota_e3.yaml`，这组最优实验主要做了两类改动：

1. 采样策略仍然是 `class_quota`
2. 每个 global batch 的类别配额从 `20/20/12/12` 改成 `18/20/14/12`
3. loss 从普通 `ce` 改成 `weighted_ce`
4. 类别 loss 权重改成：
   - `Normal = 1.0`
   - `Functional Single Ventricle = 1.0`
   - `Hypoplastic Ventricles = 3.0`
   - `Atrioventricular Septal Defect = 2.0`
5. `class_max_repeat_per_epoch` 保持 `3`

核心理解：

- 这是一个“温和偏置”的方案
- 适当增加了 `HV` 的采样配额
- 同时提高了 `HV` 和 `AVSD` 的 loss 权重
- 但没有像后续实验那样把分布推得过猛

所以它兼顾了：

- 整体准确率不掉
- `AVSD` 提升明显
- `HV` 也比基线更高

## 当前最优训练参数

模型与训练主参数：

- 模型：`${CHDFM_MODEL_ROOT}/Qwen3-VL-4B-Instruct`
- 模板：`qwen3_vl_nothink`
- `finetuning_type: full`
- `freeze_vision_tower: false`
- `freeze_multi_modal_projector: false`
- `freeze_language_model: false`
- `deepspeed: examples/deepspeed/ds_z2_config.json`
- `per_device_train_batch_size: 16`
- `gradient_accumulation_steps: 1`
- 训练 GPU：`0,3,6,7`
- global batch size：`64`
- `learning_rate: 1e-5`
- `num_train_epochs: 3`
- `lr_scheduler_type: cosine`
- `warmup_ratio: 0.1`
- `bf16: true`
- `cutoff_len: 2048`

图像相关参数：

- `image_min_pixels: 262144`
- `image_max_pixels: 4194304`

采样参数：

- `class_balanced_sampling: true`
- `sampler_type: class_quota`
- `class_quota_per_global_batch = {"Normal": 18, "Functional Single Ventricle": 20, "Hypoplastic Ventricles": 14, "Atrioventricular Septal Defect": 12}`
- `class_max_repeat_per_epoch: 3`

loss 参数：

- `loss_type: weighted_ce`
- `class_loss_weights = {"Normal": 1.0, "Functional Single Ventricle": 1.0, "Hypoplastic Ventricles": 3.0, "Atrioventricular Septal Defect": 2.0}`

## 启动命令模板

如果要直接复现当前最优配置，可以用：

```bash
source ${CONDA_SH:-/path/to/conda.sh}
conda activate llama_sft
cd ${CHDFM_REPO_ROOT}/frameworks/llamafactory

CUDA_VISIBLE_DEVICES=0,3,6,7 llamafactory-cli train ${CHDFM_REPO_ROOT}/frameworks/llamafactory/saves/qwen3-vl-chd/full/chd_small_loop_104408/round01_exp3_weighted_ce_n18_f20_h14_a12/config.yaml
```

## 评估方式

评估脚本：

- `scripts/chd_constrained_choice_eval.py`

这套评估不是自由生成，而是“强约束四分类”：

- `Normal`
- `Functional Single Ventricle`
- `Hypoplastic Ventricles`
- `Atrioventricular Septal Defect`

也就是说，解码时只允许输出这四个标签之一，所以这里的结果可以直接看作严格分类结果，不存在开放式回答乱输出的问题。

示例命令：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/chd_constrained_choice_eval.py \
  --model-path ${CHDFM_REPO_ROOT}/frameworks/llamafactory/saves/qwen3-vl-chd/full/chd_small_loop_104408/round01_exp3_weighted_ce_n18_f20_h14_a12/train_output \
  --test-jsonl ${CHDFM_DATA_ROOT}/chd_mixup_split/chd_classic_purify_train_test_70_30_sft/test.jsonl \
  --output-dir /tmp/chd_eval_best
```

## 当前主要错误模式

在最优实验里，弱势类别的主要混淆如下：

- `HV -> FSV`: 22
- `HV -> Normal`: 6
- `HV -> AVSD`: 2
- `AVSD -> FSV`: 8

因此当前最核心的问题是：

- `Hypoplastic Ventricles` 仍然大量被模型吸收到 `Functional Single Ventricle`

## 已经验证效果不好的方向

以下方向已经跑过，结果都不如当前最优实验：

- 单独把 `class_max_repeat_per_epoch` 从 `3` 提到 `4`
- 更激进的 quota 配置配合 `r4`
- weighted sampler 版本
- 一部分更强的 HV push 方案

结论是：

- 不能只靠“更猛地重复抽小类”来提 `HV`
- 推得太狠会让整体精度和 `AVSD` 一起掉

## 后续实验建议

如果继续做实验，建议遵守下面几条：

1. 所有新实验都从 `round01_exp3_weighted_ce_n18_f20_h14_a12` 出发
2. 一次只改一个主因素，不要多个变量同时绑死
3. 所有比较都继续使用 constrained 4-class eval
4. 后续训练不要保存中间 checkpoint

## checkpoint 规则

当前项目里后续脚本已经改成：

- `save_strategy: no`
- `save_only_model: true`

也就是：

- 不再保存 `checkpoint-35`、`checkpoint-70`、`checkpoint-105`
- 只保留最终模型文件和评估结果
