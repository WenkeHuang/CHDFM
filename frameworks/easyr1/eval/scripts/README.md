# CHD Eval

当前统一评测目录：

- `sft/`
- `grpo/`
- `commercial/`
- `archive/`

目录约定：

- `sft/<experiment>/epoch_01|epoch_02|...|epoch_05/{test,ood}/`
- `sft/<experiment>/final/{test,ood}/`
- `grpo/<experiment>/<protocol>/{test,ood}/`
- `commercial/<model>/{test,ood}/`
- `commercial/<model>/{test,ood}/raw/`：保留原始重试、拆分结果或中间文件
- `commercial/summary/`：商业模型汇总图表与 CSV
- `archive/`：历史旧目录、旧版对比、临时目录、迁移前遗留结果

命名建议：

- `experiment` 只表示训练设定，例如 `hv_avsd_nonclassic_math_vanilla_step40`
- `protocol` 只表示评测协议，例如 `temp0.5_max1024`、`temp0_max1024`、`temp10_max1024`、`greedy_thinking`

统一索引：

- `eval_registry.csv`：当前迁移后的结果注册表

当前查看建议：

1. 先看 `eval_registry.csv`
2. `SFT` 结果去 `sft/`
3. `GRPO` 结果去 `grpo/`
4. 商业模型结果去 `commercial/`
5. 旧结果只去 `archive/` 查
