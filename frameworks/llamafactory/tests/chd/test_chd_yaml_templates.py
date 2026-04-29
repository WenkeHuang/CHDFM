from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2] / "examples"


def test_new_chd_yaml_templates_parse():
    yaml_paths = [
        ROOT / "train_full" / "qwen3vl_chd_fullft_baseline.yaml",
        ROOT / "train_full" / "qwen3vl_chd_fullft_class_quota.yaml",
        ROOT / "train_full" / "qwen3vl_chd_fullft_weighted_sampler.yaml",
        ROOT / "train_full" / "qwen3vl_chd_fullft_difficulty_sampler.yaml",
        ROOT / "eval" / "qwen3vl_chd_eval_constrained.yaml",
        ROOT / "eval" / "qwen3vl_chd_eval_epochs.yaml",
    ]

    for path in yaml_paths:
        content = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(content, dict)
        assert content
