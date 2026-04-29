import math

import pytest
import torch

from llamafactory.train.sft.trainer import ClassQuotaSampler, DistributedWeightedSampler, build_difficulty_weight_map


def test_build_difficulty_weight_map_uses_sqrt_and_mean_normalization():
    weights = build_difficulty_weight_map({"normal": 1.0, "fsv": 4.0, "hv": 9.0, "avsd": 16.0})

    assert pytest.approx(sum(weights.values()) / len(weights), rel=1e-6) == 1.0
    assert weights["normal"] < weights["fsv"] < weights["hv"] < weights["avsd"]
    assert pytest.approx(weights["avsd"] / weights["normal"], rel=1e-6) == math.sqrt(16.0)


def test_distributed_weighted_sampler_can_refresh_weights():
    sampler = DistributedWeightedSampler(
        dataset_size=4,
        weights=torch.tensor([0.0, 0.0, 0.0, 1.0]),
        num_replicas=1,
        rank=0,
        seed=7,
    )
    assert set(iter(sampler)) == {3}

    sampler.update_weights(torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert set(iter(sampler)) == {0}


def test_class_quota_sampler_respects_global_quota_under_ddp_split():
    class_to_indices = {
        "normal": [0, 1, 2, 3],
        "hv": [4, 5, 6, 7],
    }
    kwargs = dict(
        class_to_indices=class_to_indices,
        class_quotas={"normal": 2, "hv": 2},
        num_samples=8,
        global_batch_size=4,
        num_replicas=2,
        seed=0,
    )
    rank0 = list(ClassQuotaSampler(rank=0, **kwargs))
    rank1 = list(ClassQuotaSampler(rank=1, **kwargs))
    merged = [item for pair in zip(rank0, rank1) for item in pair]

    assert len(rank0) == 4
    assert len(rank1) == 4
    assert len(merged) == 8
    assert sum(idx in class_to_indices["normal"] for idx in merged) == 4
    assert sum(idx in class_to_indices["hv"] for idx in merged) == 4
