# Copyright 2025 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library.
# https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/trainer_seq2seq.py
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
from collections import defaultdict
from types import MethodType
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Seq2SeqTrainer, TrainerCallback
from typing_extensions import override

from ...extras import logging
from ...extras.constants import IGNORE_INDEX
from ..callbacks import SaveProcessorCallback
from ..fp8_utils import configure_fp8_environment, patch_accelerator_for_fp8, verify_fp8_status
from ..trainer_utils import create_custom_optimizer, create_custom_scheduler


if TYPE_CHECKING:
    from torch.utils.data import Dataset
    from transformers import ProcessorMixin
    from transformers.trainer import PredictionOutput

    from ...hparams import FinetuningArguments, ModelArguments, TrainingArguments


logger = logging.get_logger(__name__)


def normalize_weight_map(weight_map: dict[str, float]) -> dict[str, float]:
    if not weight_map:
        return {}

    mean_weight = sum(weight_map.values()) / max(len(weight_map), 1)
    mean_weight = max(mean_weight, 1e-12)
    return {k: float(v) / mean_weight for k, v in weight_map.items()}


def build_difficulty_weight_map(class_loss_map: dict[str, float]) -> dict[str, float]:
    if not class_loss_map:
        return {}

    mean_loss = sum(max(float(loss), 1e-12) for loss in class_loss_map.values()) / max(len(class_loss_map), 1)
    mean_loss = max(mean_loss, 1e-12)
    raw_weights = {label: float(np.sqrt(max(float(loss), 1e-12) / mean_loss)) for label, loss in class_loss_map.items()}
    return normalize_weight_map(raw_weights)


class DistributedWeightedSampler(torch.utils.data.Sampler[int]):
    r"""Distributed weighted sampler with replacement."""

    def __init__(
        self,
        dataset_size: int,
        weights: "torch.Tensor",
        num_replicas: int,
        rank: int,
        seed: int = 0,
    ) -> None:
        self.dataset_size = dataset_size
        self.weights = weights.double()
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0
        self.num_samples = int(np.ceil(self.dataset_size / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas

    def update_weights(self, weights: "torch.Tensor") -> None:
        if len(weights) != self.dataset_size:
            raise ValueError(f"Expected {self.dataset_size} sample weights, got {len(weights)}.")
        self.weights = weights.double()

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(self.weights, self.total_size, replacement=True, generator=generator).tolist()
        indices = indices[self.rank : self.total_size : self.num_replicas]
        return iter(indices)

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch


class ClassQuotaSampler(torch.utils.data.Sampler[int]):
    r"""Builds global-batch class quotas and then flattens them into sample indices."""

    def __init__(
        self,
        class_to_indices: dict[str, list[int]],
        class_quotas: dict[str, int],
        num_samples: int,
        global_batch_size: int,
        num_replicas: int = 1,
        rank: int = 0,
        max_repeat_per_epoch: int | None = None,
        seed: int = 0,
    ) -> None:
        if num_samples <= 0:
            raise ValueError("`num_samples` must be positive for ClassQuotaSampler.")

        if global_batch_size <= 0:
            raise ValueError("`global_batch_size` must be positive for ClassQuotaSampler.")

        if sum(class_quotas.values()) != global_batch_size:
            raise ValueError(
                f"Invalid class quotas: sum={sum(class_quotas.values())} must equal global_batch_size={global_batch_size}."
            )

        self.class_to_indices = class_to_indices
        self.class_quotas = class_quotas
        self.global_num_samples = num_samples
        self.global_batch_size = global_batch_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.max_repeat_per_epoch = max_repeat_per_epoch
        self.seed = seed
        self.epoch = 0
        self.num_samples = int(np.ceil(self.global_num_samples / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas

        for label, quota in self.class_quotas.items():
            if quota <= 0:
                raise ValueError(f"Quota for class `{label}` must be > 0.")
            if label not in self.class_to_indices or len(self.class_to_indices[label]) == 0:
                raise ValueError(f"Class `{label}` has no samples in train dataset.")

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _build_draws_for_class(
        self, indices: list[int], needed: int, generator: "torch.Generator"
    ) -> tuple[list[int], bool]:
        draws: list[int] = []
        overflowed = False
        max_repeat = self.max_repeat_per_epoch if self.max_repeat_per_epoch is not None else 0

        if max_repeat <= 0:
            while len(draws) < needed:
                perm = torch.randperm(len(indices), generator=generator).tolist()
                draws.extend(indices[i] for i in perm)
        else:
            cycles = 0
            while len(draws) < needed and cycles < max_repeat:
                perm = torch.randperm(len(indices), generator=generator).tolist()
                draws.extend(indices[i] for i in perm)
                cycles += 1

            if len(draws) < needed:
                overflowed = True
                remain = needed - len(draws)
                rand_idx = torch.randint(len(indices), (remain,), generator=generator).tolist()
                draws.extend(indices[i] for i in rand_idx)

        return draws[:needed], overflowed

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)

        num_global_batches = int(np.ceil(self.global_num_samples / self.global_batch_size))
        required_by_class = {label: quota * num_global_batches for label, quota in self.class_quotas.items()}

        class_draws: dict[str, list[int]] = {}
        overflowed_classes: list[str] = []
        for label, needed in required_by_class.items():
            draws, overflowed = self._build_draws_for_class(self.class_to_indices[label], needed, generator)
            class_draws[label] = draws
            if overflowed:
                overflowed_classes.append(label)

        if overflowed_classes:
            logger.warning_rank0(
                "ClassQuotaSampler exceeded `class_max_repeat_per_epoch` for classes: "
                f"{sorted(set(overflowed_classes))}. Falling back to additional random draws."
            )

        offsets = {label: 0 for label in self.class_quotas.keys()}
        all_indices: list[int] = []
        for _ in range(num_global_batches):
            batch: list[int] = []
            for label, quota in self.class_quotas.items():
                start = offsets[label]
                end = start + quota
                batch.extend(class_draws[label][start:end])
                offsets[label] = end

            perm = torch.randperm(len(batch), generator=generator).tolist()
            batch = [batch[i] for i in perm]
            all_indices.extend(batch)

        all_indices = all_indices[: self.global_num_samples]
        if len(all_indices) < self.total_size:
            all_indices.extend(all_indices[: self.total_size - len(all_indices)])

        return iter(all_indices[self.rank : self.total_size : self.num_replicas])


class ClassLossTrackerCallback(TrainerCallback):
    r"""Aggregates epoch-level class loss and refreshes difficulty sampler weights."""

    def __init__(self, trainer: "CustomSeq2SeqTrainer") -> None:
        self.trainer = trainer

    @override
    def on_train_begin(self, args, state, control, **kwargs):
        self.trainer._reset_epoch_class_loss_stats()
        self.trainer._set_sampler_epoch(0)

    @override
    def on_epoch_begin(self, args, state, control, **kwargs):
        self.trainer._reset_epoch_class_loss_stats()
        self.trainer._set_sampler_epoch(int(state.epoch or 0))

    @override
    def on_epoch_end(self, args, state, control, **kwargs):
        summary = self.trainer._finalize_epoch_class_loss()
        if not summary:
            self.trainer._reset_epoch_class_loss_stats()
            return

        avg_loss_map, count_map = summary
        next_weights = self.trainer._maybe_refresh_difficulty_sampler(avg_loss_map)
        logs = {
            "epoch_class_sample_loss": avg_loss_map,
            "epoch_class_sample_count": count_map,
        }
        if next_weights:
            logs["epoch_class_sampling_weights"] = next_weights

        if self.trainer.is_world_process_zero():
            self.trainer.log(logs)

        self.trainer._reset_epoch_class_loss_stats()


class CustomSeq2SeqTrainer(Seq2SeqTrainer):
    r"""Inherits Seq2SeqTrainer to compute generative metrics such as BLEU and ROUGE."""

    def __init__(
        self,
        finetuning_args: "FinetuningArguments",
        processor: Optional["ProcessorMixin"],
        model_args: Optional["ModelArguments"] = None,
        gen_kwargs: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        kwargs["processing_class"] = kwargs.pop("tokenizer")
        # Configure FP8 environment if enabled
        training_args: TrainingArguments = kwargs.get("args")
        if training_args.fp8:
            configure_fp8_environment(training_args)
            if getattr(training_args, "fp8_backend", "auto") == "te":
                patch_accelerator_for_fp8()

        super().__init__(**kwargs)
        if processor is not None:
            # avoid wrong loss under gradient accumulation
            # https://github.com/huggingface/transformers/pull/36044#issuecomment-2746657112
            self.model_accepts_loss_kwargs = False

        self.finetuning_args = finetuning_args
        if gen_kwargs is not None:
            # https://github.com/huggingface/transformers/blob/v4.45.0/src/transformers/trainer_seq2seq.py#L287
            self._gen_kwargs = gen_kwargs

        if processor is not None:
            self.add_callback(SaveProcessorCallback(processor))

        if finetuning_args.use_badam:
            from badam import BAdamCallback, clip_grad_norm_old_version  # type: ignore

            self.accelerator.clip_grad_norm_ = MethodType(clip_grad_norm_old_version, self.accelerator)
            self.add_callback(BAdamCallback)

        if finetuning_args.use_dft_loss:
            from ..trainer_utils import dft_loss_func

            self.compute_loss_func = dft_loss_func

        elif finetuning_args.use_eaft_loss:
            from ..trainer_utils import eaft_loss_func

            self.compute_loss_func = lambda outputs, labels, num_items_in_batch=None: eaft_loss_func(
                outputs, labels, num_items_in_batch, finetuning_args.eaft_alpha
            )

        if training_args.fp8 and hasattr(self, "accelerator"):  # verify FP8 status after trainer initialization
            verify_fp8_status(self.accelerator, training_args)

        self._train_class_names: Optional[list[str]] = None
        self._train_class_counts: Optional[dict[str, int]] = None
        self._train_class_display_names: Optional[dict[str, str]] = None
        self._loss_weight_map: Optional[dict[str, float]] = None
        self._difficulty_weight_map: Optional[dict[str, float]] = None
        self._train_sampler_ref: Optional[torch.utils.data.Sampler[int]] = None
        self._epoch_class_loss_sum: dict[str, float] = defaultdict(float)
        self._epoch_class_loss_count: dict[str, int] = defaultdict(int)
        self._warned_label_smoother = False

        self.add_callback(ClassLossTrackerCallback(self))

    @staticmethod
    def _normalize_label_key(label_text: str) -> str:
        return " ".join(label_text.split()).strip().lower()

    def _decode_labels(self, labels: list[list[int]]) -> tuple[list[str], dict[str, int], dict[str, str]]:
        class_names: list[str] = []
        class_counts: dict[str, int] = {}
        class_display_names: dict[str, str] = {}
        for label_ids in labels:
            target_ids = [idx for idx in label_ids if idx != IGNORE_INDEX and idx >= 0]
            label_text = self.processing_class.decode(target_ids, skip_special_tokens=True).strip()
            label_key = self._normalize_label_key(label_text)
            class_names.append(label_key)
            class_counts[label_key] = class_counts.get(label_key, 0) + 1
            class_display_names.setdefault(label_key, label_text or label_key)

        return class_names, class_counts, class_display_names

    def _get_train_class_metadata(self) -> tuple[list[str], dict[str, int], dict[str, str]]:
        if self._train_class_names is None or self._train_class_counts is None or self._train_class_display_names is None:
            labels = self.train_dataset["labels"]
            (
                self._train_class_names,
                self._train_class_counts,
                self._train_class_display_names,
            ) = self._decode_labels(labels)

        return self._train_class_names, self._train_class_counts, self._train_class_display_names

    def _parse_json_float_map(self, raw_json: str | None, name: str) -> Optional[dict[str, float]]:
        if not raw_json:
            return None

        try:
            data = json.loads(raw_json)
            return {self._normalize_label_key(str(k)): float(v) for k, v in data.items()}
        except Exception as err:
            raise ValueError(f"Invalid `{name}`: {err}") from err

    def _parse_json_int_map(self, raw_json: str | None, name: str) -> Optional[dict[str, int]]:
        if not raw_json:
            return None

        try:
            data = json.loads(raw_json)
            return {self._normalize_label_key(str(k)): int(v) for k, v in data.items()}
        except Exception as err:
            raise ValueError(f"Invalid `{name}`: {err}") from err

    def _get_loss_weight_map(self) -> dict[str, float]:
        if self._loss_weight_map is not None:
            return self._loss_weight_map

        class_counts = self._get_train_class_metadata()[1]
        custom = self._parse_json_float_map(self.finetuning_args.class_loss_weights, "class_loss_weights")
        if custom is not None:
            weight_map = custom
            logger.info_rank0(f"Using custom class loss weights: {weight_map}")
        else:
            weight_map = {label: 1.0 / max(count, 1) for label, count in class_counts.items()}
            logger.info_rank0(f"Using inverse-frequency class loss weights: {weight_map}")

        self._loss_weight_map = normalize_weight_map(weight_map)
        return self._loss_weight_map

    def _get_batch_label_keys(self, labels: "torch.Tensor") -> list[str]:
        batch_keys = []
        for row in labels.tolist():
            target_ids = [idx for idx in row if idx != IGNORE_INDEX and idx >= 0]
            label_text = self.processing_class.decode(target_ids, skip_special_tokens=True).strip()
            batch_keys.append(self._normalize_label_key(label_text))
        return batch_keys

    def _get_batch_class_weights(
        self,
        labels: "torch.Tensor",
        device: "torch.device",
        dtype: "torch.dtype",
        label_keys: Optional[list[str]] = None,
    ) -> "torch.Tensor":
        weight_map = self._get_loss_weight_map()
        batch_weights = [weight_map.get(label_key, 1.0) for label_key in (label_keys or self._get_batch_label_keys(labels))]

        return torch.tensor(batch_weights, device=device, dtype=dtype)

    def _should_track_class_losses(self) -> bool:
        return self.finetuning_args.log_class_losses or self.finetuning_args.sampler_type == "difficulty_weighted"

    def _reset_epoch_class_loss_stats(self) -> None:
        self._epoch_class_loss_sum = defaultdict(float)
        self._epoch_class_loss_count = defaultdict(int)

    def _accumulate_epoch_class_loss(self, label_keys: list[str], sample_loss: "torch.Tensor") -> None:
        loss_values = sample_loss.detach().float().cpu().tolist()
        for label_key, loss_value in zip(label_keys, loss_values):
            self._epoch_class_loss_sum[label_key] += float(loss_value)
            self._epoch_class_loss_count[label_key] += 1

    def _format_class_metric_map(self, metric_map: dict[str, float | int]) -> dict[str, float | int]:
        display_names = self._get_train_class_metadata()[2]
        ordered_keys = list(display_names.keys())
        return {display_names[key]: metric_map[key] for key in ordered_keys if key in metric_map}

    def _finalize_epoch_class_loss(self) -> Optional[tuple[dict[str, float], dict[str, int]]]:
        if not self._should_track_class_losses():
            return None

        display_names = self._get_train_class_metadata()[2]
        ordered_keys = list(display_names.keys())
        if not ordered_keys:
            return None

        sum_tensor = torch.tensor(
            [self._epoch_class_loss_sum.get(key, 0.0) for key in ordered_keys],
            dtype=torch.float64,
            device=self.args.device,
        )
        count_tensor = torch.tensor(
            [self._epoch_class_loss_count.get(key, 0) for key in ordered_keys],
            dtype=torch.float64,
            device=self.args.device,
        )

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(sum_tensor, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(count_tensor, op=torch.distributed.ReduceOp.SUM)

        avg_loss_map: dict[str, float] = {}
        count_map: dict[str, int] = {}
        for idx, key in enumerate(ordered_keys):
            count = int(round(float(count_tensor[idx].item())))
            count_map[key] = count
            avg_loss_map[key] = float(sum_tensor[idx].item() / max(count, 1))

        return self._format_class_metric_map(avg_loss_map), self._format_class_metric_map(count_map)

    def _set_sampler_epoch(self, epoch: int) -> None:
        if hasattr(self._train_sampler_ref, "set_epoch"):
            self._train_sampler_ref.set_epoch(epoch)

    def _resolve_rank_world_size(self) -> tuple[int, int]:
        rank = int(getattr(self.args, "process_index", 0))
        world_size = max(int(getattr(self.args, "world_size", 1)), 1)
        return rank, world_size

    def _build_sample_weights(self, class_names: list[str], class_counts: dict[str, int], class_weights: dict[str, float]) -> "torch.Tensor":
        sample_weights = torch.tensor(
            [class_weights.get(label, 1.0 / max(class_counts.get(label, 1), 1)) for label in class_names],
            dtype=torch.double,
        )
        return sample_weights / sample_weights.mean().clamp_min(1e-12)

    def _get_sampler_weight_map(self, sampler_type: str, class_counts: dict[str, int]) -> dict[str, float]:
        if sampler_type == "difficulty_weighted":
            if self._difficulty_weight_map is None:
                self._difficulty_weight_map = {label: 1.0 for label in class_counts.keys()}
            logger.info_rank0(f"Using difficulty sampler weights: {self._difficulty_weight_map}")
            return self._difficulty_weight_map

        class_weights = self._parse_json_float_map(self.finetuning_args.class_sampling_weights, "class_sampling_weights")
        if class_weights is None:
            class_weights = {label: 1.0 / max(count, 1) for label, count in class_counts.items()}
            logger.info_rank0(f"Using inverse-frequency class weights: {class_weights}")
        else:
            logger.info_rank0(f"Using custom class weights: {class_weights}")

        return normalize_weight_map(class_weights)

    def _maybe_refresh_difficulty_sampler(self, avg_loss_map: dict[str, float]) -> Optional[dict[str, float]]:
        if self.finetuning_args.sampler_type != "difficulty_weighted":
            return None

        normalized_loss_map = {self._normalize_label_key(k): float(v) for k, v in avg_loss_map.items()}
        next_weights = build_difficulty_weight_map(normalized_loss_map)
        if not next_weights:
            return None

        self._difficulty_weight_map = next_weights
        class_names, class_counts, display_names = self._get_train_class_metadata()
        sample_weights = self._build_sample_weights(class_names, class_counts, next_weights)
        sampler = self._train_sampler_ref
        if hasattr(sampler, "update_weights"):
            sampler.update_weights(sample_weights)
        else:
            logger.warning_rank0("Difficulty sampler weights could not be refreshed because sampler has no update method.")

        return {display_names[key]: next_weights[key] for key in display_names.keys() if key in next_weights}

    @override
    def create_optimizer(self) -> "torch.optim.Optimizer":
        if self.optimizer is None:
            self.optimizer = create_custom_optimizer(self.model, self.args, self.finetuning_args)
        return super().create_optimizer()

    @override
    def create_scheduler(
        self, num_training_steps: int, optimizer: Optional["torch.optim.Optimizer"] = None
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)

    @override
    def _get_train_sampler(self, *args, **kwargs) -> Optional["torch.utils.data.Sampler"]:
        if self.finetuning_args.disable_shuffling:
            return torch.utils.data.SequentialSampler(self.train_dataset)

        if self.finetuning_args.class_balanced_sampling:
            if self.args.group_by_length:
                logger.warning_rank0("`class_balanced_sampling` overrides `group_by_length`.")

            class_names, class_counts, _ = self._get_train_class_metadata()
            logger.info_rank0(f"Detected class counts for sampler: {class_counts}")
            sampler_type = self.finetuning_args.sampler_type
            rank, world_size = self._resolve_rank_world_size()

            if sampler_type == "class_quota":
                raw_quotas = self._parse_json_int_map(
                    self.finetuning_args.class_quota_per_global_batch, "class_quota_per_global_batch"
                )
                if raw_quotas is None:
                    raise ValueError("`class_quota_per_global_batch` is required when `sampler_type=class_quota`.")

                world_size = max(int(getattr(self.args, "world_size", 1)), 1)
                global_batch_size = int(self.args.per_device_train_batch_size) * world_size
                if sum(raw_quotas.values()) != global_batch_size:
                    raise ValueError(
                        "Invalid class quotas: "
                        f"sum(class_quota_per_global_batch)={sum(raw_quotas.values())} "
                        f"must equal global batch size={global_batch_size}."
                    )

                missing = [label for label in raw_quotas.keys() if label not in class_counts]
                if missing:
                    raise ValueError(f"Class quotas contain labels not in train set: {missing}")

                class_to_indices: dict[str, list[int]] = {}
                for idx, label in enumerate(class_names):
                    class_to_indices.setdefault(label, []).append(idx)

                num_samples = int(np.ceil(len(self.train_dataset) / global_batch_size)) * global_batch_size
                logger.info_rank0(
                    "Using class_quota sampler with quotas per global batch: "
                    f"{raw_quotas}, global_batch_size={global_batch_size}, num_samples={num_samples}, "
                    f"class_max_repeat_per_epoch={self.finetuning_args.class_max_repeat_per_epoch}."
                )
                sampler = ClassQuotaSampler(
                    class_to_indices=class_to_indices,
                    class_quotas=raw_quotas,
                    num_samples=num_samples,
                    global_batch_size=global_batch_size,
                    num_replicas=world_size,
                    rank=rank,
                    max_repeat_per_epoch=self.finetuning_args.class_max_repeat_per_epoch,
                    seed=int(self.args.seed),
                )
                self._train_sampler_ref = sampler
                return sampler

            class_weights = self._get_sampler_weight_map(sampler_type, class_counts)
            sample_weights = self._build_sample_weights(class_names, class_counts, class_weights)
            sampler = DistributedWeightedSampler(
                dataset_size=len(self.train_dataset),
                weights=sample_weights,
                num_replicas=world_size,
                rank=rank,
                seed=int(self.args.seed),
            )
            self._train_sampler_ref = sampler
            return sampler

        sampler = super()._get_train_sampler(*args, **kwargs)
        self._train_sampler_ref = sampler
        return sampler

    @override
    def compute_loss(self, model, inputs, *args, **kwargs):
        loss_type = self.finetuning_args.loss_type
        if loss_type == "ce" and not self._should_track_class_losses():
            return super().compute_loss(model, inputs, *args, **kwargs)

        if self.label_smoother is not None:
            if not self._warned_label_smoother:
                logger.warning_rank0("Custom SFT loss is disabled because label smoother is active.")
                self._warned_label_smoother = True
            return super().compute_loss(model, inputs, *args, **kwargs)

        labels = inputs.get("labels")
        if labels is None or not isinstance(labels, torch.Tensor):
            return super().compute_loss(model, inputs, *args, **kwargs)

        return_outputs = bool(kwargs.get("return_outputs", False))
        outputs = model(**inputs)

        logits = outputs.get("logits") if isinstance(outputs, dict) else getattr(outputs, "logits", None)
        if logits is None:
            loss = outputs.get("loss") if isinstance(outputs, dict) else outputs[0]
            return (loss, outputs) if return_outputs else loss

        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        token_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="none",
            ignore_index=IGNORE_INDEX,
        ).view(shift_labels.size())

        valid_mask = ((shift_labels != IGNORE_INDEX) & (shift_labels >= 0)).to(token_loss.dtype)
        if loss_type == "focal":
            pt = torch.exp(-token_loss)
            token_loss = ((1.0 - pt).clamp_min(0.0) ** float(self.finetuning_args.focal_gamma)) * token_loss

        denom = valid_mask.sum(dim=1).clamp_min(1.0)
        sample_loss = (token_loss * valid_mask).sum(dim=1) / denom
        label_keys = self._get_batch_label_keys(labels)

        if self._should_track_class_losses():
            self._accumulate_epoch_class_loss(label_keys, sample_loss)

        if loss_type == "ce":
            loss = sample_loss.mean()
        else:
            class_weights = self._get_batch_class_weights(labels, sample_loss.device, sample_loss.dtype, label_keys)
            loss = (sample_loss * class_weights).mean()

        return (loss, outputs) if return_outputs else loss

    @override
    def prediction_step(
        self,
        model: "torch.nn.Module",
        inputs: dict[str, Union["torch.Tensor", Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[list[str]] = None,
        **gen_kwargs,
    ) -> tuple[Optional[float], Optional["torch.Tensor"], Optional["torch.Tensor"]]:
        r"""Remove the prompt part in the generated tokens.

        Subclass and override to inject custom behavior.
        """
        if self.args.predict_with_generate:  # do not pass labels to model when generate
            labels = inputs.pop("labels", None)
        else:
            labels = inputs.get("labels")

        loss, generated_tokens, _ = super().prediction_step(
            model, inputs, prediction_loss_only=prediction_loss_only, ignore_keys=ignore_keys, **gen_kwargs
        )
        if generated_tokens is not None and self.args.predict_with_generate:
            generated_tokens[:, : inputs["input_ids"].size(-1)] = self.processing_class.pad_token_id
            generated_tokens = generated_tokens.contiguous()

        return loss, generated_tokens, labels

    def save_predictions(
        self, dataset: "Dataset", predict_results: "PredictionOutput", skip_special_tokens: bool = True
    ) -> None:
        r"""Save model predictions to `output_dir`.

        A custom behavior that not contained in Seq2SeqTrainer.
        """
        if not self.is_world_process_zero():
            return

        output_prediction_file = os.path.join(self.args.output_dir, "generated_predictions.jsonl")
        logger.info_rank0(f"Saving prediction results to {output_prediction_file}")

        labels = np.where(
            predict_results.label_ids != IGNORE_INDEX, predict_results.label_ids, self.processing_class.pad_token_id
        )
        preds = np.where(
            predict_results.predictions != IGNORE_INDEX,
            predict_results.predictions,
            self.processing_class.pad_token_id,
        )

        for i in range(len(preds)):
            pad_len = np.nonzero(preds[i] != self.processing_class.pad_token_id)[0]
            if len(pad_len):  # move pad token to last
                preds[i] = np.concatenate((preds[i][pad_len[0] :], preds[i][: pad_len[0]]), axis=-1)

        decoded_preds = self.processing_class.batch_decode(preds, skip_special_tokens=skip_special_tokens)
        decoded_labels = self.processing_class.batch_decode(labels, skip_special_tokens=skip_special_tokens)
        try:
            decoded_inputs = self.processing_class.batch_decode(dataset["input_ids"], skip_special_tokens=False)
        except Exception as err:
            logger.warning_rank0(f"Failed to decode inputs for predictions: {err}")
            decoded_inputs = [""] * len(decoded_preds)

        with open(output_prediction_file, "w", encoding="utf-8") as f:
            for text, pred, label in zip(decoded_inputs, decoded_preds, decoded_labels):
                f.write(json.dumps({"prompt": text, "predict": pred, "label": label}, ensure_ascii=False) + "\n")
