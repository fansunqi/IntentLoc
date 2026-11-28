"""HF Trainer with IntentLoc-specific optimizer groups, sampling and logging."""

from functools import wraps
from typing import Optional

import torch
from transformers import Trainer
from transformers.trainer_pt_utils import LengthGroupedSampler, get_parameter_names

try:
    from transformers.trainer import ALL_LAYERNORM_LAYERS
except ImportError:  # transformers >= 4.53
    ALL_LAYERNORM_LAYERS = [torch.nn.LayerNorm]

from intentloc.constants import END_OF_TURN_TOKEN
from intentloc.utils import rank0_print

HEAD_PARAM_MARKERS = ("intentloc_head", "embed_tokens")
CROSSHAIR_PARAM_MARKERS = ("crosshair.",)


class IntentLocTrainer(Trainer):
    """
    * Optional separate learning rates (stage 2):
        - VLM backbone:                         ``learning_rate``
        - IntentLoc head + token embeddings:    ``learning_rate_head``
        - crosshair MLPs / spatial scales:      ``learning_rate_crosshair``
    * Length-grouped sampling (``group_by_modality_length``).
    * Saves checkpoints with ``<|diff_marker|>`` as EOS, matching the chat format.
    * Logs the individual loss terms.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._save = self._with_end_of_turn_eos(self._save)
        self.save_model = self._with_end_of_turn_eos(self.save_model)

    # -- saving ----------------------------------------------------------------

    def _with_end_of_turn_eos(self, func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            tokenizer = self.processing_class.tokenizer
            config, gen_config = self.model.config, getattr(self.model, "generation_config", None)
            old = (config.eos_token_id, tokenizer.eos_token, gen_config.eos_token_id if gen_config else None)
            eos_id = tokenizer.convert_tokens_to_ids(END_OF_TURN_TOKEN)
            try:
                config.eos_token_id = [eos_id]
                tokenizer.eos_token = END_OF_TURN_TOKEN
                if gen_config is not None:
                    gen_config.eos_token_id = [eos_id]
                return func(*args, **kwargs)
            finally:
                config.eos_token_id, tokenizer.eos_token = old[0], old[1]
                if gen_config is not None:
                    gen_config.eos_token_id = old[2]

        return wrapper

    # -- sampling --------------------------------------------------------------

    def _get_train_sampler(self, *args, **kwargs) -> Optional[torch.utils.data.Sampler]:
        if getattr(self.args, "group_by_modality_length", False):
            return LengthGroupedSampler(
                self.args.train_batch_size * self.args.gradient_accumulation_steps,
                dataset=self.train_dataset,
                lengths=self.train_dataset.modality_lengths,
            )
        return super()._get_train_sampler(*args, **kwargs)

    # -- optimizer -------------------------------------------------------------

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer
        if getattr(self.args, "learning_rate_head", None) is None:
            return super().create_optimizer()

        decay = set(n for n in get_parameter_names(self.model, ALL_LAYERNORM_LAYERS) if "bias" not in n)
        lr = {
            "backbone": self.args.learning_rate,
            "head": self.args.learning_rate_head,
            "crosshair": self.args.learning_rate_crosshair,
        }
        buckets = {(g, d): [] for g in lr for d in (True, False)}
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if any(m in name for m in CROSSHAIR_PARAM_MARKERS):
                group = "crosshair"
            elif any(m in name for m in HEAD_PARAM_MARKERS):
                group = "head"
            else:
                group = "backbone"
            buckets[(group, name in decay)].append(param)

        param_groups = [
            {"params": params, "lr": lr[group], "weight_decay": self.args.weight_decay if is_decay else 0.0}
            for (group, is_decay), params in buckets.items()
            if params
        ]
        for group in lr:
            # ZeRO-3 partitions parameters; ds_numel holds the full size.
            n = sum(getattr(p, "ds_numel", p.numel()) for (g, _), ps in buckets.items() if g == group for p in ps)
            rank0_print(f"[optimizer] {group}: lr={lr[group]}, {n / 1e6:.1f}M params")
        optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)
        optimizer_kwargs.pop("lr", None)
        self.optimizer = optimizer_cls(param_groups, **optimizer_kwargs)
        return self.optimizer

    # -- logging ---------------------------------------------------------------

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
        step = self.state.global_step
        if (
            self.accelerator.sync_gradients
            and step > 0
            and step % self.args.logging_steps == 0
            and step != getattr(self, "_last_breakdown_step", -1)
        ):
            self._last_breakdown_step = step
            inner = model.module if hasattr(model, "module") else model
            logs = {
                f"loss_breakdown/{k}": v.float().item()
                for k, v in (getattr(inner, "_last_losses", None) or {}).items()
                if v is not None
            }
            if logs:
                self.log(logs)
        return loss
