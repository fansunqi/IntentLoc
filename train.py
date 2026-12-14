"""Train IntentLoc-GUI (stage 1 warm start or stage 2 joint SFT).

Stage 1: freeze the VLM, train the IntentLoc head (+ new token embeddings).
Stage 2: train everything with separate learning rates for backbone / head / crosshairs.
See scripts/train_stage{1,2}_*.sh for the exact recipes.
"""

import inspect
import os
import pathlib
from dataclasses import dataclass, field
from typing import Optional

import torch
import transformers
from PIL import ImageFile
from transformers import AutoProcessor, AutoTokenizer

from intentloc.constants import (
    ADDITIONAL_SPECIAL_TOKENS,
    PLACEHOLDER_END_TOKEN,
    PLACEHOLDER_START_TOKEN,
    PLACEHOLDER_TOKEN,
)
from intentloc.dataset import DataCollator, GroundingDataset
from intentloc.embodied_dataset import EmbodiedREGDataset
from intentloc.modeling_intentloc import IntentLocForConditionalGeneration
from intentloc.trainer import IntentLocTrainer
from intentloc.utils import rank0_print

ImageFile.LOAD_TRUNCATED_IMAGES = True
torch.multiprocessing.set_sharing_strategy("file_system")


@dataclass
class ModelArguments:
    model_name_or_path: str = field(
        metadata={"help": "Qwen2.5-VL-Instruct (stage 1) or an IntentLoc checkpoint (stage 2)."}
    )
    attn_implementation: str = field(default="flash_attention_2")
    # Architecture; only used when the checkpoint does not define it yet (stage 1).
    intentloc_num_layers: Optional[int] = field(default=None, metadata={"help": "Encoder and decoder depth L."})
    intentloc_num_heads: Optional[int] = field(default=None, metadata={"help": "Attention heads K."})
    use_dual_visual_fusion: Optional[bool] = field(default=None)
    use_crosshair: Optional[bool] = field(default=None, metadata={"help": "False = vanilla cross-attention."})
    target_distribution: Optional[str] = field(
        default=None,
        metadata={"help": "uniform (Eq. 6, GUI) or gaussian (IntentLoc-Embodied)."},
    )
    gaussian_sigma: Optional[float] = field(
        default=None, metadata={"help": "Gaussian target width, in patches."}
    )


@dataclass
class DataArguments:
    data_path: str = field(metadata={"help": "YAML data mixture (see configs/data) or a single JSON file."})
    task: str = field(
        default="gui",
        metadata={"help": "gui: GUI-Actor-format JSON. reg: Embodied-R1 parquet (natural images)."},
    )
    min_pixels: int = field(default=3136)
    max_pixels: int = field(default=5720064)
    max_conv_turns: int = field(default=10)


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    model_max_length: int = field(default=24576)
    group_by_modality_length: bool = field(default=True)
    tune_backbone: bool = field(
        default=False,
        metadata={"help": "False: stage 1 (only head + new token embeddings). True: stage 2 (all parameters)."},
    )
    lm_loss_weight: float = field(default=0.0, metadata={"help": "<= 0 disables the LM loss on the action text."})
    patch_loss_weight: float = field(default=1.0)
    crosshair_loss_weight: float = field(default=0.1)
    learning_rate_head: Optional[float] = field(
        default=None, metadata={"help": "If set, use separate LRs for backbone / head / crosshairs."}
    )
    learning_rate_crosshair: float = field(default=5e-5)


def add_special_tokens(tokenizer, model) -> None:
    """Add the placeholder tokens; new embeddings are initialized to the mean embedding."""
    n_new = tokenizer.add_special_tokens({"additional_special_tokens": ADDITIONAL_SPECIAL_TOKENS})
    model.resize_token_embeddings(len(tokenizer))
    model.config.vocab_size = len(tokenizer)
    if n_new > 0:
        for emb in (model.get_input_embeddings().weight.data, model.get_output_embeddings().weight.data):
            emb[-n_new:] = emb[:-n_new].mean(dim=0, keepdim=True)
    model.config.placeholder_token_id = tokenizer.convert_tokens_to_ids(PLACEHOLDER_TOKEN)
    model.config.placeholder_start_token_id = tokenizer.convert_tokens_to_ids(PLACEHOLDER_START_TOKEN)
    model.config.placeholder_end_token_id = tokenizer.convert_tokens_to_ids(PLACEHOLDER_END_TOKEN)


def configure_trainable_parameters(model, training_args) -> None:
    if training_args.tune_backbone:
        for p in model.parameters():
            p.requires_grad = True
        return
    for p in model.parameters():
        p.requires_grad = False
    for p in model.intentloc_head.parameters():
        p.requires_grad = True
    # Only the rows of the newly added tokens receive gradients.
    embedding = model.get_input_embeddings().weight
    embedding.requires_grad = True
    n_new = len(ADDITIONAL_SPECIAL_TOKENS)

    def keep_new_rows(grad):
        grad[:-n_new] = 0.0
        return grad

    embedding.register_hook(keep_new_rows)


def apply_liger_kernels() -> None:
    """Optional: Liger RMSNorm / SwiGLU / M-RoPE kernels (must run before model init)."""
    try:
        from liger_kernel.transformers import LigerRMSNorm, LigerSwiGLUMLP
        from liger_kernel.transformers.qwen2vl_mrope import liger_multimodal_rotary_pos_emb
    except ImportError:
        rank0_print("liger-kernel not installed; using the default kernels.")
        return
    from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as m

    m.Qwen2RMSNorm = LigerRMSNorm
    m.Qwen2MLP = LigerSwiGLUMLP
    m.apply_multimodal_rotary_pos_emb = liger_multimodal_rotary_pos_emb
    rank0_print("Applied liger-kernel to Qwen2.5-VL (RMSNorm, SwiGLU, M-RoPE).")


def patch_checkpoint_metadata_check() -> None:
    """ZeRO-3 + non-reentrant activation checkpointing compatibility.

    ZeRO-3 re-partitions parameters after the forward pass, so the recomputed
    forward sees different tensor metadata; disable that sanity check.
    """
    import torch.utils.checkpoint as ckpt

    for _, obj in inspect.getmembers(ckpt, inspect.isclass):
        if hasattr(obj, "check_recomputed_tensors_match"):
            obj.check_recomputed_tensors_match = lambda self, *a, **kw: None


def train():
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    if os.environ.get("INTENTLOC_DISABLE_LIGER", "0") != "1":
        apply_liger_kernels()
    from intentloc.deepspeed_patch import apply_zero_hook_count_patch

    apply_zero_hook_count_patch()

    config = transformers.AutoConfig.from_pretrained(model_args.model_name_or_path)
    for name in ("intentloc_num_layers", "intentloc_num_heads", "use_dual_visual_fusion",
                 "use_crosshair", "target_distribution", "gaussian_sigma"):
        value = getattr(model_args, name)
        if value is not None:
            setattr(config, name, value)
    config.crosshair_loss_weight = training_args.crosshair_loss_weight
    model = IntentLocForConditionalGeneration.from_pretrained(
        model_args.model_name_or_path,
        config=config,
        attn_implementation=model_args.attn_implementation,
        torch_dtype=torch.bfloat16 if training_args.bf16 else None,
    )
    model.config.use_cache = False
    model.set_loss_weights(
        lm=training_args.lm_loss_weight,
        patch=training_args.patch_loss_weight,
        crosshair=training_args.crosshair_loss_weight,
    )

    # Resize the vocabulary first: it replaces the embedding parameters, so
    # gradient hooks / requires_grad must be configured afterwards.
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path, model_max_length=training_args.model_max_length, padding_side="right"
    )
    add_special_tokens(tokenizer, model)

    if training_args.gradient_checkpointing:
        patch_checkpoint_metadata_check()
        training_args.gradient_checkpointing_kwargs = {"use_reentrant": False}
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    configure_trainable_parameters(model, training_args)

    processor = AutoProcessor.from_pretrained(
        model_args.model_name_or_path, min_pixels=data_args.min_pixels, max_pixels=data_args.max_pixels
    )
    processor.tokenizer = tokenizer

    dataset_cls = EmbodiedREGDataset if data_args.task == "reg" else GroundingDataset
    train_dataset = dataset_cls(data_args.data_path, tokenizer, processor, data_args)
    trainer = IntentLocTrainer(
        model=model,
        args=training_args,
        processing_class=processor,
        train_dataset=train_dataset,
        data_collator=DataCollator(tokenizer),
    )
    resume = bool(list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")))
    trainer.train(resume_from_checkpoint=resume or None)
    trainer.save_state()
    model.config.use_cache = True
    trainer.save_model(training_args.output_dir)
    rank0_print(f"Model saved to {training_args.output_dir}")


if __name__ == "__main__":
    train()
