"""IntentLoc: intent-level object detection on top of Qwen2.5-VL.

Paper terminology (Section 4) and where it lives in this file:

* Dual visual feature fusion, Eq. (1)        -> :class:`DualVisualFusion`
* Visual memory encoder                      -> :class:`VisualMemoryEncoder`
* Crosshair Attention decoder, Eq. (2)-(5)   -> :class:`CrosshairAttentionDecoder`
* Layer-wise crosshair supervision, Eq. (7)  -> :func:`crosshair_loss`
* Direct Cross-Attention Readout, Eq. (8)    -> :class:`DirectCrossAttentionReadout`
* Patch loss, Eq. (9)                        -> :func:`patch_kl_loss`

The semantic query q^(0) is the last-layer VLM hidden state of the placeholder
token; the raw visual tokens are the vision-encoder outputs and the
contextualized visual tokens are their last-layer VLM hidden states.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLCausalLMOutputWithPast,
    Qwen2_5_VLForConditionalGeneration,
)

try:
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
except ImportError:  # optional dependency
    LigerFusedLinearCrossEntropyLoss = None


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# canonical name -> (name used by pre-release checkpoints, default)
_CONFIG_FIELDS = {
    "intentloc_num_layers": ("groundingdino_num_layers", 3),
    "intentloc_num_heads": ("groundingdino_num_attention_heads", 8),
    "intentloc_dropout": ("groundingdino_dropout", 0.1),
    "intentloc_ffn_dim": ("groundingdino_ffn_dim", None),
    "use_dual_visual_fusion": ("use_dual_visual", True),
    "use_crosshair": ("use_spatial_query", True),
    "crosshair_loss_weight": ("spatial_ref_loss_weight", 0.1),
    "target_distribution": (None, "uniform"),
    "gaussian_sigma": (None, 1.5),
    "placeholder_token_id": ("pointer_pad_token_id", None),
    "placeholder_start_token_id": ("pointer_start_token_id", None),
    "placeholder_end_token_id": ("pointer_end_token_id", None),
}
_LEGACY_ONLY_CONFIG_FIELDS = (
    "groundingdino_projection_dim",
    "patch_distribution_head",
    "detach_visual_ctx",
)


def resolve_intentloc_config(config) -> None:
    """Fill IntentLoc fields in-place, translating pre-release field names."""
    for name, (legacy_name, default) in _CONFIG_FIELDS.items():
        value = getattr(config, name, None)
        legacy_value = getattr(config, legacy_name, None) if legacy_name else None
        if value is None:
            value = legacy_value if legacy_value is not None else default
        setattr(config, name, value)
        if legacy_name and hasattr(config, legacy_name):
            delattr(config, legacy_name)
    for legacy_name in _LEGACY_ONLY_CONFIG_FIELDS:
        if hasattr(config, legacy_name):
            delattr(config, legacy_name)


# Regex renames applied by `from_pretrained` so that pre-release checkpoints
# (head stored as `multi_patch_pointer_head.*`) load into this implementation.
# Keys of the last decoder layer's value path / FFN and of `dec_final_norm`
# have no counterpart here (they never influence the output) and are dropped.
_LEGACY = r"^multi_patch_pointer_head\."
LEGACY_KEY_MAPPING: Dict[str, str] = {
    _LEGACY + r"visual_gate$": "intentloc_head.fusion_gate.gate_logit",
    _LEGACY + r"output_head_logits$": "intentloc_head.readout.head_mixing_logits",
    _LEGACY + r"enc_attn\.(\d+)\.": r"intentloc_head.encoder.layers.\1.self_attn.",
    _LEGACY + r"enc_attn_norm\.(\d+)\.": r"intentloc_head.encoder.layers.\1.attn_norm.",
    _LEGACY + r"enc_ffn\.(\d+)\.0\.": r"intentloc_head.encoder.layers.\1.ffn.fc1.",
    _LEGACY + r"enc_ffn\.(\d+)\.3\.": r"intentloc_head.encoder.layers.\1.ffn.fc2.",
    _LEGACY + r"enc_ffn_norm\.(\d+)\.": r"intentloc_head.encoder.layers.\1.ffn_norm.",
    _LEGACY + r"enc_final_norm\.": "intentloc_head.encoder.final_norm.",
    _LEGACY + r"dec_attn\.(\d+)\.": r"intentloc_head.decoder.layers.\1.cross_attn.",
    _LEGACY + r"dec_attn_norm\.(\d+)\.": r"intentloc_head.decoder.layers.\1.attn_norm.",
    _LEGACY + r"dec_ffn\.(\d+)\.0\.": r"intentloc_head.decoder.layers.\1.ffn.fc1.",
    _LEGACY + r"dec_ffn\.(\d+)\.3\.": r"intentloc_head.decoder.layers.\1.ffn.fc2.",
    _LEGACY + r"dec_ffn_norm\.(\d+)\.": r"intentloc_head.decoder.layers.\1.ffn_norm.",
    _LEGACY + r"dec_final_norm\.": "intentloc_head.unused_legacy.dec_final_norm.",
    _LEGACY + r"ref_head\.(\d+)\.0\.": r"intentloc_head.decoder.layers.\1.crosshair.fc1.",
    _LEGACY + r"ref_head\.(\d+)\.2\.": r"intentloc_head.decoder.layers.\1.crosshair.fc2.",
    _LEGACY + r"spatial_scale\.(\d+)$": r"intentloc_head.decoder.layers.\1.crosshair.spatial_scale",
}


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class MultiheadAttention(nn.Module):
    """Multi-head attention with the parameter layout of ``nn.MultiheadAttention``.

    ``out_proj`` can be omitted for the last decoder layer, whose attention
    logits are read out directly by DCAR and whose output is never used.
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float, with_output: bool = True):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model={d_model} is not divisible by num_heads={num_heads}")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout
        self.in_proj_weight = nn.Parameter(torch.empty(3 * d_model, d_model))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * d_model))
        self.out_proj = nn.Linear(d_model, d_model) if with_output else None

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        return x.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

    def project(self, query: torch.Tensor, memory: Optional[torch.Tensor] = None):
        """Return per-head Q, K, V. ``memory=None`` means self-attention."""
        if memory is None:
            q, k, v = F.linear(query, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1)
        else:
            w_q, w_k, w_v = self.in_proj_weight.chunk(3)
            b_q, b_k, b_v = self.in_proj_bias.chunk(3)
            q = F.linear(query, w_q, b_q)
            k = F.linear(memory, w_k, b_k)
            v = F.linear(memory, w_v, b_v)
        return self._split_heads(q), self._split_heads(k), self._split_heads(v)

    def forward(
        self,
        query: torch.Tensor,
        memory: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """query ``[B, L, D]``; memory ``[B, S, D]``; key_padding_mask ``[B, S]`` (True = pad);
        attn_bias ``[B, L, S]`` additive bias shared across heads."""
        q, k, v = self.project(query, memory)
        batch, _, q_len, _ = q.shape
        attn_mask = None
        if attn_bias is not None:
            attn_mask = attn_bias.unsqueeze(1).to(dtype=q.dtype)
        if key_padding_mask is not None:
            if attn_mask is None:
                attn_mask = q.new_zeros(batch, 1, 1, k.shape[2])
            attn_mask = attn_mask.masked_fill(
                key_padding_mask[:, None, None, :], torch.finfo(q.dtype).min
            )
        # head_dim is 448 for the 7B model, so SDPA uses the memory-efficient kernel.
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).reshape(batch, q_len, self.d_model)
        return self.out_proj(out)

    def attention_logits(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Pre-softmax attention logits a^{(l,k)}_j of Eq. (3), shape ``[B, K, L, S]``."""
        q, k, _ = self.project(query, memory)
        logits = torch.matmul(q, k.transpose(-1, -2)) * (self.head_dim ** -0.5)
        if attn_bias is not None:
            logits = logits + attn_bias.unsqueeze(1).to(logits.dtype)
        if key_padding_mask is not None:
            logits = logits.masked_fill(key_padding_mask[:, None, None, :], torch.finfo(logits.dtype).min)
        return logits


class FeedForward(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(d_model, ffn_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(ffn_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(self.act(self.fc1(x))))


class DualVisualFusion(nn.Module):
    """Eq. (1): e~_j = rho * e_j + (1 - rho) * h^v_j with rho = sigmoid(gate_logit)."""

    def __init__(self):
        super().__init__()
        self.gate_logit = nn.Parameter(torch.zeros([]))  # rho = 0.5 at init

    @property
    def rho(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_logit)

    def forward(self, raw_visual: torch.Tensor, contextual_visual: torch.Tensor) -> torch.Tensor:
        rho = self.rho
        return rho * raw_visual + (1 - rho) * contextual_visual


class EncoderLayer(nn.Module):
    """Pre-norm self-attention + FFN over the fused visual tokens."""

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.attn_norm = nn.LayerNorm(d_model)
        self.self_attn = MultiheadAttention(d_model, num_heads, dropout)
        self.attn_dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, ffn_dim, dropout)
        self.ffn_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, padding_mask: Optional[torch.Tensor]) -> torch.Tensor:
        x = x + self.attn_dropout(self.self_attn(self.attn_norm(x), key_padding_mask=padding_mask))
        x = x + self.ffn_dropout(self.ffn(self.ffn_norm(x)))
        return x


class VisualMemoryEncoder(nn.Module):
    """Transforms fused visual tokens into the visual memory Z = {z_j}."""

    def __init__(self, d_model: int, num_layers: int, num_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, ffn_dim, dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, padding_mask: Optional[torch.Tensor]) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, padding_mask)
        return self.final_norm(x)


class Crosshair(nn.Module):
    """Eq. (2)-(3): crosshair r^(l) = sigmoid(f_l(LN(q))) and its Gaussian spatial prior.

    The final layer of f_l is zero-initialized so every crosshair starts at the
    screen center. The spread is s_l = softplus(spatial_scale) + 0.3 (~1.0 at init).
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_model, 2)
        self.spatial_scale = nn.Parameter(torch.zeros([]))

    def forward(self, normed_query: torch.Tensor) -> torch.Tensor:
        """Return crosshairs ``[B, Q, 2]`` as normalized (x, y)."""
        return torch.sigmoid(self.fc2(self.act(self.fc1(normed_query))))

    def spatial_prior(self, crosshair: torch.Tensor, patch_centers: torch.Tensor) -> torch.Tensor:
        """-||c_j - r||^2 / (2 s^2), shape ``[B, Q, N]``.

        ``patch_centers`` is ``[B, N, 2]`` with normalized (x, y) patch centers.
        """
        dx = patch_centers[..., 0].unsqueeze(1) - crosshair[..., 0:1]
        dy = patch_centers[..., 1].unsqueeze(1) - crosshair[..., 1:2]
        sigma = F.softplus(self.spatial_scale) + 0.3
        return -(dx.square() + dy.square()) / (2.0 * sigma * sigma)


class DecoderLayer(nn.Module):
    """One Crosshair Attention decoder layer.

    Non-final layers update the query with cross-attention and an FFN, Eq. (5).
    The final layer only produces the attention logits consumed by DCAR.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
        use_crosshair: bool,
        is_last: bool,
    ):
        super().__init__()
        self.is_last = is_last
        self.attn_norm = nn.LayerNorm(d_model)
        self.crosshair = Crosshair(d_model) if use_crosshair else None
        self.cross_attn = MultiheadAttention(d_model, num_heads, dropout, with_output=not is_last)
        if not is_last:
            self.attn_dropout = nn.Dropout(dropout)
            self.ffn_norm = nn.LayerNorm(d_model)
            self.ffn = FeedForward(d_model, ffn_dim, dropout)
            self.ffn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        patch_centers: Optional[torch.Tensor],
        memory_padding_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Return (updated query, or final-layer logits ``[B, K, Q, N]``; crosshair or None)."""
        normed = self.attn_norm(query)
        crosshair, bias = None, None
        if self.crosshair is not None:
            crosshair = self.crosshair(normed)
            bias = self.crosshair.spatial_prior(crosshair, patch_centers)
        if self.is_last:
            logits = self.cross_attn.attention_logits(normed, memory, memory_padding_mask, bias)
            return logits, crosshair
        query = query + self.attn_dropout(self.cross_attn(normed, memory, memory_padding_mask, bias))
        query = query + self.ffn_dropout(self.ffn(self.ffn_norm(query)))
        return query, crosshair


class CrosshairAttentionDecoder(nn.Module):
    def __init__(self, d_model: int, num_layers: int, num_heads: int, ffn_dim: int, dropout: float,
                 use_crosshair: bool):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                DecoderLayer(d_model, num_heads, ffn_dim, dropout, use_crosshair, is_last=(i == num_layers - 1))
                for i in range(num_layers)
            ]
        )

    def forward(self, query, memory, patch_centers, memory_padding_mask):
        """Return final-layer attention logits ``[B, K, Q, N]`` and the per-layer crosshairs."""
        crosshairs = []
        for layer in self.layers:
            query, crosshair = layer(query, memory, patch_centers, memory_padding_mask)
            if crosshair is not None:
                crosshairs.append(crosshair)
        return query, crosshairs


class DirectCrossAttentionReadout(nn.Module):
    """Eq. (8): y^_j = softmax_j( sum_k softmax(omega)_k * a^{(L,k)}_j )."""

    def __init__(self, num_heads: int):
        super().__init__()
        self.head_mixing_logits = nn.Parameter(torch.zeros(num_heads))  # omega, uniform at init

    @property
    def head_weights(self) -> torch.Tensor:
        return F.softmax(self.head_mixing_logits, dim=0)

    def forward(self, final_logits: torch.Tensor, memory_padding_mask: Optional[torch.Tensor]) -> torch.Tensor:
        """Mix ``[B, K, Q, N]`` head logits into patch logits ``[B, Q, N]``."""
        patch_logits = torch.einsum("h,bhqn->bqn", self.head_weights.to(final_logits.dtype), final_logits)
        if memory_padding_mask is not None:
            patch_logits = patch_logits.masked_fill(
                memory_padding_mask.unsqueeze(1), torch.finfo(patch_logits.dtype).min
            )
        return patch_logits


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

def target_patch_distribution(patch_labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Eq. (6): uniform mass over the patches intersecting the ground-truth box."""
    labels = patch_labels.float()
    mass = labels.sum(dim=-1, keepdim=True)
    return labels / (mass + 1e-8), mass.squeeze(-1)


def gaussian_patch_distribution(
    points: torch.Tensor,
    patch_centers: torch.Tensor,
    grid_sizes: List[Tuple[int, int]],
    sigma: float,
) -> torch.Tensor:
    """Isotropic Gaussian target centered on each annotated point.

    Used by IntentLoc-Embodied in place of the uniform target of Eq. (6).
    The distance is measured in patch units, so ``sigma`` is a number of
    patches and is independent of the image resolution.

    Args:
        points: ``[B, Q, 2]`` normalized (x, y) targets.
        patch_centers: ``[B, N, 2]`` normalized patch centers.
        grid_sizes: per-sample ``(n_height, n_width)``.
    Returns:
        ``[B, Q, N]`` distribution, normalized over patches.
    """
    batch = points.shape[0]
    scale = points.new_tensor(
        [[grid_sizes[i][1], grid_sizes[i][0]] for i in range(batch)]
    ).unsqueeze(1)                                        # [B, 1, 2], (width, height) in patches
    dx = (patch_centers[..., 0].unsqueeze(1) - points[..., 0:1]) * scale[..., 0:1]
    dy = (patch_centers[..., 1].unsqueeze(1) - points[..., 1:2]) * scale[..., 1:2]
    logits = -(dx.square() + dy.square()) / (2.0 * max(sigma, 1e-3) ** 2)
    return F.softmax(logits.float(), dim=-1)


def patch_kl_loss(
    patch_logits: torch.Tensor,
    target: torch.Tensor,
    memory_padding_mask: Optional[torch.Tensor],
    query_padding_mask: Optional[torch.Tensor],
    sample_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    """L_patch = KL(y || y^), averaged over queries and then over samples."""
    log_probs = F.log_softmax(patch_logits, dim=-1)
    if memory_padding_mask is not None:
        log_probs = log_probs.masked_fill(memory_padding_mask.unsqueeze(1), 0.0)
    if query_padding_mask is not None:
        log_probs = log_probs.masked_fill(query_padding_mask.unsqueeze(-1), 0.0)
    kl = F.kl_div(log_probs, target, reduction="none")
    if memory_padding_mask is not None:
        kl = kl.masked_fill(memory_padding_mask.unsqueeze(1), 0.0)
    if query_padding_mask is not None:
        kl = kl.masked_fill(query_padding_mask.unsqueeze(-1), 0.0)
        n_queries = (~query_padding_mask).float().sum(dim=-1).clamp(min=1.0)
    else:
        n_queries = torch.full((kl.shape[0],), float(kl.shape[1]), device=kl.device, dtype=kl.dtype)
    per_sample = kl.sum(dim=(-2, -1)) / n_queries
    if sample_mask is not None:
        per_sample = per_sample * sample_mask.to(per_sample.dtype)
    return per_sample.mean()


def crosshair_loss(
    crosshairs: List[torch.Tensor],
    target: torch.Tensor,
    target_mass: torch.Tensor,
    patch_centers: torch.Tensor,
    query_padding_mask: Optional[torch.Tensor],
    sample_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    """Eq. (7): supervise every crosshair with the center r* of the target distribution.

    Implemented with Smooth-L1 (beta=1); since all coordinates lie in [0, 1]
    this is 0.5 * squared error per coordinate.
    """
    gt = torch.einsum("bqn,bnc->bqc", target, patch_centers.float())  # r* = sum_j y_j c_j
    valid = target_mass > 0
    if query_padding_mask is not None:
        valid = valid & ~query_padding_mask
    if sample_mask is not None:
        valid = valid & sample_mask.to(torch.bool).unsqueeze(-1)
    if not valid.any():
        # Differentiable zero for batches without any valid target.
        return sum(c.sum() for c in crosshairs) * 0.0
    per_layer = [
        F.smooth_l1_loss(c.float(), gt, reduction="none").mean(dim=-1)[valid].mean() for c in crosshairs
    ]
    return torch.stack(per_layer).mean()


# ---------------------------------------------------------------------------
# IntentLoc head
# ---------------------------------------------------------------------------

@dataclass
class IntentLocHeadOutput:
    patch_probs: torch.Tensor                     # [B, Q, N] predicted patch distribution y^
    patch_logits: torch.Tensor                    # [B, Q, N]
    crosshairs: List[torch.Tensor]                # L x [B, Q, 2]
    patch_loss: Optional[torch.Tensor] = None
    crosshair_loss: Optional[torch.Tensor] = None


def patch_centers_for_grid(n_height: int, n_width: int, device, dtype) -> torch.Tensor:
    """Normalized (x, y) centers c_j of an ``n_height x n_width`` patch grid, ``[N, 2]``.

    Computed in the visual-feature dtype, matching training.
    """
    rows = torch.arange(n_height, device=device, dtype=dtype) + 0.5
    cols = torch.arange(n_width, device=device, dtype=dtype) + 0.5
    grid_y, grid_x = torch.meshgrid(rows, cols, indexing="ij")
    return torch.stack(((grid_x / n_width).reshape(-1), (grid_y / n_height).reshape(-1)), dim=-1)


class IntentLocHead(nn.Module):
    """Encoder-decoder localization head: fusion -> encoder -> Crosshair decoder -> DCAR."""

    def __init__(
        self,
        d_model: int,
        num_layers: int = 3,
        num_heads: int = 8,
        ffn_dim: Optional[int] = None,
        dropout: float = 0.1,
        use_dual_visual_fusion: bool = True,
        use_crosshair: bool = True,
        target_distribution: str = "uniform",
        gaussian_sigma: float = 1.5,
    ):
        super().__init__()
        ffn_dim = ffn_dim or d_model
        self.num_layers = num_layers
        self.use_crosshair = use_crosshair
        if target_distribution not in {"uniform", "gaussian"}:
            raise ValueError(
                f"target_distribution must be uniform or gaussian, got {target_distribution}"
            )
        self.target_distribution = target_distribution
        self.gaussian_sigma = gaussian_sigma
        self.fusion_gate = DualVisualFusion() if use_dual_visual_fusion else None
        self.encoder = VisualMemoryEncoder(d_model, num_layers, num_heads, ffn_dim, dropout)
        self.decoder = CrosshairAttentionDecoder(d_model, num_layers, num_heads, ffn_dim, dropout, use_crosshair)
        self.readout = DirectCrossAttentionReadout(num_heads)
        for module in self.modules():
            module._is_intentloc_module = True
        if not any(hasattr(p, "ds_id") for p in self.parameters()):  # not partitioned by ZeRO-3
            self.apply(init_intentloc_weights)

    def forward(
        self,
        raw_visual: torch.Tensor,
        query: torch.Tensor,
        contextual_visual: Optional[torch.Tensor] = None,
        patch_centers: Optional[torch.Tensor] = None,
        visual_padding_mask: Optional[torch.Tensor] = None,
        query_padding_mask: Optional[torch.Tensor] = None,
        patch_labels: Optional[torch.Tensor] = None,
        sample_mask: Optional[torch.Tensor] = None,
        points: Optional[torch.Tensor] = None,
        grid_sizes: Optional[List[Tuple[int, int]]] = None,
    ) -> IntentLocHeadOutput:
        """
        Args:
            raw_visual: raw visual tokens e_j, ``[B, N, D]``.
            query: semantic queries q^(0), ``[B, Q, D]``.
            contextual_visual: contextualized visual tokens h^v_j, ``[B, N, D]``.
            patch_centers: normalized patch centers c_j, ``[B, N, 2]`` (needed for crosshairs).
            visual_padding_mask / query_padding_mask: True marks padding.
            patch_labels: binary ``[B, Q, N]`` masks of patches intersecting the target box.
            sample_mask: ``[B]``, 0 for samples excluded from the loss.
        """
        visual = raw_visual
        if self.fusion_gate is not None and contextual_visual is not None:
            visual = self.fusion_gate(raw_visual, contextual_visual)
        memory = self.encoder(visual, visual_padding_mask)
        if self.use_crosshair and patch_centers is None:
            raise ValueError("Crosshair Attention requires patch_centers.")

        final_logits, crosshairs = self.decoder(query, memory, patch_centers, visual_padding_mask)
        patch_logits = self.readout(final_logits, visual_padding_mask)
        out = IntentLocHeadOutput(
            patch_probs=F.softmax(patch_logits, dim=-1),
            patch_logits=patch_logits,
            crosshairs=crosshairs,
        )
        if patch_labels is not None:
            if self.target_distribution == "gaussian":
                if points is None or grid_sizes is None:
                    raise ValueError("The Gaussian target needs points and grid_sizes.")
                target = gaussian_patch_distribution(
                    points, patch_centers, grid_sizes, self.gaussian_sigma
                )
                if visual_padding_mask is not None:
                    target = target.masked_fill(visual_padding_mask.unsqueeze(1), 0.0)
                    target = target / target.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                # Mass marks which queries carry a real target, as for the uniform case.
                mass = patch_labels.float().sum(dim=-1)
            else:
                target, mass = target_patch_distribution(patch_labels)
            out.patch_loss = patch_kl_loss(
                patch_logits, target, visual_padding_mask, query_padding_mask, sample_mask
            )
            if crosshairs:
                out.crosshair_loss = crosshair_loss(
                    crosshairs, target, mass, patch_centers, query_padding_mask, sample_mask
                )
        return out


def init_intentloc_weights(module: nn.Module, std: float = 0.02) -> None:
    """Initialize the *direct* parameters of one IntentLoc module.

    Applied children-first (``nn.Module.apply``), so containers can override
    their children (e.g. the zero-initialized crosshair output layer).
    """
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)
    elif isinstance(module, MultiheadAttention):
        nn.init.xavier_uniform_(module.in_proj_weight)
        nn.init.zeros_(module.in_proj_bias)
    elif isinstance(module, Crosshair):
        nn.init.zeros_(module.fc2.weight)
        nn.init.zeros_(module.fc2.bias)
        nn.init.zeros_(module.spatial_scale)
    elif isinstance(module, DualVisualFusion):
        nn.init.zeros_(module.gate_logit)
    elif isinstance(module, DirectCrossAttentionReadout):
        nn.init.zeros_(module.head_mixing_logits)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class IntentLocOutput(Qwen2_5_VLCausalLMOutputWithPast):
    def __init__(self, lm_loss=None, patch_loss=None, crosshair_loss=None, patch_probs=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.lm_loss = lm_loss
        self.patch_loss = patch_loss
        self.crosshair_loss = crosshair_loss
        self.patch_probs = patch_probs


class IntentLocForConditionalGeneration(Qwen2_5_VLForConditionalGeneration):
    """Qwen2.5-VL backbone + IntentLoc head (IntentLoc-GUI in the paper)."""

    # Parameters of pre-release checkpoints that have no counterpart (see LEGACY_KEY_MAPPING).
    _keys_to_ignore_on_load_unexpected = [
        r"^intentloc_head\.unused_legacy\.",
        r"^intentloc_head\.decoder\.layers\.\d+\.(ffn|ffn_norm|cross_attn\.out_proj)\.",
    ]

    def __init__(self, config):
        resolve_intentloc_config(config)
        super().__init__(config)
        self.intentloc_head = IntentLocHead(
            d_model=config.hidden_size,
            num_layers=config.intentloc_num_layers,
            num_heads=config.intentloc_num_heads,
            ffn_dim=config.intentloc_ffn_dim,
            dropout=config.intentloc_dropout,
            use_dual_visual_fusion=config.use_dual_visual_fusion,
            use_crosshair=config.use_crosshair,
            target_distribution=config.target_distribution,
            gaussian_sigma=config.gaussian_sigma,
        )
        self.lm_loss_weight = 0.0
        self.patch_loss_weight = 1.0
        self.crosshair_loss_weight = config.crosshair_loss_weight
        self.post_init()

    # -- loading -------------------------------------------------------------

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        # Transparently load pre-release checkpoints (see LEGACY_KEY_MAPPING).
        kwargs.setdefault("key_mapping", LEGACY_KEY_MAPPING)
        return super().from_pretrained(*args, **kwargs)

    def _init_weights(self, module):
        if getattr(module, "_is_intentloc_module", False):
            init_intentloc_weights(module, std=self.config.initializer_range)
        else:
            super()._init_weights(module)

    def set_loss_weights(self, lm: float, patch: float, crosshair: float) -> None:
        """A weight <= 0 disables the corresponding loss."""
        self.lm_loss_weight = lm
        self.patch_loss_weight = patch
        self.crosshair_loss_weight = crosshair

    # -- backbone ------------------------------------------------------------

    def _embed_inputs(self, input_ids, pixel_values, image_grid_thw):
        inputs_embeds = self.model.embed_tokens(input_ids)
        if pixel_values is not None:
            image_embeds = self.visual(pixel_values.type(self.visual.dtype), grid_thw=image_grid_thw)
            image_mask = input_ids == self.config.image_token_id
            if int(image_mask.sum()) != image_embeds.shape[0]:
                raise ValueError(
                    f"Image features and image tokens do not match: tokens {int(image_mask.sum())}, "
                    f"features {image_embeds.shape[0]}"
                )
            image_mask = image_mask.unsqueeze(-1).expand_as(inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(
                image_mask, image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            )
        return inputs_embeds

    def _run_backbone(self, input_ids, attention_mask, inputs_embeds, image_grid_thw, **model_kwargs):
        position_ids, rope_deltas = self.get_rope_index(input_ids, image_grid_thw, None, attention_mask)
        self.rope_deltas = rope_deltas
        outputs = self.model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            **model_kwargs,
        )
        return outputs

    def _grid_sizes(self, image_grid_thw: torch.Tensor) -> List[Tuple[int, int]]:
        merge = int(self.visual.spatial_merge_size)
        sizes = []
        for t, h, w in image_grid_thw.tolist():
            if int(t) != 1:
                raise ValueError("IntentLoc supports single images only (temporal grid must be 1).")
            sizes.append((int(h) // merge, int(w) // merge))
        return sizes

    def _gather_head_inputs(self, input_ids, inputs_embeds, hidden_states, image_grid_thw,
                            patch_labels=None, points=None):
        """Collect per-sample raw/contextual visual tokens, queries and labels, then pad."""
        batch_size = input_ids.shape[0]
        grids = self._grid_sizes(image_grid_thw)
        if len(grids) != batch_size:
            raise ValueError(f"Expected one image per sample, got {len(grids)} images for {batch_size} samples.")
        use_dual = self.intentloc_head.fusion_gate is not None
        visual_mask = input_ids == self.config.image_token_id
        query_mask = input_ids == self.config.placeholder_token_id

        raws, ctxs, queries, labels, centers, has_target = [], [], [], [], [], []
        for i in range(batch_size):
            raw = inputs_embeds[i][visual_mask[i]]
            n_v = raw.shape[0]
            if n_v != grids[i][0] * grids[i][1]:
                raise ValueError(f"Sample {i}: {n_v} visual tokens do not match grid {grids[i]}.")
            query = hidden_states[i][query_mask[i]]
            ok = query.shape[0] > 0
            if not ok:
                # e.g. the placeholder was truncated away: keep a dummy query that is masked from the loss
                query = hidden_states[i][-1:]
            if patch_labels is not None:
                if ok:
                    lab = patch_labels[i].to(raw.device, raw.dtype)
                    if lab.shape[0] != query.shape[0]:
                        raise ValueError(
                            f"Sample {i}: {lab.shape[0]} patch label rows but {query.shape[0]} placeholders."
                        )
                else:
                    lab = raw.new_zeros((1, n_v))
                    lab[:, : min(4, n_v)] = 1.0
                labels.append(lab)
            raws.append(raw)
            ctxs.append(hidden_states[i][visual_mask[i]] if use_dual else None)
            queries.append(query)
            centers.append(patch_centers_for_grid(*grids[i], raw.device, raw.dtype))
            has_target.append(ok)

        n_vis = [r.shape[0] for r in raws]
        n_q = [q.shape[0] for q in queries]
        max_v, max_q = max(n_vis), max(n_q)
        d, device, dtype = raws[0].shape[-1], raws[0].device, raws[0].dtype
        raw_pad = raws[0].new_zeros(batch_size, max_v, d)
        ctx_pad = raws[0].new_zeros(batch_size, max_v, d) if use_dual else None
        query_pad = raws[0].new_zeros(batch_size, max_q, d)
        center_pad = raws[0].new_zeros(batch_size, max_v, 2)
        label_pad = raws[0].new_zeros(batch_size, max_q, max_v) if patch_labels is not None else None
        point_pad = raws[0].new_zeros(batch_size, max_q, 2) if points is not None else None
        visual_padding = torch.ones(batch_size, max_v, device=device, dtype=torch.bool)
        query_padding = torch.ones(batch_size, max_q, device=device, dtype=torch.bool)
        for i in range(batch_size):
            raw_pad[i, : n_vis[i]] = raws[i]
            if use_dual:
                ctx_pad[i, : n_vis[i]] = ctxs[i]
            query_pad[i, : n_q[i]] = queries[i]
            center_pad[i, : n_vis[i]] = centers[i]
            if label_pad is not None:
                label_pad[i, : n_q[i], : n_vis[i]] = labels[i]
            if point_pad is not None:
                sample_points = points[i].to(point_pad.device, point_pad.dtype)
                point_pad[i, : min(n_q[i], sample_points.shape[0])] = sample_points[: n_q[i]]
            visual_padding[i, : n_vis[i]] = False
            query_padding[i, : n_q[i]] = False
        sample_mask = torch.tensor(has_target, device=device, dtype=dtype)
        return dict(
            raw_visual=raw_pad,
            query=query_pad,
            contextual_visual=ctx_pad,
            patch_centers=center_pad,
            visual_padding_mask=visual_padding,
            query_padding_mask=query_padding,
            patch_labels=label_pad,
            sample_mask=sample_mask,
            points=point_pad,
            grid_sizes=grids,
        ), n_vis, n_q, grids

    # -- training forward ----------------------------------------------------

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        patch_labels: Optional[List[torch.Tensor]] = None,
        points: Optional[List[torch.Tensor]] = None,
    ):
        """Training forward. ``labels`` drive the (optional) LM loss on the action text;
        ``patch_labels`` (one ``[Q_i, N_i]`` tensor per sample) drive the IntentLoc losses."""
        if attention_mask is not None:
            attention_mask = attention_mask.to(input_ids.device)
        inputs_embeds = self._embed_inputs(input_ids, pixel_values, image_grid_thw)
        outputs = self._run_backbone(input_ids, attention_mask, inputs_embeds, image_grid_thw, use_cache=False)
        hidden_states = outputs[0]

        lm_loss = None
        if labels is not None and self.lm_loss_weight > 0:
            shift_hidden = hidden_states[..., :-1, :].reshape(-1, self.config.hidden_size)
            shift_labels = labels[..., 1:].reshape(-1).to(shift_hidden.device)
            if self.training and LigerFusedLinearCrossEntropyLoss is not None:
                # Chunked linear+CE; avoids materializing [tokens, 152K] fp32 logits.
                valid = shift_labels.ne(-100)
                lm_loss = LigerFusedLinearCrossEntropyLoss()(
                    self.lm_head.weight, shift_hidden[valid], shift_labels[valid]
                )
            else:
                logits = self.lm_head(shift_hidden).float()
                lm_loss = F.cross_entropy(logits, shift_labels, ignore_index=-100)

        patch_loss = xhair_loss = None
        patch_probs = None
        if patch_labels is not None:
            head_inputs, n_vis, n_q, _ = self._gather_head_inputs(
                input_ids, inputs_embeds, hidden_states, image_grid_thw, patch_labels, points
            )
            head_out = self.intentloc_head(**head_inputs)
            patch_loss, xhair_loss = head_out.patch_loss, head_out.crosshair_loss
            if not self.training:
                patch_probs = [
                    head_out.patch_probs[i, : n_q[i], : n_vis[i]].detach() for i in range(len(n_vis))
                ]

        losses = []
        if lm_loss is not None:
            losses.append(self.lm_loss_weight * lm_loss)
        if patch_loss is not None and self.patch_loss_weight > 0:
            losses.append(self.patch_loss_weight * patch_loss)
        if xhair_loss is not None and self.crosshair_loss_weight > 0:
            losses.append(self.crosshair_loss_weight * xhair_loss)
        loss = sum(losses) if losses else None

        # Detached copies for logging in the trainer.
        self._last_losses = {
            "lm_loss": lm_loss.detach() if lm_loss is not None else None,
            "patch_loss": patch_loss.detach() if patch_loss is not None else None,
            "crosshair_loss": xhair_loss.detach() if xhair_loss is not None else None,
        }
        return IntentLocOutput(
            loss=loss,
            lm_loss=lm_loss,
            patch_loss=patch_loss,
            crosshair_loss=xhair_loss,
            patch_probs=patch_probs,
            rope_deltas=self.rope_deltas,
        )

    # -- inference -----------------------------------------------------------

    @torch.no_grad()
    def locate(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor],
        pixel_values: torch.Tensor,
        image_grid_thw: torch.LongTensor,
    ) -> Dict:
        """Single-pass inference for a batch of size 1 whose prompt already contains
        the placeholder token. Returns the patch distribution and the crosshairs."""
        if input_ids.shape[0] != 1:
            raise ValueError("locate() expects a batch of size 1.")
        inputs_embeds = self._embed_inputs(input_ids, pixel_values, image_grid_thw)
        outputs = self._run_backbone(input_ids, attention_mask, inputs_embeds, image_grid_thw, use_cache=False)
        head_inputs, _, _, grids = self._gather_head_inputs(input_ids, inputs_embeds, outputs[0], image_grid_thw)
        if not bool(head_inputs["sample_mask"][0]):
            raise ValueError("No placeholder token found in the prompt.")
        head_dtype = next(self.intentloc_head.parameters()).dtype
        for key in ("raw_visual", "query", "contextual_visual"):
            if head_inputs[key] is not None:
                head_inputs[key] = head_inputs[key].to(head_dtype)
        head_inputs.pop("patch_labels")
        head_inputs.pop("sample_mask")
        head_inputs.pop("points", None)
        head_inputs.pop("grid_sizes", None)
        # No padding with batch size 1.
        head_inputs["visual_padding_mask"] = None
        head_inputs["query_padding_mask"] = None
        head_out = self.intentloc_head(**head_inputs)
        n_height, n_width = grids[0]
        return {
            "patch_probs": head_out.patch_probs[0],                         # [Q, N]
            "crosshairs": [c[0] for c in head_out.crosshairs],             # L x [Q, 2]
            "n_height": n_height,
            "n_width": n_width,
        }
