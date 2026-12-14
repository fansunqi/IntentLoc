"""Lightweight CPU tests: python -m pytest tests/ (or python tests/test_intentloc_head.py)."""

import re

import torch

from intentloc.inference import select_regions
from intentloc.modeling_intentloc import (
    LEGACY_KEY_MAPPING,
    IntentLocHead,
    patch_centers_for_grid,
)


def _tiny_head(**kwargs):
    torch.manual_seed(0)
    return IntentLocHead(d_model=32, num_layers=3, num_heads=4, dropout=0.0, **kwargs)


def _inputs(batch=2, n_h=4, n_w=5, n_q=1):
    n = n_h * n_w
    labels = torch.zeros(batch, n_q, n)
    labels[:, :, 6:8] = 1.0
    centers = patch_centers_for_grid(n_h, n_w, "cpu", torch.float32).expand(batch, -1, -1)
    return dict(
        raw_visual=torch.randn(batch, n, 32),
        contextual_visual=torch.randn(batch, n, 32),
        query=torch.randn(batch, n_q, 32),
        patch_centers=centers,
        patch_labels=labels,
    )


def test_forward_shapes_and_losses():
    head = _tiny_head()
    out = head(**_inputs())
    assert out.patch_probs.shape == (2, 1, 20)
    assert torch.allclose(out.patch_probs.sum(-1), torch.ones(2, 1))
    assert len(out.crosshairs) == 3 and out.crosshairs[0].shape == (2, 1, 2)
    assert torch.isfinite(out.patch_loss) and torch.isfinite(out.crosshair_loss)


def test_initialization_matches_paper():
    head = _tiny_head()
    out = head(**_inputs())
    for crosshair in out.crosshairs:  # zero-initialized f_l -> screen center
        assert torch.allclose(crosshair, torch.full_like(crosshair, 0.5))
    assert torch.allclose(head.readout.head_weights, torch.full((4,), 0.25))  # uniform omega
    assert head.fusion_gate.rho.item() == 0.5
    # the last decoder layer only produces DCAR logits
    last = head.decoder.layers[-1]
    assert last.cross_attn.out_proj is None and not hasattr(last, "ffn")


def test_gradients_reach_all_parameters():
    head = _tiny_head()
    out = head(**_inputs())
    (out.patch_loss + 0.2 * out.crosshair_loss).backward()
    no_grad = [n for n, p in head.named_parameters() if p.grad is None]
    assert not no_grad, no_grad


def test_vanilla_cross_attention_ablation():
    head = _tiny_head(use_crosshair=False, use_dual_visual_fusion=False)
    inputs = _inputs()
    inputs.pop("contextual_visual")
    out = head(**inputs)
    assert out.crosshairs == [] and out.crosshair_loss is None


def test_legacy_key_mapping():
    def rename(key):
        for pattern, repl in LEGACY_KEY_MAPPING.items():
            new, n = re.subn(pattern, repl, key)
            if n:
                return new
        return key

    p = "multi_patch_pointer_head."
    assert rename(p + "visual_gate") == "intentloc_head.fusion_gate.gate_logit"
    assert rename(p + "output_head_logits") == "intentloc_head.readout.head_mixing_logits"
    assert rename(p + "enc_attn.1.in_proj_weight") == "intentloc_head.encoder.layers.1.self_attn.in_proj_weight"
    assert rename(p + "enc_attn_norm.1.weight") == "intentloc_head.encoder.layers.1.attn_norm.weight"
    assert rename(p + "dec_ffn.0.3.bias") == "intentloc_head.decoder.layers.0.ffn.fc2.bias"
    assert rename(p + "ref_head.2.2.weight") == "intentloc_head.decoder.layers.2.crosshair.fc2.weight"
    assert rename(p + "spatial_scale.3") == "intentloc_head.decoder.layers.3.crosshair.spatial_scale"
    assert rename("model.layers.0.mlp.up_proj.weight") == "model.layers.0.mlp.up_proj.weight"
    head_keys = set(_tiny_head().state_dict())
    legacy = [p + "visual_gate", p + "output_head_logits", p + "enc_final_norm.weight", p + "ref_head.0.0.bias"]
    assert all(rename(k).removeprefix("intentloc_head.") in head_keys for k in legacy)


def test_select_regions():
    probs = torch.zeros(4 * 5)
    probs[[6, 7]] = torch.tensor([0.5, 0.3])   # component A (mean 0.4)
    probs[19] = 0.2                            # component B
    points, scores = select_regions(probs, n_width=5, n_height=4, activation_threshold=0.3)
    assert len(points) == 2 and scores[0] > scores[1]
    x, y = points[0]
    assert abs(y - 1.5 / 4) < 1e-6 and 1.5 / 5 < x < 2.5 / 5




def test_gaussian_target_distribution():
    from intentloc.modeling_intentloc import gaussian_patch_distribution

    n_h, n_w = 4, 5
    centers = patch_centers_for_grid(n_h, n_w, "cpu", torch.float32).unsqueeze(0)
    point = torch.tensor([[[(1 + 0.5) / n_w, (2 + 0.5) / n_h]]])  # center of patch (row 2, col 1)
    target = gaussian_patch_distribution(point, centers, [(n_h, n_w)], sigma=1.0)
    assert target.shape == (1, 1, n_h * n_w)
    assert torch.allclose(target.sum(-1), torch.ones(1, 1))
    assert int(target.argmax()) == 2 * n_w + 1          # peak on the annotated patch
    # A larger sigma spreads the mass out.
    wide = gaussian_patch_distribution(point, centers, [(n_h, n_w)], sigma=4.0)
    assert wide.max() < target.max()


def test_head_with_gaussian_target():
    head = _tiny_head(target_distribution="gaussian", gaussian_sigma=1.0)
    inputs = _inputs()
    inputs["points"] = torch.tensor([[[0.3, 0.6]], [[0.7, 0.2]]])
    inputs["grid_sizes"] = [(4, 5), (4, 5)]
    out = head(**inputs)
    assert torch.isfinite(out.patch_loss) and torch.isfinite(out.crosshair_loss)
    (out.patch_loss + 0.2 * out.crosshair_loss).backward()
    assert not [n for n, p in head.named_parameters() if p.grad is None]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
