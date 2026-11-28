"""Inference utilities: prompt construction, patch distribution -> click point."""

from typing import Dict, List, Optional, Tuple, Union

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info

from intentloc.constants import ASSISTANT_PLACEHOLDER_PREFIX, CHAT_TEMPLATE, GROUNDING_SYSTEM_MESSAGE


def build_conversation(image: Union[str, Image.Image], instruction: str,
                       system_message: str = GROUNDING_SYSTEM_MESSAGE) -> List[Dict]:
    return [
        {"role": "system", "content": [{"type": "text", "text": system_message}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": instruction},
            ],
        },
    ]


def select_regions(
    patch_probs: torch.Tensor,
    n_width: int,
    n_height: int,
    activation_threshold: float = 0.3,
) -> Tuple[List[Tuple[float, float]], List[float]]:
    """Turn a patch distribution into ranked candidate points (Appendix E).

    Patches with probability strictly greater than ``activation_threshold * max``
    are grouped into 4-connected components. Each component is scored by its mean
    probability and represented by its probability-weighted centroid.

    Returns normalized (x, y) centers and scores, sorted by score (descending).
    """
    raw = patch_probs.detach().reshape(-1).cpu()
    # Compare in the distribution's own dtype (bf16 for released models).
    active = torch.nonzero(raw > raw.max().item() * activation_threshold).squeeze(-1).tolist()
    scores = raw.float()
    active_set = set(active)
    visited = set()
    centers, region_scores = [], []
    for start in active:  # ascending index order -> deterministic tie-breaking
        if start in visited:
            continue
        visited.add(start)
        region, queue = [start], [start]
        while queue:
            idx = queue.pop(0)
            y, x = divmod(idx, n_width)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < n_height and 0 <= nx < n_width:
                    nidx = ny * n_width + nx
                    if nidx in active_set and nidx not in visited:
                        visited.add(nidx)
                        region.append(nidx)
                        queue.append(nidx)
        values = [scores[i].item() for i in region]
        total = sum(values)
        cx = sum(((i % n_width) + 0.5) / n_width * v for i, v in zip(region, values)) / total
        cy = sum(((i // n_width) + 0.5) / n_height * v for i, v in zip(region, values)) / total
        centers.append((cx, cy))
        region_scores.append(total / len(region))
    order = sorted(range(len(centers)), key=lambda i: region_scores[i], reverse=True)
    return [centers[i] for i in order], [region_scores[i] for i in order]


@torch.no_grad()
def locate(
    model,
    processor,
    image: Union[str, Image.Image],
    instruction: str,
    topk: int = 3,
    activation_threshold: float = 0.3,
    system_message: str = GROUNDING_SYSTEM_MESSAGE,
    return_patch_probs: bool = False,
) -> Dict:
    """Predict the click location for ``instruction`` on ``image``.

    Returns a dict with ``points`` (top-k normalized (x, y), best first),
    ``scores``, ``crosshairs`` (per decoder layer, normalized (x, y)) and the
    patch grid size. Set ``return_patch_probs`` to also get the distribution.
    """
    conversation = build_conversation(image, instruction, system_message)
    text = processor.apply_chat_template(
        conversation, tokenize=False, add_generation_prompt=False, chat_template=CHAT_TEMPLATE
    )
    text += ASSISTANT_PLACEHOLDER_PREFIX
    image_inputs, _ = process_vision_info(conversation)
    inputs = processor(text=[text], images=image_inputs, padding=True, return_tensors="pt").to(model.device)

    out = model.locate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        pixel_values=inputs["pixel_values"],
        image_grid_thw=inputs["image_grid_thw"],
    )
    probs = out["patch_probs"][0]  # single placeholder query
    points, scores = select_regions(probs, out["n_width"], out["n_height"], activation_threshold)
    pred = {
        "points": points[:topk],
        "scores": scores[:topk],
        "crosshairs": [c[0].float().tolist() for c in out["crosshairs"]],
        "n_width": out["n_width"],
        "n_height": out["n_height"],
    }
    if return_patch_probs:
        pred["patch_probs"] = probs.float().cpu()
    return pred


def load_model(model_name_or_path: str, device: str = "cuda:0", attn_implementation: Optional[str] = "flash_attention_2"):
    """Load an IntentLoc checkpoint and its processor."""
    from transformers import AutoProcessor

    from intentloc.modeling_intentloc import IntentLocForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_name_or_path)
    model = IntentLocForConditionalGeneration.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
        attn_implementation=attn_implementation,
    ).eval()
    return model, processor
