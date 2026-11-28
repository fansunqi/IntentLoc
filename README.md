# IntentLoc: Reframing GUI Grounding as Intent-Level Object Detection

IntentLoc is an **intent-level object detection** model for GUI grounding. Instead of generating
coordinate tokens, it uses a VLM to turn the user instruction into an intent-level **semantic query**,
lets that query interact with visual features in an encoder–decoder detector, and progressively
localizes the target with **Crosshair Attention**. The output is a distribution over visual patches,
read out directly from the decoder's final cross-attention.

This repository contains the training and evaluation code for **IntentLoc-GUI** (built on
Qwen2.5-VL), together with a released 7B checkpoint.

<p align="center">
  <i>screenshot + instruction</i> → Qwen2.5-VL → semantic query <i>q</i><sup>(0)</sup> + visual tokens
  → encoder → Crosshair Attention decoder (layer-wise crosshairs) → DCAR patch distribution → click point
</p>

## Method in code

| Paper (Section 4) | Code (`src/intentloc/modeling_intentloc.py`) |
|---|---|
| Semantic query *q*<sup>(0)</sup>: VLM hidden state of the placeholder token | `IntentLocForConditionalGeneration._gather_head_inputs` |
| Dual visual feature fusion, Eq. (1), gate ρ | `DualVisualFusion` (`fusion_gate.gate_logit`, ρ = σ(·)) |
| Visual memory encoder | `VisualMemoryEncoder` |
| Crosshair *r*<sup>(l)</sup> = σ(*f*<sub>l</sub>(LN(*q*))), Eq. (2) | `Crosshair.forward` (`decoder.layers[l].crosshair`) |
| Crosshair-centered Gaussian prior, Eq. (3), scale *s*<sub>l</sub> | `Crosshair.spatial_prior` (*s*<sub>l</sub> = softplus(`spatial_scale`) + 0.3) |
| Crosshair Attention decoder, Eq. (4)–(5) | `DecoderLayer`, `CrosshairAttentionDecoder` |
| Ground-truth patch distribution, Eq. (6) | `target_patch_distribution` |
| Layer-wise crosshair loss, Eq. (7) | `crosshair_loss` |
| Direct Cross-Attention Readout (DCAR), Eq. (8), head mixing ω | `DirectCrossAttentionReadout` (`readout.head_mixing_logits`) |
| Patch loss KL(*y* ‖ *ŷ*), Eq. (9) | `patch_kl_loss` |
| Inference: threshold 0.3·max, 4-connected components, weighted centroid | `intentloc.inference.select_regions` |

## Released checkpoint

| Model | Backbone | Encoder / decoder layers | Training data | ScreenSpot-Pro |
|---|---|---|---|---|
| IntentLoc-GUI-7B | Qwen2.5-VL-7B-Instruct | 4 / 4 | GUI-Actor data (1.25M) + 80K additional grounding data | 58.7 |

> **Note.** The released checkpoint is not identical to the models in the paper. It uses four
> encoder/decoder layers (main paper setting: three; the 4-layer variant is the "4 Layers" row of the
> decoder-depth ablation) and an 80K subset of the additional grounding data. Its numbers therefore
> differ from the paper tables.

Training recipe of the released checkpoint (both stages on 8× H20, DeepSpeed ZeRO-3, bf16):

| | Stage 1: warm start | Stage 2: joint SFT |
|---|---|---|
| Initialization | Qwen2.5-VL-7B-Instruct | stage 1, step 16000 |
| Trainable | IntentLoc head + new token embeddings | all parameters |
| Data | GUI-Actor data × 1 | GUI-Actor data × 1 + additional data × 2 (1.42M samples) |
| Global batch / epochs | 64 / 1 | 64 / 1 (released: step 20000 of 22113) |
| Learning rate | 5e-5, cosine, 3% warmup | backbone 5e-6, head 1e-6, crosshair MLPs 5e-5; linear, 10% warmup |
| Loss | patch + 0.1 · crosshair | 1.0 · LM + 0.5 · patch + 0.1 · crosshair |

The crosshair-to-patch loss ratio is 0.2 in both stages, i.e. λ<sub>crosshair</sub> = 0.2 as in the
paper. In stage 2 a next-token loss on the action text (`pyautogui.click(<placeholder>)`) is also
applied; it is not needed at inference, where the placeholder is given in the prompt.

## Installation

```bash
git clone <this repo> && cd IntentLoc
conda create -n intentloc python=3.10 -y && conda activate intentloc
pip install -r requirements.txt     # torch 2.8 / transformers 4.51.3 / deepspeed 0.18.5 / flash-attn 2.8.3
pip install -e .
```

`transformers==4.51.3` is required; the model subclasses `Qwen2_5_VLForConditionalGeneration` from that version.

## Inference

```python
from intentloc.inference import load_model, locate

model, processor = load_model("path/to/IntentLoc-GUI-7B")
pred = locate(model, processor, "screenshot.png", "open the settings menu")
x, y = pred["points"][0]          # normalized click point, best candidate first
print(pred["crosshairs"])         # per-decoder-layer crosshairs (normalized x, y)
```

or run `python examples/inference_demo.py --model <ckpt> --image <png> --instruction "<text>"`,
which also saves a visualization of the prediction and the crosshairs.

Inference needs a single forward pass of the VLM: the placeholder token is appended to the prompt,
its last-layer hidden state becomes the semantic query, and the IntentLoc head turns it into a patch
distribution. (Use `locate`; HF `generate()` is not supported by this model class.)

### Pre-release checkpoints

Checkpoints produced by the pre-release (GUI-Actor-based) code store the head as
`multi_patch_pointer_head.*`. `IntentLocForConditionalGeneration.from_pretrained` remaps them
automatically, and `tools/convert_legacy_checkpoint.py --src <old> --dst <new>` rewrites them into the
format used here (paper-style parameter names, ~50M unused parameters of the last decoder layer
removed). Both paths produce bit-identical predictions to the original implementation.

## Evaluation (ScreenSpot-Pro)

Download [ScreenSpot-Pro](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro) (it should contain
`images/` and `annotations/all.json`) and run

```bash
bash scripts/eval_screenspot_pro.sh path/to/IntentLoc-GUI-7B path/to/ScreenSpot-Pro 0
```

Following GUI-Actor, screenshots are first resized to 3200×1800 pixels of area (aspect ratio
preserved). A prediction is correct when the top-1 point falls inside the ground-truth box (`hit_top1`).
Per-group results are written to `results/screenspot_pro/<ckpt>/metrics.tsv`.

| | Dev | Creative | CAD | Scientific | Office | OS | Text | Icon | **Avg** |
|---|---|---|---|---|---|---|---|---|---|
| IntentLoc-GUI-7B (released) | 54.2 | 51.9 | 58.2 | 65.4 | 71.7 | 54.1 | 74.9 | 32.5 | **58.7** |

(hit@1; measured with this repository on 1× H20, bf16, FlashAttention-2. Different GPUs / kernel
versions can shift individual predictions slightly, typically by ±0.3 points overall.)

## Training

### Data

All training data uses the [GUI-Actor](https://github.com/microsoft/GUI-Actor) JSON format:

```json
{
  "image": "relative/path/or/absolute/path.png",
  "conversations": [
    {"from": "human", "value": "<image> click the search button"},
    {"from": "gpt", "value": "pyautogui.click(x=0.6312, y=0.3396)",
     "recipient": "os", "end_turn": true,
     "bbox_gt": [0.5765, 0.3263, 0.6859, 0.3527]}
  ]
}
```

Coordinates and boxes are normalized to [0, 1]. Click coordinates are replaced by the placeholder
tokens and the patches intersecting `bbox_gt` form the target distribution.

1. **GUI-Actor data (1.25M).** Download
   [cckevinn/GUI-Actor-Data](https://huggingface.co/datasets/cckevinn/GUI-Actor-Data), extract the image
   archives, and `export GUI_ACTOR_DATA=/path/to/GUI-Actor-Data`. The expected layout is listed in
   [`configs/data/gui_actor_data.yaml`](configs/data/gui_actor_data.yaml).
2. **Additional grounding data.** `export INTENTLOC_EXTRA_DATA=/path/to/extra` so that it contains
   `intentloc_extra_grounding.json` and `images/` (see
   [`configs/data/gui_actor_data_plus_extra.yaml`](configs/data/gui_actor_data_plus_extra.yaml)).

Data configs are YAML mixtures; environment variables in paths are expanded, and each entry supports
`sampling_strategy: all | first:N | end:N | random:N | random:P%`. Listing a file twice repeats it.

### Stage 1: warm start (VLM frozen)

```bash
GUI_ACTOR_DATA=... BASE_MODEL=Qwen/Qwen2.5-VL-7B-Instruct \
OUTPUT_DIR=checkpoints/intentloc_gui_7b_stage1 bash scripts/train_stage1_warmup.sh
```

### Stage 2: joint SFT

```bash
GUI_ACTOR_DATA=... INTENTLOC_EXTRA_DATA=... \
STAGE1_CKPT=checkpoints/intentloc_gui_7b_stage1/checkpoint-16000 \
OUTPUT_DIR=checkpoints/intentloc_gui_7b_stage2 bash scripts/train_stage2_sft.sh
```

Both scripts default to 8 GPUs (`NUM_GPUS`, `PER_DEVICE_BATCH_SIZE`, `GRAD_ACCUM` can be overridden;
keep the global batch at 64 to match the recipe) and accept extra `train.py` arguments, e.g.
`--max_steps`. Training resumes automatically from the latest `checkpoint-*` in `OUTPUT_DIR`.
Useful switches for the paper ablations: `--use_crosshair False` (vanilla cross-attention),
`--use_dual_visual_fusion False` (raw visual features only), `--crosshair_loss_weight`,
`--intentloc_num_layers`.

## Repository structure

```
src/intentloc/
  modeling_intentloc.py   IntentLoc head + Qwen2.5-VL wrapper (training forward, single-pass `locate`)
  dataset.py              GUI-Actor-format grounding dataset and collator
  trainer.py              HF Trainer: per-module learning rates, length-grouped sampling, loss logging
  inference.py            prompt construction and patch distribution -> click point
  deepspeed_patch.py      speed fix for DeepSpeed>=0.18 ZeRO hook accounting
train.py                  training entry point (both stages)
eval/screenspot_pro.py    ScreenSpot-Pro evaluation
configs/                  data mixtures and DeepSpeed config
scripts/                  training / evaluation launchers
tools/convert_legacy_checkpoint.py   convert pre-release checkpoints to this format
```

## Citation

```bibtex
@misc{intentloc2026,
  title  = {Reframing GUI Grounding as Intent-Level Object Detection},
  author = {Anonymous},
  year   = {2026},
  note   = {Under review}
}
```

## Acknowledgements

This code builds on [GUI-Actor](https://github.com/microsoft/GUI-Actor) (data pipeline and training
utilities, MIT License) and [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL). Crosshair Attention is
inspired by [SMCA](https://arxiv.org/abs/2101.07448), and the encoder–decoder design by
[GroundingDINO](https://github.com/IDEA-Research/GroundingDINO).
