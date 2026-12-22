<div align="center">

# IntentLoc

**Reframing GUI Grounding as Intent-Level Object Detection**

Official implementation of *IntentLoc: Reframing GUI Grounding as Intent-Level Object Detection*.

[![Hugging Face Daily Papers](https://img.shields.io/badge/🤗%20Daily%20Papers-2612.32063-yellow)](https://huggingface.co/papers/2612.32063)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB.svg)](https://www.python.org)
[![PyTorch 2.8](https://img.shields.io/badge/PyTorch-2.8-EE4C2C.svg)](https://pytorch.org)
[![Paper](https://img.shields.io/badge/Paper-PDF-B31B1B.svg)](assets/IntentLoc_paper.pdf)
[![arXiv](https://img.shields.io/badge/arXiv-2612.32063-B31B1B.svg)](https://arxiv.org/abs/2612.32063)
[![Project Page](https://img.shields.io/badge/Project-Page-4B9CD3.svg)](https://intentloc.vercel.app/)
[![Model](https://img.shields.io/badge/🤗%20Model-IntentLoc--GUI--7B-blue)](https://huggingface.co/fansunqi/IntentLoc-GUI-7B)
[![Model](https://img.shields.io/badge/🤗%20Model-IntentLoc--Embodied--3B-blue)](https://huggingface.co/fansunqi/IntentLoc-Embodied-3B)
[![Benchmark](https://img.shields.io/badge/🤗%20Dataset-Atypical--GUI--Bench-yellow)](https://huggingface.co/datasets/fansunqi/Atypical-GUI-Bench)
[![Data](https://img.shields.io/badge/🤗%20Dataset-IntentLoc--Grounding--Data-yellow)](https://huggingface.co/datasets/fansunqi/IntentLoc-Grounding-Data)

[Paper](assets/IntentLoc_paper.pdf) · [arXiv](https://arxiv.org/abs/2612.32063) · [HF Daily Papers](https://huggingface.co/papers/2612.32063) · [Project page](https://intentloc.vercel.app/)

</div>

<p align="center">
  <img src="assets/teaser.png" width="100%">
</p>

<p align="center">
  <i><b>Figure 1.</b> <b>(a)</b> LLM-based coordinate prediction suffers from error-prone
  position-to-coordinate mapping, while <b>(b)</b> detection models provide strong spatial modeling but
  lack high-level intent understanding. <b>(c)</b> IntentLoc bridges the two paradigms by letting a
  semantic query interact with visual features, enabling precise and robust grounding.</i>
</p>

## Abstract

VLM-based GUI agents formulate grounding as coordinate prediction, forcing the model to learn a
mapping from spatial locations to discrete coordinate tokens without explicit spatial supervision. We
revisit GUI grounding from a spatial detection perspective and find that existing object detectors
propose GUI-element-like regions but rarely rank the intended one first — they lack high-level intent
understanding. We therefore propose **IntentLoc**, an intent-level object detection model that uses
high-level semantic queries to equip a detector with intent understanding, and introduces **Crosshair
Attention** to progressively locate small GUI targets. Under the same backbone and training data,
IntentLoc-GUI outperforms pure coordinate prediction baselines by **10.6 points**, averaged with equal
weight over four GUI grounding benchmarks and two model sizes. We further introduce
**Atypical-GUI-Bench**, a manually curated benchmark for evaluating the robustness and generalization
of GUI grounding models under atypical in-the-wild visual observations. Additionally, when integrated
into an agentic framework with a VLM planner, our approach improves success on end-to-end GUI tasks.

## Resources

| Resource | Link |
|---|---|
| Paper | [assets/IntentLoc_paper.pdf](assets/IntentLoc_paper.pdf) |
| arXiv | [arXiv:2612.32063](https://arxiv.org/abs/2612.32063) |
| HuggingFace Papers | [2612.32063](https://huggingface.co/papers/2612.32063) |
| Project page | [intentloc.vercel.app](https://intentloc.vercel.app/) |
| **Model:** IntentLoc-GUI-7B | [🤗 fansunqi/IntentLoc-GUI-7B](https://huggingface.co/fansunqi/IntentLoc-GUI-7B) |
| **Model:** IntentLoc-Embodied-3B | [🤗 fansunqi/IntentLoc-Embodied-3B](https://huggingface.co/fansunqi/IntentLoc-Embodied-3B) |
| **Benchmark:** Atypical-GUI-Bench (1,000 samples) | [🤗 fansunqi/Atypical-GUI-Bench](https://huggingface.co/datasets/fansunqi/Atypical-GUI-Bench) |
| **Training data:** IntentLoc-Grounding-Data (78,853 samples) | [🤗 fansunqi/IntentLoc-Grounding-Data](https://huggingface.co/datasets/fansunqi/IntentLoc-Grounding-Data) |
| GUI-Actor-Data (public grounding corpus, used as well) | [🤗 cckeivnn/GUI-Actor-Data](https://huggingface.co/datasets/cckevinn/GUI-Actor-Data) |
| **Benchmark:** RoboRefIt 2K test split (pointing) | [🤗 IffYuan/Roborefit](https://huggingface.co/datasets/IffYuan/Roborefit) |
| **Training data:** RoboRefIt 35K (pointing) | [🤗 IffYuan/Embodied-R1-Dataset](https://huggingface.co/datasets/IffYuan/Embodied-R1-Dataset) |

## Method

<p align="center">
  <img src="assets/architecture.png" width="88%">
</p>

<p align="center">
  <i><b>Figure 2. Overview of the IntentLoc architecture.</b> <b>Top left:</b> the semantic query and
  visual features are extracted from the VLM backbone. <b>Bottom left:</b> the encoder aggregates the
  visual features into a visual memory. <b>Right:</b> the decoder introduces layer-wise crosshairs that
  guide cross-attention, and the final attention logits are read out directly as a patch
  distribution.</i>
</p>

Given a screenshot and an instruction, the VLM encodes the instruction into an intent-level
**semantic query** (the hidden state of a placeholder token) and produces both raw and contextualized
visual tokens, which are fused and aggregated into a visual memory by a Transformer encoder. An
L-layer Crosshair Attention decoder then predicts, at every layer, a 2D **crosshair** that biases
cross-attention towards the hypothesized region, so the query refines its location coarse-to-fine.
Every crosshair is directly supervised with the center of the target patch distribution, and the
final layer's cross-attention logits are combined across heads by **Direct Cross-Attention Readout**
(DCAR) to produce the output patch distribution. At inference, patches above `0.3 × max` are grouped
into connected components and the highest-scoring component's weighted centroid is returned as the
click point.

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

| Model | Backbone | Benchmark | Weights |
|---|---|---|---|
| IntentLoc-GUI-7B | Qwen2.5-VL-7B-Instruct | ScreenSpot-Pro 58.7 | [🤗 fansunqi/IntentLoc-GUI-7B](https://huggingface.co/fansunqi/IntentLoc-GUI-7B) |
| IntentLoc-Embodied-3B | Qwen2.5-VL-3B-Instruct | RoboRefIt 88.4 | [🤗 fansunqi/IntentLoc-Embodied-3B](https://huggingface.co/fansunqi/IntentLoc-Embodied-3B) |

## Installation

The code was developed and tested with the environment below (Linux, NVIDIA H20, driver 535,
CUDA 12.8 PyTorch wheels):

| Package | Version |
|---|---|
| Python | 3.10 |
| PyTorch / torchvision | 2.8.0 / 0.23.0 (cu128) |
| transformers | 4.51.3 (required) |
| accelerate | 1.10.1 |
| DeepSpeed | 0.18.5 |
| flash-attn | 2.8.3 |
| liger-kernel (optional, training) | 0.6.5 |
| qwen-vl-utils | 0.0.11 |

**1. Create the conda environment**

```bash
git clone <this repo> && cd IntentLoc
conda create -n intentloc python=3.10 -y
conda activate intentloc
```

**2. Install PyTorch (CUDA 12.8 build)**

```bash
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
```

For another CUDA version, pick the matching index URL from <https://pytorch.org/get-started/previous-versions/>
and keep `torch==2.8.0`.

**3. Install FlashAttention-2**

```bash
pip install flash-attn==2.8.3 --no-build-isolation
```

If no prebuilt wheel matches your setup, pip compiles it from source, which needs `nvcc` and can take
a long time; you can instead download a wheel matching your Python / torch / CUDA versions from the
[flash-attention releases](https://github.com/Dao-AILab/flash-attention/releases). Without
FlashAttention, pass `attn_implementation="sdpa"` to `load_model` (inference) or
`--attn_implementation sdpa` to `train.py`.

**4. Install the remaining dependencies and this package**

```bash
pip install -r requirements.txt
pip install -e .
```

`requirements.txt` pins `transformers==4.51.3`; this exact version is required because the model
subclasses `Qwen2_5_VLForConditionalGeneration` from it. DeepSpeed needs no compiled CUDA ops here
(training uses the PyTorch AdamW optimizer). `liger-kernel` is optional: it reduces training memory
and is skipped automatically if missing (or set `INTENTLOC_DISABLE_LIGER=1`).

**5. Check the installation**

```bash
python -c "import torch, transformers, flash_attn, deepspeed, intentloc; \
print(torch.__version__, torch.cuda.is_available(), transformers.__version__, flash_attn.__version__, deepspeed.__version__)"
PYTHONPATH=src python tests/test_intentloc_head.py   # CPU unit tests, a few seconds
```

Inference only needs PyTorch, transformers, flash-attn (or SDPA) and qwen-vl-utils; DeepSpeed,
liger-kernel and TensorBoard are only used for training.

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

The recipe is two stages: a warm start that trains only the IntentLoc head (VLM frozen), then a joint
SFT of the whole model with separate learning rates. This section walks through it from an empty
machine.

**Why two stages.** The split exists to make the comparison with GUI-Actor fair. Stage 1 uses exactly
the GUI-Actor corpus and the same backbone, so its output is a drop-in counterpart of GUI-Actor's own
training setup; only stage 2 adds IntentLoc-Grounding-Data (two exposures). This keeps the effect of
the architecture separate from the effect of extra training data.

The split is a fairness device, not a requirement. IntentLoc also trains in a single joint run over a
mixture of GUI-Actor-Data and IntentLoc-Grounding-Data — see
[One-stage alternative](#one-stage-alternative-train-on-the-mixture-directly) at the end of this section.

### Step 0: requirements

- The environment from [Installation](#installation), plus `unzip`.
- Disk: roughly 300 GB for the full GUI-Actor-Data (its UGround images alone are ~240 GB) and ~40 GB
  for IntentLoc-Grounding-Data (20 GB download, 20 GB after conversion).
- GPUs: the released recipe used 8× H20. Fewer GPUs work for a smoke test (`--max_steps`), but keep
  the global batch size at 64 by adjusting `PER_DEVICE_BATCH_SIZE` / `GRAD_ACCUM`.

### Step 1: download and prepare the data

```bash
bash scripts/prepare_data.sh            # all steps below, idempotent
```

The script performs five steps and prints what it does:

1. **Download [GUI-Actor-Data](https://huggingface.co/datasets/cckevinn/GUI-Actor-Data)** into
   `data/gui_actor/` (1.25M grounding samples from UGround, GUICourse, AMEX, AndroidControl and
   Wave-UI).
2. **Extract its image archives.** UGround is one zip split over six files and AMEX over three parts;
   the script concatenates the parts, then unzips every archive into the layout the data config
   expects:
   ```text
   data/gui_actor/
     uground_bbox.json  guienv_bbox.json  guiact_bbox.json
     amex_bbox.json     androidcontrol_bbox.json  wave_ui_bbox.json
     Uground_images/Uground/images/     guienvs/images/
     GUIAct/web_imgs/                   amex_images/screenshots/
     AndroidControl/tfrecord/images/    Wave-UI/images_fixed/
   ```
3. **Download [IntentLoc-Grounding-Data](https://huggingface.co/datasets/fansunqi/IntentLoc-Grounding-Data)**
   (78,853 samples, parquet with embedded screenshots) into `data/intentloc_grounding_raw/`.
4. **Convert it** with [`scripts/to_gui_actor_format.py`](scripts/to_gui_actor_format.py): the
   screenshots are written out as files and the annotations become GUI-Actor-format JSON.
   ```text
   data/intentloc_grounding/
     images/                            # 78,853 screenshots
     intentloc_grounding_data.json
   ```
5. **Verify the layout** (see Step 2) and print the two environment variables to export.

Useful flags: `--check` (verify only, download nothing), `--skip-download` (reuse what is on disk),
`--skip-extract`, `--limit=N` (convert only N IntentLoc-Grounding-Data samples for a quick run), and
`DATA_ROOT=<dir>` to place everything somewhere other than `./data`.

### Step 2: point the training at the data

Either export the two variables printed by the script:

```bash
export GUI_ACTOR_DATA=$PWD/data/gui_actor
export INTENTLOC_EXTRA_DATA=$PWD/data/intentloc_grounding
```

or pass them per command, as in the examples below. `configs/data/gui_actor_data.yaml` (GUI-Actor data
only, used by stage 1) and `configs/data/gui_actor_data_plus_extra.yaml` (GUI-Actor data ×1 +
IntentLoc-Grounding-Data ×2, used by stage 2) expand these variables and can be edited freely.

Data configs are YAML mixtures. Each entry supports
`sampling_strategy: all | first:N | end:N | random:N | random:P%`, and listing the same file twice
repeats it; that is how the 2× exposure of the additional data is expressed.

### Step 3: check the pipeline before training

A 2-GPU, few-step run on the base model verifies data loading, loss, checkpointing and resume:

```bash
NUM_GPUS=2 PER_DEVICE_BATCH_SIZE=1 GRAD_ACCUM=4 \
GUI_ACTOR_DATA=... INTENTLOC_EXTRA_DATA=... \
OUTPUT_DIR=checkpoints/smoke_stage1 bash scripts/train_stage1_warmup.sh --max_steps 10
```

The log should show `loss_breakdown/patch_loss` and `loss_breakdown/crosshair_loss` at every logging
step, and `checkpoints/smoke_stage1` should contain `checkpoint-10`.

### Step 4: stage 1, warm start (VLM frozen)

One epoch over GUI-Actor-Data, only the IntentLoc head and the new token embeddings are trained:

```bash
GUI_ACTOR_DATA=/path/to/gui_actor \
BASE_MODEL=Qwen/Qwen2.5-VL-7B-Instruct \
OUTPUT_DIR=checkpoints/intentloc_gui_7b_stage1 \
bash scripts/train_stage1_warmup.sh
```

### Step 5: stage 2, joint SFT

Starts from a stage-1 checkpoint and trains all parameters on the joint mixture:

```bash
GUI_ACTOR_DATA=/path/to/gui_actor \
INTENTLOC_EXTRA_DATA=/path/to/intentloc_grounding \
STAGE1_CKPT=checkpoints/intentloc_gui_7b_stage1/checkpoint-16000 \
OUTPUT_DIR=checkpoints/intentloc_gui_7b_stage2 \
bash scripts/train_stage2_sft.sh
```

Both scripts accept extra `train.py` arguments, e.g. `--max_steps`, `--save_steps`,
`--intentloc_num_layers`, `--use_crosshair False` (vanilla cross-attention),
`--use_dual_visual_fusion False` (raw visual features only), `--crosshair_loss_weight`. Training
resumes automatically from the latest `checkpoint-*` in `OUTPUT_DIR`.

### One-stage alternative: train on the mixture directly

The two-stage schedule is not required to train IntentLoc. A single joint run over
GUI-Actor-Data and IntentLoc-Grounding-Data also works, and is simpler: it starts from the base VLM,
trains every parameter from the first step, and needs no stage-1 checkpoint. Use the same mixture
config as stage 2 with `--tune_backbone True`:

```bash
GUI_ACTOR_DATA=/path/to/gui_actor \\
INTENTLOC_EXTRA_DATA=/path/to/intentloc_grounding \\
BASE_MODEL=Qwen/Qwen2.5-VL-7B-Instruct \\
OUTPUT_DIR=checkpoints/intentloc_gui_7b_mixed \\
bash scripts/train_stage1_warmup.sh \\
  --data_path configs/data/gui_actor_data_plus_extra.yaml --tune_backbone True
```

The trade-off is the one described above: the mixture is the cheaper recipe to run, but the result is
no longer a controlled comparison against GUI-Actor, because the additional data is present from the
first step. Also note that stage 1's learning rates (5e-5) are tuned for training the head with a
frozen backbone; for a full-parameter run use stage 2's rates instead, e.g.

```bash
  --learning_rate 5e-6 --learning_rate_head 1e-6 --learning_rate_crosshair 5e-5 \\
  --lm_loss_weight 1.0 --patch_loss_weight 0.5 --lr_scheduler_type linear --warmup_ratio 0.1
```

### Data format

Both sources end up in the [GUI-Actor](https://github.com/microsoft/GUI-Actor) JSON format:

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
tokens, and the patches intersecting `bbox_gt` form the target patch distribution.

## IntentLoc-Embodied: natural-image pointing

The same architecture applies beyond GUI screenshots. **IntentLoc-Embodied-3B** is trained on the
RoboRefIt referring-expression grounding corpus of cluttered indoor scenes, where a model must click
the object a phrase refers to rather than a UI element. It reaches **88.4%** point-in-region accuracy
on the official RoboRefIt 2K test split.

| | |
|---|---|
| Backbone | Qwen2.5-VL-3B-Instruct |
| Weight | [🤗 fansunqi/IntentLoc-Embodied-3B](https://huggingface.co/fansunqi/IntentLoc-Embodied-3B) |
| Training data | RoboRefIt train split, 35,000 referring expressions |
| Target | Gaussian patch distribution (σ = 1.5 patches) instead of the uniform box target of Eq. (6) |
| RoboRefIt 2K | 88.4 (1768/2000) |

The Gaussian target is the difference from the GUI recipe: it is what makes the same architecture work
for natural images, where targets are small and often curved rather than rectangular. Both targets are
supported (`--target_distribution uniform|gaussian`), and the uniform variant is a useful ablation.

### Step 0: requirements

Same environment as the GUI part, and roughly 16 GB of disk for the training split.

### Step 1: download the data

```bash
bash scripts/prepare_embodied_data.sh
```

Three steps, all idempotent:

1. **RoboRefIt 2K test split** (the benchmark) from
   [IffYuan/Roborefit](https://huggingface.co/datasets/IffYuan/Roborefit) into
   `data/embodied/roborefit/data/`. Two parquet shards of 1,000 samples each.
2. **RoboRefIt 35K training split** from
   [IffYuan/Embodied-R1-Dataset](https://huggingface.co/datasets/IffYuan/Embodied-R1-Dataset) into
   `data/embodied/train/roborefit/`.
3. **Verify**: checks that both test shards have 1,000 rows and the training split has 35,000.

Flags: `--benchmark-only` (skip the 15 GB training split), `--check` (verify an existing layout),
`EMBODIED_ROOT=<dir>` to put everything elsewhere.

Two things to watch out for:

- The benchmark lives under `data/` inside the HF repo, so the files are
  `<root>/data/test-00000-of-00002.parquet` and `...-00001-...`. Passing only one of them, or the 1K
  `test.parquet` that ships inside the training-data release, silently changes the sample count.
- Do not resize the screenshots. Unlike the GUI benchmarks there is no 3200×1800 pre-resize; images
  go in at native resolution, bounded by the processor's `max_pixels`.

### Step 2: point the training at the data

```bash
export EMBODIED_DATA=$PWD/data/embodied/train/roborefit
```

`configs/data/roborefit_35k.yaml` expands this variable. By default it lists the single 35K shard.

### Step 3: stage 1, warm start (VLM frozen)

```bash
BASE_MODEL=Qwen/Qwen2.5-VL-3B-Instruct \
OUTPUT_DIR=checkpoints/intentloc_embodied_3b_stage1 \
NUM_GPUS=2 bash scripts/train_embodied_stage1.sh
```

One epoch over the 35K training split (2,188 optimizer steps at batch 16), about 40 minutes on 2× H20.

### Step 4: stage 2, joint SFT with the Gaussian target

```bash
STAGE1_CKPT=checkpoints/intentloc_embodied_3b_stage1/checkpoint-2188 \
TARGET_DISTRIBUTION=gaussian \
OUTPUT_DIR=checkpoints/intentloc_embodied_3b_stage2 \
NUM_GPUS=2 bash scripts/train_embodied_stage2.sh
```

One epoch (2,188 steps), about 85 minutes on 2× H20. This produces the released checkpoint. Use
`TARGET_DISTRIBUTION=uniform` for the ablation.

### Step 5: evaluate

```bash
bash scripts/eval_roborefit.sh checkpoints/intentloc_embodied_3b_stage2 data/embodied/roborefit 0
```

A prediction counts as correct when the predicted point falls inside the target region, following the
Embodied-R1 protocol. The script prints accuracy and writes per-sample predictions, boxes and
crosshairs to `results/roborefit/<run>/predictions.json`.

## Repository structure

```
assets/                   teaser and architecture figures used in this README
src/intentloc/
  modeling_intentloc.py   IntentLoc head + Qwen2.5-VL wrapper (training forward, single-pass `locate`)
  dataset.py              GUI-Actor-format grounding dataset and collator
  embodied_dataset.py     RoboRefIt / Embodied-R1 parquet REG dataset
  trainer.py              HF Trainer: per-module learning rates, length-grouped sampling, loss logging
  inference.py            prompt construction and patch distribution -> click point
  deepspeed_patch.py      speed fix for DeepSpeed>=0.18 ZeRO hook accounting
train.py                  training entry point (both stages)
eval/screenspot_pro.py    ScreenSpot-Pro evaluation (GUI)
eval/roborefit.py         RoboRefIt evaluation (natural images)
configs/                  data mixtures and DeepSpeed config
scripts/
  prepare_data.sh         download GUI-Actor-Data + IntentLoc-Grounding-Data, extract, convert, verify
  prepare_embodied_data.sh  download the RoboRefIt benchmark + 35K training split, verify
  to_gui_actor_format.py  parquet -> images + GUI-Actor-format training JSON
  train_embodied_stage{1,2}.sh  IntentLoc-Embodied launchers
  eval_roborefit.sh       RoboRefIt evaluation launcher
  train_stage1_warmup.sh  stage-1 launcher
  train_stage2_sft.sh     stage-2 launcher
  eval_screenspot_pro.sh  evaluation launcher
tools/convert_legacy_checkpoint.py   convert pre-release checkpoints to this format
```

## Citation

If you find our work useful, please cite:

```bibtex
@misc{fan2026reframingguigroundingintentlevel,
      title={Reframing GUI Grounding as Intent-Level Object Detection}, 
      author={Sunqi Fan and Lingshan Chen and Shilong Liu and Xin Lai and Chengquan Zhang and Zhiguang Liu and Meng-Hao Guo and Shi-Min Hu},
      year={2026},
      eprint={2612.32063},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.32063}, 
}
```

## Acknowledgements

This code builds on [GUI-Actor](https://github.com/microsoft/GUI-Actor) (data pipeline and training
utilities, MIT License) and [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL). Crosshair Attention is
inspired by [SMCA](https://arxiv.org/abs/2101.07448), and the encoder–decoder design by
[GroundingDINO](https://github.com/IDEA-Research/GroundingDINO).
