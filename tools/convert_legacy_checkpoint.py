"""Convert a pre-release (GUI-Actor-codebase) checkpoint into the IntentLoc format.

Renames the head parameters to the paper terminology (see
``intentloc.modeling_intentloc.LEGACY_KEY_MAPPING``), drops parameters that never
influence the output (value path / FFN of the last decoder layer and the final
decoder norm), rewrites ``config.json`` and copies tokenizer / processor files.

    python tools/convert_legacy_checkpoint.py --src <old_ckpt_dir> --dst <new_dir>
"""

import argparse
import json
import os
import re
import shutil
import types

from safetensors import safe_open
from safetensors.torch import save_file

from intentloc.modeling_intentloc import LEGACY_KEY_MAPPING, resolve_intentloc_config

COPY_FILES = [
    "added_tokens.json",
    "chat_template.json",
    "generation_config.json",
    "merges.txt",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]


def rename_key(key: str) -> str:
    for pattern, replacement in LEGACY_KEY_MAPPING.items():  # same first-match semantics as transformers
        new_key, n = re.subn(pattern, replacement, key)
        if n:
            return new_key
    return key


def is_unused(key: str, num_layers: int) -> bool:
    last = rf"^intentloc_head\.decoder\.layers\.{num_layers - 1}\."
    return (
        key.startswith("intentloc_head.unused_legacy.")
        or re.match(last + r"(ffn|ffn_norm)\.", key) is not None
        or re.match(last + r"cross_attn\.out_proj\.", key) is not None
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    args = parser.parse_args()
    if os.path.exists(args.dst) and os.listdir(args.dst):
        raise SystemExit(f"Destination {args.dst} is not empty.")
    os.makedirs(args.dst, exist_ok=True)

    with open(os.path.join(args.src, "config.json")) as f:
        config = types.SimpleNamespace(**json.load(f))
    if getattr(config, "patch_distribution_head", "final_cross_attention") != "final_cross_attention":
        raise SystemExit("Only checkpoints with the final cross-attention readout (DCAR) are supported.")
    resolve_intentloc_config(config)
    config.architectures = ["IntentLocForConditionalGeneration"]
    num_layers = config.intentloc_num_layers

    with open(os.path.join(args.src, "model.safetensors.index.json")) as f:
        index = json.load(f)
    shards = sorted(set(index["weight_map"].values()))
    new_weight_map, dropped, renamed, total_size = {}, [], 0, 0
    for shard in shards:
        tensors = {}
        with safe_open(os.path.join(args.src, shard), framework="pt") as f:
            for key in f.keys():
                new_key = rename_key(key)
                if is_unused(new_key, num_layers):
                    dropped.append(key)
                    continue
                renamed += new_key != key
                tensor = f.get_tensor(key)
                tensors[new_key] = tensor
                new_weight_map[new_key] = shard
                total_size += tensor.numel() * tensor.element_size()
        save_file(tensors, os.path.join(args.dst, shard), metadata={"format": "pt"})
        print(f"wrote {shard}: {len(tensors)} tensors")

    with open(os.path.join(args.dst, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total_size}, "weight_map": dict(sorted(new_weight_map.items()))},
                  f, indent=2)
    with open(os.path.join(args.dst, "config.json"), "w") as f:
        json.dump(vars(config), f, indent=2, sort_keys=True)
    for name in COPY_FILES:
        if os.path.exists(os.path.join(args.src, name)):
            shutil.copy2(os.path.join(args.src, name), os.path.join(args.dst, name))
    print(f"renamed {renamed} head tensors, dropped {len(dropped)} unused tensors:")
    for key in dropped:
        print(f"  - {key}")


if __name__ == "__main__":
    main()
