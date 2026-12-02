#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Quantize an RWKV7 (XiaoKe) bf16 checkpoint into the Ascend ModelSlim format.

The vLLM-Ascend ``ascend`` quantization path (``AscendModelSlimConfig``) expects
a directory that contains:

* ``quant_model_description.json`` -- per-parameter quant recipes, e.g.
  ``{"model.layers.0.ffn.key.weight": "W8A8_DYNAMIC", ...}``;
* one or more safetensors shards with, per quantized linear module,
  ``<prefix>.weight`` (int8, ``[out, in]``), ``<prefix>.weight_scale``
  (``[out, 1]`` bf16 dequant multiplier) and ``<prefix>.weight_offset``
  (``[out, 1]`` bf16 zero-point, 0 for symmetric quant).

Everything else is copied verbatim from the bf16 checkpoint.

Supported recipes (all implemented here, all symmetric per-output-channel
weights, max-abs scale):

* ``W8A8_DYNAMIC`` -- int8 weights, per-token dynamic int8 activations.
* ``W8A16``        -- int8 weights, bf16 activations (weight-only).
* ``W4A16``        -- int4 weights packed two per int8 byte, bf16 activations
                      (only for schemes that understand this packing).

The RWKV7 recurrent state is never touched: only Linear weights are quantized,
so the fp32 state path stays bit-identical.

Usage::

    python tools/rwkv7_quant/quantize_rwkv7.py \
        --src /hikscale/models/XiaoKe/Xiaoke-5-3B-2611 \
        --dst /mnt/data/Codes/quant_out/xiaoke-3b-w8a8-dynamic \
        --method W8A8_DYNAMIC --modules main
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections import OrderedDict

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# Linear modules that dominate the decode-step weight traffic.
MAIN_MODULES = (
    r"^model\.layers\.\d+\.attn\.(?:r_proj|k_proj|v_proj|o_proj)\.weight$",
    r"^model\.layers\.\d+\.ffn\.(?:key|value)\.weight$",
)
# RWKV7's four low-rank adapters (lora.0 is the down projection, lora.2 the up
# projection).  Small GEMMs: quantizing them saves little bandwidth and adds a
# per-token activation quant on a tiny tensor, so they are opt-in.
LORA_MODULES = (r"^model\.layers\.\d+\.attn\.[a-z]+_lora\.lora\.(?:0|2)\.weight$",)
LM_HEAD_MODULES = (r"^lm_head\.weight$",)

FFN_ONLY_MODULES = (r"^model\.layers\.\d+\.ffn\.(?:key|value)\.weight$",)

MODULE_SETS = {
    "ffn": FFN_ONLY_MODULES,
    "ffn+lm_head": FFN_ONLY_MODULES + LM_HEAD_MODULES,
    "main": MAIN_MODULES,
    "main+lora": MAIN_MODULES + LORA_MODULES,
    "all": MAIN_MODULES + LORA_MODULES + LM_HEAD_MODULES,
}


def _match_any(patterns, name: str) -> bool:
    return any(re.match(p, name) for p in patterns)


def _quantize_w8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel int8 quant, max-abs scale.

    Returns (int8 weight [out, in], scale [out, 1], offset [out, 1]).
    """
    w = weight.to(torch.float32)
    amax = w.abs().amax(dim=1)
    scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
    # Round the scale to the *stored* dtype before quantizing, otherwise the
    # bf16 rounding of the scale (~0.4 %) can push elements past +-127 and
    # double the worst-case per-row error.
    scale = scale.to(weight.dtype).float()
    q = torch.round(w / scale.unsqueeze(1)).clamp_(-127, 127).to(torch.int8)
    return (
        q.contiguous(),
        scale.unsqueeze(1).to(weight.dtype).contiguous(),
        torch.zeros((weight.shape[0], 1), dtype=weight.dtype),
    )


def _quantize_w4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel int4 quant, packed 2 values per int8 byte.

    Layout: ``packed[..., 2*i] = low nibble`` holds the even input channel and
    ``packed[..., 2*i+1] = high nibble`` the odd one.  Values are stored with a
    +8 offset (0..15) so int4 magnitudes stay unsigned in the byte.
    """
    w = weight.to(torch.float32)
    out_features, in_features = w.shape
    if in_features % 2:
        raise ValueError(f"W4 packing needs an even input dim, got {in_features}")
    amax = w.abs().amax(dim=1)
    scale = torch.where(amax > 0, amax / 7.0, torch.ones_like(amax))
    q = torch.round(w / scale.unsqueeze(1)).clamp_(-7, 7).to(torch.int8) + 8
    q = q.to(torch.uint8).view(out_features, in_features // 2, 2)
    packed = (q[:, :, 0] | (q[:, :, 1] << 4)).to(torch.uint8).contiguous()
    return (
        packed,
        scale.unsqueeze(1).to(weight.dtype).contiguous(),
        torch.zeros((out_features, 1), dtype=weight.dtype),
    )


QUANTIZERS = {"W8A8_DYNAMIC": _quantize_w8, "W8A16": _quantize_w8, "W4A16": _quantize_w4}
# ``model_quant_type`` is the checkpoint-level metadata vLLM logs; the
# per-parameter recipes below are what actually drives scheme selection.
MODEL_QUANT_TYPE = {"W8A8_DYNAMIC": "W8A8", "W8A16": "W8A16", "W4A16": "W4A16"}


def load_checkpoint(src: str) -> tuple[OrderedDict[str, torch.Tensor], dict]:
    index_path = os.path.join(src, "model.safetensors.index.json")
    if os.path.exists(index_path):
        index = json.load(open(index_path))
        shard_files = sorted(set(index["weight_map"].values()))
    else:
        shard_files = sorted(f for f in os.listdir(src) if f.endswith(".safetensors"))
        index = None

    tensors: OrderedDict[str, torch.Tensor] = OrderedDict()
    for shard in shard_files:
        with safe_open(os.path.join(src, shard), framework="pt", device="cpu") as f:
            for name in f.keys():
                tensors[name] = f.get_tensor(name)
    return tensors, index


def copy_aux_files(src: str, dst: str) -> None:
    for name in sorted(os.listdir(src)):
        if name.endswith(".safetensors") or name == "model.safetensors.index.json":
            continue
        s, d = os.path.join(src, name), os.path.join(dst, name)
        if os.path.isdir(s):
            shutil.copytree(s, d, dirs_exist_ok=True)
        else:
            shutil.copy2(s, d)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="bf16 checkpoint directory")
    ap.add_argument("--dst", required=True, help="output directory (created)")
    ap.add_argument(
        "--method",
        default="W8A8_DYNAMIC",
        choices=sorted(QUANTIZERS),
        help="ModelSlim recipe to write",
    )
    ap.add_argument(
        "--modules",
        default="main",
        choices=sorted(MODULE_SETS),
        help="which linear modules to quantize (default: main projections + FFN)",
    )
    ap.add_argument("--dry-run", action="store_true", help="only report the byte budget")
    args = ap.parse_args()

    patterns = MODULE_SETS[args.modules]
    quantize = QUANTIZERS[args.method]
    print(f"loading {args.src} ...", flush=True)
    tensors, _ = load_checkpoint(args.src)

    target_names = [n for n in tensors if _match_any(patterns, n) and n.endswith(".weight")]
    total_bf16 = sum(tensors[n].numel() * 2 for n in target_names)
    print(f"targets: {len(target_names)} linear weights, {total_bf16 / 1e9:.3f} GB bf16")

    out: OrderedDict[str, torch.Tensor] = OrderedDict()
    description: dict[str, object] = {
        "version": "1.0.0",
        "model_quant_type": MODEL_QUANT_TYPE[args.method],
        "group_size": 0,
    }
    for name, tensor in tensors.items():
        if name in target_names:
            qweight, scale, offset = quantize(tensor)
            out[name] = qweight
            out[name.replace(".weight", ".weight_scale")] = scale
            out[name.replace(".weight", ".weight_offset")] = offset
            description[name] = args.method
            description[name.replace(".weight", ".weight_scale")] = args.method
            description[name.replace(".weight", ".weight_offset")] = args.method
        else:
            out[name] = tensor
            if not name.endswith((".weight_scale", ".weight_offset")):
                description.setdefault(name, "FLOAT")

    quant_bytes = sum(out[n].numel() * out[n].element_size() for n in target_names)
    if args.dry_run:
        print(f"dry run: {total_bf16 / 1e9:.3f} GB -> {quant_bytes / 1e9:.3f} GB")
        return 0

    os.makedirs(args.dst, exist_ok=True)
    shard_name = "quant_model_weight.safetensors"
    print(f"writing {len(out)} tensors to {args.dst}/{shard_name} ...", flush=True)
    save_file(dict(out), os.path.join(args.dst, shard_name), metadata={"format": "pt"})
    with open(os.path.join(args.dst, "model.safetensors.index.json"), "w") as f:
        json.dump(
            {"metadata": {"total_size": sum(t.numel() * t.element_size() for t in out.values())},
             "weight_map": {name: shard_name for name in out}},
            f,
            indent=2,
        )
    with open(os.path.join(args.dst, "quant_model_description.json"), "w") as f:
        json.dump(description, f, indent=2)
    copy_aux_files(args.src, args.dst)

    total_dst = sum(os.path.getsize(os.path.join(args.dst, n)) for n in os.listdir(args.dst))
    print(
        f"done: {len(target_names)} modules quantized ({args.method}), "
        f"{total_bf16 / 1e9:.3f} GB -> {quant_bytes / 1e9:.3f} GB, "
        f"checkpoint {total_dst / 1e9:.3f} GB"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
