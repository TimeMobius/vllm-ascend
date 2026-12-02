#!/usr/bin/env python3
"""Build a synthetic ModelSlim checkpoint for *speed* experiments.

Two recipes, both with per-output-channel weights (quality is not the point
here; the point is to time the GEMM path in the real model):

  static-w8a8 : int8 weight + weight_scale/offset + quant_bias/deq_scale +
                per-tensor input_scale/input_offset  (scheme "W8A8")
  w4a8        : int4 weight packed 2-per-int8 along the output dim +
                weight_scale/offset + scale_bias (zeros)  (scheme "W4A8_DYNAMIC")
"""
import argparse, json, os, shutil
import torch
from safetensors import safe_open
from safetensors.torch import save_file

MAIN = ("attn.r_proj", "attn.k_proj", "attn.v_proj", "attn.o_proj", "ffn.key", "ffn.value")
LORA = ("w_lora.lora.0", "w_lora.lora.2", "a_lora.lora.0", "a_lora.lora.2",
        "v_lora.lora.0", "v_lora.lora.2", "g_lora.lora.0", "g_lora.lora.2")


def q8(w):
    amax = w.abs().amax(1)
    scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax)).to(torch.bfloat16).float()
    q = torch.round(w / scale[:, None]).clamp_(-127, 127).to(torch.int8)
    return q, scale


def q4_packed(w):
    """Symmetric int4, packed as [N/2, K]; element i packs outputs 2i|2i+1."""
    n, k = w.shape
    amax = w.abs().amax(1)
    scale = torch.where(amax > 0, amax / 7.0, torch.ones_like(amax))
    q = torch.round(w / scale[:, None]).clamp_(-7, 7).to(torch.int8) + 8  # 0..15
    q = q.to(torch.uint8).view(n // 2, 2, k)
    packed = (q[:, 0, :] | (q[:, 1, :] << 4)).to(torch.int8)  # low=even, high=odd
    return packed.contiguous(), scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--method", choices=["static-w8a8", "w4a8"], required=True)
    ap.add_argument("--groups", default="main")
    ap.add_argument("--input-scale", type=float, default=0.05)
    args = ap.parse_args()
    groups = set(args.groups.split(","))

    index = json.load(open(os.path.join(args.src, "model.safetensors.index.json")))
    wm = index["weight_map"]
    targets = []
    for name in wm:
        if not name.endswith(".weight"):
            continue
        prefix = name[: -len(".weight")]
        if ("main" in groups and any(prefix.endswith(s) for s in MAIN)) or (
            "lora" in groups and any(prefix.endswith(s) for s in LORA)
        ):
            targets.append(prefix)
    print(f"{args.method}: {len(targets)} modules")

    tensors = {}
    for f in sorted(set(wm.values())):
        with safe_open(os.path.join(args.src, f), framework="pt") as sf:
            for k in sf.keys():
                tensors[k] = sf.get_tensor(k)

    out = dict(tensors)
    desc = {"version": "1.0.0",
            "model_quant_type": "W8A8" if args.method == "static-w8a8" else "W4A8",
            "group_size": 0}
    for name in out:
        desc.setdefault(name, "FLOAT")

    for prefix in targets:
        w = tensors[prefix + ".weight"].to(torch.float32)
        n, k = w.shape
        if args.method == "static-w8a8":
            q, scale = q8(w)
            out[prefix + ".weight"] = q
            out[prefix + ".weight_scale"] = scale.unsqueeze(1).to(torch.bfloat16)
            out[prefix + ".weight_offset"] = torch.zeros((n, 1), dtype=torch.bfloat16)
            out[prefix + ".quant_bias"] = torch.zeros(n, dtype=torch.int32)
            out[prefix + ".deq_scale"] = (scale * args.input_scale).to(torch.float32)
            out[prefix + ".input_scale"] = torch.tensor([args.input_scale], dtype=torch.bfloat16)
            out[prefix + ".input_offset"] = torch.zeros(1, dtype=torch.int8)
            recipe = "W8A8"
            extra = ("weight_scale", "weight_offset", "quant_bias", "deq_scale",
                     "input_scale", "input_offset")
        else:
            q, scale = q4_packed(w)
            out[prefix + ".weight"] = q
            out[prefix + ".weight_scale"] = scale.unsqueeze(1).to(torch.float32)
            out[prefix + ".weight_offset"] = torch.zeros((n, 1), dtype=torch.float32)
            # RowParallel consumes a 16-column per-group scale_bias; the
            # column/replicated projections take one column.
            sb_cols = 16 if prefix.endswith(("o_proj", "ffn.value")) else 1
            out[prefix + ".scale_bias"] = torch.zeros((n, sb_cols), dtype=torch.float32)
            recipe = "W4A8_DYNAMIC"
            extra = ("weight_scale", "weight_offset", "scale_bias")
        for k2 in extra:
            desc[f"{prefix}.{k2}"] = recipe
        desc[prefix + ".weight"] = recipe

    os.makedirs(args.dst, exist_ok=True)
    shard = "quant_model_weight.safetensors"
    save_file(out, os.path.join(args.dst, shard), metadata={"format": "pt"})
    json.dump({"metadata": {"total_size": sum(t.numel() * t.element_size() for t in out.values())},
               "weight_map": {k: shard for k in out}},
              open(os.path.join(args.dst, "model.safetensors.index.json"), "w"), indent=2)
    json.dump(desc, open(os.path.join(args.dst, "quant_model_description.json"), "w"), indent=2)
    for n2 in os.listdir(args.src):
        if n2.endswith((".safetensors", ".index.json")):
            continue
        s, d = os.path.join(args.src, n2), os.path.join(args.dst, n2)
        shutil.copytree(s, d, dirs_exist_ok=True) if os.path.isdir(s) else shutil.copy2(s, d)
    print("wrote", args.dst)


if __name__ == "__main__":
    main()
