#!/usr/bin/env python3
"""Build a ModelSlim *static* W8A8 checkpoint (dummy or supplied per-tensor
activation scales) for speed experiments.

Static W8A8 differs from W8A8_DYNAMIC only in the activation side: the
activation is quantized once with a per-tensor scale (input_scale) instead of
a per-token dynamic scale, so the GEMM runs without a pertoken epilogue.
"""
import argparse, glob, json, os, shutil
import torch
from safetensors import safe_open
from safetensors.torch import save_file

MAIN = ("attn.r_proj", "attn.k_proj", "attn.v_proj", "attn.o_proj", "ffn.key", "ffn.value")
LORA = ("w_lora.lora.0", "w_lora.lora.2", "a_lora.lora.0", "a_lora.lora.2",
        "v_lora.lora.0", "v_lora.lora.2", "g_lora.lora.0", "g_lora.lora.2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--groups", default="main", help="comma list of main,lora,lm_head")
    ap.add_argument("--input-scale", type=float, default=0.05,
                    help="fallback per-tensor activation scale when --scales is not given")
    ap.add_argument("--scales", default="", help="calib_stats.json from calibrate_hf_hooks.py")
    ap.add_argument("--stat", default="absmax", choices=["absmax", "q999"],
                    help="which activation statistic to turn into input_scale")
    args = ap.parse_args()
    groups = set(args.groups.split(","))

    index = json.load(open(os.path.join(args.src, "model.safetensors.index.json")))
    wm = index["weight_map"]
    targets = []
    for name in wm:
        if not name.endswith(".weight"):
            continue
        prefix = name[: -len(".weight")]
        for g in groups:
            if g == "main" and any(prefix.endswith(s) for s in MAIN):
                targets.append(prefix)
            elif g == "lora" and any(prefix.endswith(s) for s in LORA):
                targets.append(prefix)
            elif g == "lm_head" and prefix == "lm_head":
                targets.append(prefix)
    targets = sorted(set(targets))
    print(f"static W8A8: {len(targets)} modules (groups={sorted(groups)})")
    calib = {}
    if args.scales:
        calib = json.load(open(args.scales))["stats"]
        print(f"using {args.stat} scales from {args.scales} ({len(calib)} modules)")

    tensors = {}
    for f in sorted(set(wm.values())):
        with safe_open(os.path.join(args.src, f), framework="pt") as sf:
            for k in sf.keys():
                tensors[k] = sf.get_tensor(k)

    out = {}
    desc = {"version": "1.0.0", "model_quant_type": "W8A8", "group_size": 0}
    for name, t in tensors.items():
        out[name] = t
        desc.setdefault(name, "FLOAT")
    for prefix in targets:
        w = tensors[prefix + ".weight"].to(torch.float32)
        keys = [prefix + ".weight", prefix + ".weight_scale", prefix + ".weight_offset",
                prefix + ".quant_bias", prefix + ".deq_scale", prefix + ".input_scale",
                prefix + ".input_offset"]
        if any(k not in tensors or tensors[k].numel() == 0 for k in (keys[0],)):
            print("  skip (no weight):", prefix)
            continue
        amax = w.abs().amax(1)
        scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax)).to(torch.bfloat16).float()
        q = torch.round(w / scale[:, None]).clamp_(-127, 127).to(torch.int8)
        act = calib.get(prefix)
        scale_act = float(act[args.stat]) / 127.0 if act and act[args.stat] > 0 else args.input_scale
        ins = torch.tensor([scale_act], dtype=torch.bfloat16)
        out[prefix + ".weight"] = q
        out[prefix + ".weight_scale"] = scale.unsqueeze(1).to(torch.bfloat16)
        out[prefix + ".weight_offset"] = torch.zeros((w.shape[0], 1), dtype=torch.bfloat16)
        out[prefix + ".quant_bias"] = torch.zeros(w.shape[0], dtype=torch.int32)
        out[prefix + ".deq_scale"] = (scale * scale_act).to(torch.float32)
        out[prefix + ".input_scale"] = ins
        out[prefix + ".input_offset"] = torch.zeros(1, dtype=torch.int8)
        for k in keys:
            desc[k] = "W8A8"
    os.makedirs(args.dst, exist_ok=True)
    shard = "quant_model_weight.safetensors"
    save_file(out, os.path.join(args.dst, shard), metadata={"format": "pt"})
    json.dump({"metadata": {"total_size": sum(t.numel() * t.element_size() for t in out.values())},
               "weight_map": {k: shard for k in out}},
              open(os.path.join(args.dst, "model.safetensors.index.json"), "w"), indent=2)
    json.dump(desc, open(os.path.join(args.dst, "quant_model_description.json"), "w"), indent=2)
    for n in os.listdir(args.src):
        if n.endswith((".safetensors", ".index.json")):
            continue
        s, d = os.path.join(args.src, n), os.path.join(args.dst, n)
        shutil.copytree(s, d, dirs_exist_ok=True) if os.path.isdir(s) else shutil.copy2(s, d)
    print("wrote", args.dst, "targets:", len(targets))


if __name__ == "__main__":
    main()
