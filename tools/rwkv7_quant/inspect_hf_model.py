#!/usr/bin/env python3
"""Load the Xiaoke/RWKV7 HF checkpoint with transformers and inspect the module
names + a forward pass, to plan msmodelslim calibration."""
import sys, torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

path = "/hikscale/models/XiaoKe/Xiaoke-5-3B-2611"
tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
print("tokenizer:", type(tok).__name__, "vocab", len(tok))
enc = tok("Hello, world! 你好，世界。", return_tensors="pt")
print("tokens:", {k: v.shape for k, v in enc.items()})
model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16, device_map="cpu")
model.eval()
print("model:", type(model).__name__)
# module names of one block
layer = model.model.layers[1]
for name, mod in layer.named_modules():
    if isinstance(mod, torch.nn.Linear):
        print(f"  Linear {name}: {tuple(mod.weight.shape)}")
print("lm_head:", type(model.lm_head).__name__, tuple(model.lm_head.weight.shape))
with torch.no_grad():
    out = model(**enc, use_cache=False)
print("forward ok, logits", tuple(out.logits.shape))
