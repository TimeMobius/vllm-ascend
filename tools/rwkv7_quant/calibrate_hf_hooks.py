#!/usr/bin/env python3
"""Hand-written static-activation calibration for Xiaoke-5-3B-2611 (RWKV7).

msmodelslim's session pipeline accepts this custom architecture but its
Cython feature collector did not finish a single batch in 11 minutes on the
transformers RWKV7 implementation, so this script does the same job directly:
forward hooks on every nn.Linear, batched calibration forwards on the NPU, and
one pass of |x| statistics per module.

Outputs a JSON with, per Linear module name (identical to the checkpoint
parameter names), the per-tensor absmax and a subsampled 99.9th percentile.
`make_static_w8a8.py --scales` consumes it to build a ModelSlim static-W8A8
checkpoint with either statistic.
"""

from __future__ import annotations

import argparse
import json
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "/hikscale/models/XiaoKe/Xiaoke-5-3B-2611"

TEXTS = [
    "中国的高铁网络已成为世界上最大的高速铁路系统，覆盖了全国主要城市和地区。自2008年开通首条商业运营线路以来，中国高铁技术不断进步，运营里程持续增长。",
    "量子纠缠是指两个或多个粒子之间存在的一种特殊关联，即使它们相隔很远，对其中一个粒子的测量会立即影响另一个粒子的状态。",
    "机器学习是人工智能的一个分支，它使计算机能够从数据中学习规律，而无需显式编程。常见的机器学习方法包括监督学习、无监督学习和强化学习。",
    "区块链是一种分布式数据库技术，它通过加密算法将数据存储在多个节点上，确保数据的安全性和不可篡改性。",
    "线性注意力机制通过将 softmax 注意力近似为核函数形式，把序列长度的二次复杂度降为线性复杂度。",
    "The history of linear attention mechanisms is long and subtle. Early work replaced the softmax with a kernel feature map.",
    "A database index is a data structure that improves the speed of data retrieval operations on a database table.",
    "The Industrial Revolution was a period of major industrialization and innovation during the late 18th and early 19th centuries.",
    "A vaccine is a biological preparation that provides active acquired immunity to a particular infectious disease.",
    "Photosynthesis is the process by which green plants use sunlight to synthesize nutrients from carbon dioxide and water.",
    "def factorial(n):\n    if n < 0:\n        raise ValueError('negative')\n    r = 1\n    for i in range(2, n + 1):\n        r *= i\n    return r\n",
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
    "SELECT department, employee, salary FROM (SELECT department, employee, salary, ROW_NUMBER() OVER (PARTITION BY department ORDER BY salary DESC) AS rn FROM employees) t WHERE rn <= 3;\n",
    "class RecurrentState:\n    def __init__(self, heads, dim, vdim):\n        self.state = torch.zeros(heads, dim, vdim)\n\n    def update(self, decay, k, v):\n        self.state = decay * self.state + k.unsqueeze(-1) * v.unsqueeze(-2)\n",
    "To find the derivative of f(x) = x^3 * ln(x), apply the product rule: f'(x) = 3x^2 ln(x) + x^2.",
    "Solve 2^(x+1) = 32. Since 32 = 2^5, we have x + 1 = 5, so x = 4.",
    "北京是中国的首都，也是全国的政治、文化、国际交往和科技创新中心，有着三千多年的建城史。",
    "The Pacific Ocean is the largest and deepest of Earth's five oceanic divisions, extending from the Arctic to the Southern Ocean.",
    "请用三句话介绍中国的高铁发展。然后解释一下什么是区块链，并举一个生活化的例子。",
]


def build_calib(tok, seed: int = 0):
    rng = random.Random(seed)

    def make_ids(n: int):
        ids = []
        while len(ids) < n:
            ids.extend(tok(rng.choice(TEXTS), add_special_tokens=False)["input_ids"])
        return ids[:n]

    # (length, batch, groups); 128..1024 tokens like the serving workload.
    plan = [(128, 8, 4), (192, 8, 4), (256, 8, 4), (512, 4, 3), (768, 2, 2), (1024, 1, 2)]
    items = []
    total = 0
    for length, batch, groups in plan:
        for _ in range(groups):
            items.append(torch.tensor([make_ids(length) for _ in range(batch)], dtype=torch.long))
            total += batch
    print(f"calib: {total} samples, {len(items)} forwards, plan {plan}", flush=True)
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/mnt/data/Codes/quant_out/calib_stats.json")
    ap.add_argument("--device", default="npu")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL, trust_remote_code=True, dtype=torch.bfloat16)
    model.eval()
    if args.device != "cpu":
        model = model.to(args.device)
    print(f"model on {next(model.parameters()).device} ({time.time()-t0:.0f}s)", flush=True)

    stats = {}
    hooks = []

    def make_hook(name):
        def hook(_mod, inp, _out):
            x = inp[0].detach()
            if x.dim() > 2:
                x = x.reshape(-1, x.shape[-1])
            a = x.abs()
            cur = stats.setdefault(name, {"absmax": 0.0, "q999": 0.0, "count": 0})
            cur["absmax"] = max(cur["absmax"], float(a.amax().item()))
            flat = a.flatten()
            if flat.numel() > 65536:
                flat = flat[:: flat.numel() // 65536 + 1]
            cur["q999"] = max(cur["q999"], float(torch.quantile(flat.float(), 0.999).item()))
            cur["count"] += int(x.shape[0])
        return hook

    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            hooks.append(mod.register_forward_hook(make_hook(name)))
    print(f"hooked {len(hooks)} Linear modules", flush=True)

    calib = build_calib(tok)
    for i, ids in enumerate(calib):
        if args.device != "cpu":
            ids = ids.to(args.device)
        with torch.no_grad():
            model(input_ids=ids, use_cache=False)
        if i % 5 == 0:
            print(f"  forward {i+1}/{len(calib)} ({time.time()-t0:.0f}s)", flush=True)
    for h in hooks:
        h.remove()

    # lm_head is calibrated by the same pass (its input is the final hidden).
    json.dump({"model": MODEL, "device": args.device, "stats": stats},
              open(args.out, "w"), indent=2)
    print(f"wrote {args.out}: {len(stats)} modules, e.g. {list(stats.items())[:2]}", flush=True)


if __name__ == "__main__":
    main()
