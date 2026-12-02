#!/usr/bin/env python3
"""Official msmodelslim static-W8A8 calibration for Xiaoke-5-3B-2611 (RWKV7).

Pipeline: transformers load (trust_remote_code) -> 128 mixed calibration
samples (128..1024 tokens) -> W8A8QuantConfig(act_method="minmax") static
per-tensor activation quantization of every nn.Linear except lm_head ->
ModelSlim checkpoint that `vllm serve --quantization ascend` can load.

Usage:
    python tools/rwkv7_quant/calibrate_msmodelslim.py \
        --dst /mnt/data/Codes/quant_out/xiaoke-3b-w8a8-static-full \
        [--device npu] [--samples 128] [--disable lm_head]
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
    "中国的高铁网络已成为世界上最大的高速铁路系统，覆盖了全国主要城市和地区。自2008年开通首条商业运营线路以来，中国高铁技术不断进步，运营里程持续增长，为经济社会发展提供了有力支撑。",
    "量子纠缠是指两个或多个粒子之间存在的一种特殊关联，即使它们相隔很远，对其中一个粒子的测量会立即影响另一个粒子的状态。这种现象在经典物理中是无法解释的。",
    "机器学习是人工智能的一个分支，它使计算机能够从数据中学习规律，而无需显式编程。常见的机器学习方法包括监督学习、无监督学习和强化学习。",
    "区块链是一种分布式数据库技术，它通过加密算法将数据存储在多个节点上，确保数据的安全性和不可篡改性。每个区块包含了一定量的交易记录，并通过哈希值与前一区块相连。",
    "线性注意力机制通过将 softmax 注意力近似为核函数形式，把序列长度的二次复杂度降为线性复杂度，因此在长序列建模中具有明显优势。",
    "The history of linear attention mechanisms is long and subtle. Early work replaced the softmax with a kernel feature map so that the attention computation could be written as a running sum over the sequence.",
    "A database index is a data structure that improves the speed of data retrieval operations on a database table at the cost of additional writes and storage space to maintain the index data structure.",
    "The Industrial Revolution was a period of major industrialization and innovation during the late 18th and early 19th centuries, beginning in Great Britain and spreading to Western Europe and North America.",
    "A vaccine is a biological preparation that provides active acquired immunity to a particular infectious disease. It typically contains an agent that resembles a disease-causing microorganism.",
    "Photosynthesis is the process by which green plants and some other organisms use sunlight to synthesize nutrients from carbon dioxide and water. It generally involves the green pigment chlorophyll.",
    "def factorial(n):\n    if n < 0:\n        raise ValueError('negative input')\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result\n\nprint(factorial(10))\n",
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
    "SELECT department, employee, salary FROM (SELECT department, employee, salary, ROW_NUMBER() OVER (PARTITION BY department ORDER BY salary DESC) AS rn FROM employees) t WHERE rn <= 3;\n",
    "class RecurrentState:\n    def __init__(self, heads, dim, value_dim):\n        self.state = torch.zeros(heads, dim, value_dim, dtype=torch.float32)\n\n    def update(self, decay, k, v):\n        self.state = decay * self.state + k.unsqueeze(-1) * v.unsqueeze(-2)\n        return self.state\n",
    "To find the derivative of f(x) = x^3 * ln(x), apply the product rule: f'(x) = 3x^2 ln(x) + x^3 * (1/x) = 3x^2 ln(x) + x^2.",
    "Solve 2^(x+1) = 32. Since 32 = 2^5, we have x + 1 = 5, so x = 4. Verify: 2^5 = 32.",
    "The integral of x * e^x dx can be computed by parts: let u = x, dv = e^x dx, then du = dx, v = e^x, giving x e^x - e^x + C.",
    "北京是中国的首都，也是全国的政治、文化、国际交往和科技创新中心。北京有着三千多年的建城史和八百多年的建都史。",
    "The Pacific Ocean is the largest and deepest of Earth's five oceanic divisions. It extends from the Arctic Ocean in the north to the Southern Ocean in the south.",
    "Photos taken during the expedition show a wide valley covered with snow, with a frozen river winding through the middle and a few isolated tents near the edge.",
    "请用三句话介绍中国的高铁发展。然后解释一下什么是区块链，并举一个生活化的例子。最后写一个 Python 函数计算阶乘。",
]


def build_calib(tok, n_samples: int = 128, seed: int = 0):
    """Batched calibration samples.

    The transformers RWKV7 implementation is O(T^2) (a Python-level scan), so
    long samples are expensive: ~2.7 s for 128 tokens and ~2 min for 1024.
    Samples are therefore grouped by length and batched, which keeps the mixed
    128..1024-token coverage affordable.
    """
    rng = random.Random(seed)

    def make_ids(n_tokens: int):
        ids = []
        while len(ids) < n_tokens:
            ids.extend(tok(rng.choice(TEXTS), add_special_tokens=False)["input_ids"])
        return ids[:n_tokens]

    plan = [(128, 8, 4), (192, 8, 4), (256, 8, 4), (512, 4, 3), (768, 2, 2), (1024, 1, 2)]
    items = []
    total = 0
    for length, batch, groups in plan:
        for _ in range(groups):
            ids = torch.tensor([make_ids(length) for _ in range(batch)], dtype=torch.long)
            items.append({"input_ids": ids})
            total += batch
    print(f"calib: {total} samples in {len(items)} batched forwards "
          f"({[(l, b * g) for l, b, g in plan]})", flush=True)
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "npu"])
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--disable", default="lm_head")
    args = ap.parse_args()

    from msmodelslim.quant import (
        SaveProcessorConfig,
        SessionConfig,
        W8A8ProcessorConfig,
        W8A8QuantConfig,
        quant_model,
    )

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True, dtype=torch.bfloat16
    )
    model.eval()
    if args.device != "cpu":
        # transformers' device_map does not understand "npu"; move explicitly.
        model = model.to(args.device)
    print(f"[{time.time()-t0:.0f}s] model loaded on {args.device}", flush=True)

    calib = build_calib(tok, args.samples)
    if args.device != "cpu":
        dev = torch.device(args.device)
        for item in calib:
            item["input_ids"] = item["input_ids"].to(dev)

    disable = [x for x in args.disable.split(",") if x]
    proc = W8A8ProcessorConfig(cfg=W8A8QuantConfig(act_method="minmax"), disable_names=disable)
    save = SaveProcessorConfig(output_path=args.dst, save_type=["safe_tensor"])
    sess = SessionConfig(
        processor_cfg_map={"w8a8": proc, "save": save},
        calib_data=calib,
        device=args.device,
    )
    print(f"[{time.time()-t0:.0f}s] calibration starts (disable={disable})", flush=True)
    quant_model(model, sess)
    print(f"[{time.time()-t0:.0f}s] done -> {args.dst}", flush=True)
    json.dump({"model": MODEL, "samples": args.samples, "lengths": lens,
               "act_method": "minmax", "disable_names": disable,
               "device": args.device, "texts": len(TEXTS)},
              open(args.dst + "/calib_recipe.json", "w"), indent=2)


if __name__ == "__main__":
    main()
