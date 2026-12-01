#!/usr/bin/env python3
"""Quality probe for the RWKV7 quantization work: fixed prompts + logprobs.

Two modes::

    # collect
    python eval_quality.py collect http://127.0.0.1:8420 xk-base out.json [--ntok 96]
    # compare bf16 reference vs quantized run
    python eval_quality.py compare out_bf16.json out_w8a8.json

``collect`` stores, per prompt, the generated text plus the per-position
top-k logprob distributions (renormalised over the top-k mass) so the compare
step can report text agreement, token-level agreement, KL divergence and the
max per-token logprob delta.
"""

from __future__ import annotations

import json
import math
import sys
import urllib.request

PROMPTS = [
    # Chinese open-ended
    "请用三句话介绍中国的高铁发展。",
    "解释一下什么是区块链，并举一个生活化的例子。",
    "写一段关于秋天的散文，100字左右。",
    "用一句话概括《红楼梦》的主题。",
    "如果地球突然停止自转，会发生什么？请分点说明。",
    "推荐三本适合初学者的人工智能书籍，并说明理由。",
    # English open-ended
    "Explain the difference between TCP and UDP in simple terms.",
    "Write a short poem about the ocean at night.",
    "What are the main causes of the Industrial Revolution?",
    "Describe how a vaccine works in two paragraphs.",
    "Give me three tips for learning a new language efficiently.",
    "Summarize the plot of Hamlet in under 80 words.",
    # code / math
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "Implement binary search in Python and explain its complexity.",
    "What is the derivative of f(x) = x^3 * ln(x)? Show the steps.",
    "Solve for x: 2^(x+1) = 32. Explain each step.",
    "Write a SQL query that returns the top 3 highest-paid employees per department.",
    "Explain what a race condition is and how to prevent it in multithreaded code.",
    # reasoning / instruction following
    "List five countries in Europe and their capitals, one per line.",
    "Translate the following into English: '量化会带来一定的精度损失，但可以显著提升推理速度。'",
]

QA8 = [
    "中国的首都是哪里？只答城市名",
    "1+1等于几？只回答数字",
    "用一句话解释什么是量子纠缠",
    "把这句话翻译成英文：今天天气很好",
    "列出三种水果，用逗号分隔",
    "What is the capital of France? Answer in one word.",
    "写一个 Python 函数计算阶乘",
    "总结一下：光速是多少？",
]


def request(base: str, model: str, prompt: str, ntok: int, topk: int) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": ntok,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": topk,
    }
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    ch = d["choices"][0]
    content = ch["message"]["content"] or ""
    lp = ch.get("logprobs") or {}
    positions = []
    for entry in lp.get("content") or []:
        alts = entry.get("top_logprobs") or []
        pairs = [[a["token"], round(float(a["logprob"]), 5)] for a in alts]
        if not pairs and entry.get("token") is not None:
            pairs = [[entry["token"], round(float(entry["logprob"]), 5)]]
        positions.append(pairs)
    return {"prompt": prompt, "text": content, "positions": positions}


def collect(base: str, model: str, out: str, ntok: int, topk: int) -> None:
    rows = []
    for i, p in enumerate(PROMPTS + QA8):
        r = request(base, model, p, ntok, topk)
        rows.append(r)
        print(f"[{i:02d}] {r['text'][:60]!r}", flush=True)
    json.dump({"model": model, "base": base, "rows": rows}, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"wrote {out} ({len(rows)} prompts)")


def _norm(pairs):
    m = {}
    for tok, lp in pairs:
        m[tok] = m.get(tok, 0.0) + math.exp(lp)
    z = sum(m.values())
    if z <= 0:
        return {}
    return {t: v / z for t, v in m.items()}


def _residual_floor(topk_mass: float) -> float:
    # Probability mass outside the reported top-k: treat it as spread uniformly
    # over the (unknown) remainder; for KL a conservative floor of 1e-6 per
    # unseen token keeps the estimate finite without inventing mass.
    return max(1e-6, 1.0 - topk_mass)


def compare(a_path: str, b_path: str) -> None:
    a = json.load(open(a_path))
    b = json.load(open(b_path))
    ra, rb = a["rows"], b["rows"]
    assert len(ra) == len(rb)
    exact = 0
    tot_tok = 0
    agree_tok = 0
    prefix_same = []
    min_len = []
    kls = []
    maxdiffs = []
    first_top1 = 0
    per_prompt = []
    for i, (x, y) in enumerate(zip(ra, rb)):
        if x["text"] == y["text"]:
            exact += 1
        # token-level prefix agreement using logprob token strings
        ta = [p[0][0] for p in x["positions"] if p]
        tb = [p[0][0] for p in y["positions"] if p]
        n = min(len(ta), len(tb))
        k = 0
        while k < n and ta[k] == tb[k]:
            k += 1
        prefix_same.append(k)
        min_len.append(max(1, n))
        tot_tok += n
        agree_tok += k
        # KL over shared top-k alphabet, only where both reported something
        kl_prompt = []
        md_prompt = 0.0
        for pa, pb_ in zip(x["positions"], y["positions"]):
            if not pa or not pb_:
                continue
            da, db = _norm(pa), _norm(pb_)
            if not da or not db:
                continue
            keys = set(da) | set(db)
            kl = 0.0
            pos_a = sum(da.values())
            floor_a = _residual_floor(pos_a) / max(1, len(keys) - len(da))
            for t in keys:
                p = da.get(t, floor_a)
                q = db.get(t, 1e-6)
                kl += p * math.log(p / q)
            kl_prompt.append(kl)
            la = {t: v for t, v in pa}
            lb = {t: v for t, v in pb_}
            for t in set(la) & set(lb):
                md_prompt = max(md_prompt, abs(la[t] - lb[t]))
        kls.append(sum(kl_prompt) / max(1, len(kl_prompt)))
        maxdiffs.append(md_prompt)
        if x["positions"] and y["positions"]:
            if x["positions"][0][0][0] == y["positions"][0][0][0]:
                first_top1 += 1
        per_prompt.append((i, x["text"] == y["text"], k / max(1, n), kls[-1], md_prompt))

    n = len(ra)
    print(f"prompts: {n}")
    print(f"exact text match      : {exact}/{n} = {exact / n:.1%}")
    print(f"token agreement       : {agree_tok}/{tot_tok} = {agree_tok / tot_tok:.1%}")
    print(f"mean common prefix    : {sum(prefix_same) / sum(min_len) * 100:.1f}% of min length")
    print(f"first-token top-1     : {first_top1}/{n} = {first_top1 / n:.1%}")
    kls_sorted = sorted(kls)
    print(f"KL(bf16||quant) nats  : median {kls_sorted[n // 2]:.5f}  p90 {kls_sorted[int(n * 0.9)]:.5f}  max {kls_sorted[-1]:.5f}")
    md = sorted(maxdiffs)
    print(f"max |dlogprob|        : median {md[n // 2]:.4f}  p90 {md[int(n * 0.9)]:.4f}  max {md[-1]:.4f}")
    print("\nper-prompt:")
    for i, same, agree, kl, mdv in per_prompt:
        print(f"  [{i:02d}] same={str(same):5s} tok_agree={agree:5.1%} kl={kl:.5f} maxd={mdv:.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        ntok = 96
        topk = 20
        collect(sys.argv[2], sys.argv[3], sys.argv[4], ntok, topk)
    elif sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
