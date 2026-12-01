#!/usr/bin/env python3
"""Quality probe for the RWKV7 quantization work.

Four modes::

    # 1. greedy generation with top-k logprobs (the text samples)
    python eval_quality.py collect http://127.0.0.1:8420 xk-base base.json
    python eval_quality.py collect http://127.0.0.1:8422 xk-w8a8 w8a8.gen.json

    # 2. teacher-forced scoring of the *reference* continuations: both models
    #    see the exact same token sequence, so per-position logprobs are
    #    directly comparable (this is what the KL / dlogprob numbers use)
    python eval_quality.py score http://127.0.0.1:8420 xk-base base.json base.score.json
    python eval_quality.py score http://127.0.0.1:8422 xk-w8a8 base.json w8a8.score.json

    # 3. text agreement (greedy) and 4. teacher-forced logprob agreement
    python eval_quality.py textcompare base.json w8a8.gen.json
    python eval_quality.py scorecompare base.score.json w8a8.score.json

Why teacher-forced scoring: greedy generations diverge at the first near-tie
token, and after that the two models see different contexts, so comparing
their logprobs position-by-position in generation order is meaningless.
``score`` feeds the bf16 continuation back into both models through
``prompt_logprobs`` so every position is evaluated on identical context.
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


def _post(url: str, body: dict) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


def collect(base: str, model: str, out: str, ntok: int = 96, topk: int = 20) -> None:
    rows = []
    for i, p in enumerate(PROMPTS + QA8):
        body = {
            "model": model,
            "messages": [{"role": "user", "content": p}],
            "max_tokens": ntok,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": topk,
        }
        d = _post(base + "/v1/chat/completions", body)
        ch = d["choices"][0]
        content = ch["message"]["content"] or ""
        positions = []
        for entry in (ch.get("logprobs") or {}).get("content") or []:
            alts = entry.get("top_logprobs") or []
            pairs = [[a["token"], round(float(a["logprob"]), 5)] for a in alts]
            if not pairs and entry.get("token") is not None:
                pairs = [[entry["token"], round(float(entry["logprob"]), 5)]]
            positions.append(pairs)
        rows.append({"prompt": p, "text": content, "ntok": len(positions)})
        print(f"[{i:02d}] {content[:60]!r}", flush=True)
    json.dump({"model": model, "base": base, "rows": rows}, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"wrote {out} ({len(rows)} prompts)")


def _topk_dict(entry) -> dict[int, float]:
    """prompt_logprobs entry -> {token_id: logprob} (None entries -> {})."""
    if not entry:
        return {}
    out = {}
    for tok, info in entry.items():
        try:
            out[int(tok)] = float(info["logprob"])
        except (TypeError, KeyError, ValueError):
            continue
    return out


def score(base: str, model: str, ref: str, out: str, topk: int = 20) -> None:
    ref_rows = json.load(open(ref))["rows"]
    rows = []
    for i, r in enumerate(ref_rows):
        body = {
            "model": model,
            "prompt": r["prompt"] + r["text"],
            "max_tokens": 1,
            "temperature": 0.0,
            "prompt_logprobs": topk,
        }
        d = _post(base + "/v1/completions", body)
        ch = d["choices"][0]
        positions = [_topk_dict(e) for e in (ch.get("prompt_logprobs") or [])]
        ntok = r.get("ntok") or len(r.get("positions") or [])
        # the continuation occupies the last `ntok` scored positions
        cont = positions[-ntok:] if ntok else []
        rows.append({"prompt": r["prompt"], "text": r["text"], "ntok": ntok, "cont": cont})
        print(f"[{i:02d}] scored {len(positions)} positions ({len(cont)} continuation)", flush=True)
    json.dump({"model": model, "base": base, "rows": rows}, open(out, "w"), indent=1)
    print(f"wrote {out}")


def _norm(d: dict[int, float]) -> dict[int, float]:
    m: dict[int, float] = {}
    for t, lp in d.items():
        m[t] = m.get(t, 0.0) + math.exp(lp)
    z = sum(m.values())
    return {t: v / z for t, v in m.items()} if z > 0 else {}


def textcompare(ref_path: str, gen_path: str) -> None:
    a = json.load(open(ref_path))
    b = json.load(open(gen_path))
    ra, rb = a["rows"], b["rows"]
    n = len(ra)
    exact = 0
    same16 = 0
    first_div = []
    per = []
    for i, (x, y) in enumerate(zip(ra, rb)):
        sa, sb = x["text"], y["text"]
        eq = sa == sb
        exact += int(eq)
        k = 0
        while k < min(len(sa), len(sb)) and sa[k] == sb[k]:
            k += 1
        first_div.append(k)
        if k >= min(len(sa), len(sb), 48):
            same16 += 1
        per.append((i, eq, k))
    fd = sorted(first_div)
    print(f"reference: {a['model']}   candidate: {b['model']}   prompts: {n}")
    print(f"exact greedy text match : {exact}/{n} = {exact / n:.1%}")
    print(f"same first 48 chars     : {same16}/{n} = {same16 / n:.1%}")
    print(f"first divergent char    : median {fd[n // 2]}  p90 {fd[int(n * 0.9)]}  min {fd[0]}")
    print("per-prompt: " + " ".join(f"[{i:02d}]{'=' if eq else 'x'}{k}" for i, eq, k in per))


def scorecompare(ref_path: str, cand_path: str) -> None:
    a = json.load(open(ref_path))
    b = json.load(open(cand_path))
    ra, rb = a["rows"], b["rows"]
    n = len(ra)
    kl_all, maxd_all, top1_all, ntok_all, r1_all = [], [], [], [], []
    per = []
    for i, (x, y) in enumerate(zip(ra, rb)):
        kls, maxds, same, tot = [], 0.0, 0, 0
        rank1_acc = []
        for pa, pb in zip(x["cont"], y["cont"]):
            if not pa or not pb:
                continue
            da, db = _norm(pa), _norm(pb)
            if not da or not db:
                continue
            keys = set(da) | set(db)
            kl = 0.0
            for t in keys:
                p = da.get(t, 1e-9)
                q = db.get(t, 1e-9)
                kl += p * math.log(p / q)
            kls.append(kl)
            for t in set(pa) & set(pb):
                maxds = max(maxds, abs(pa[t] - pb[t]))
            ta = max(pa, key=lambda t: pa[t])  # bf16 top-1
            tb = max(pb, key=lambda t: pb[t])
            same += int(ta == tb)
            tot += 1
            rank1_acc.append(pa[ta])
        kl_all.append(sum(kls) / max(1, len(kls)))
        maxd_all.append(maxds)
        top1_all.append(same)
        ntok_all.append(tot)
        r1_all.append(sum(rank1_acc) / max(1, len(rank1_acc)))
        per.append((i, kl_all[-1], maxds, same, tot, r1_all[-1]))
    ks = sorted(kl_all)
    ds = sorted(maxd_all)
    print(f"reference: {a['model']}   candidate: {b['model']}   prompts: {n}")
    print(f"teacher-forced top-1 agreement : {sum(top1_all)}/{sum(ntok_all)} = {sum(top1_all) / max(1, sum(ntok_all)):.2%}")
    print(f"KL(bf16||quant) nats/position   : median {ks[n // 2]:.5f}  p90 {ks[int(n * 0.9)]:.5f}  max {ks[-1]:.5f}")
    print(f"max |dlogprob| per prompt       : median {ds[n // 2]:.4f}  p90 {ds[int(n * 0.9)]:.4f}  max {ds[-1]:.4f}")
    print(f"mean bf16 logprob of ref tokens : {sum(r1_all) / n:.4f}")
    print("\nper-prompt (prompt, kl, maxdlogp, top1, positions):")
    for i, kl, md, s, t, r1 in per:
        print(f"  [{i:02d}] kl={kl:9.5f} maxd={md:8.4f} top1={s:4d}/{t:<4d} meanlogp={r1:7.3f}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "collect":
        collect(sys.argv[2], sys.argv[3], sys.argv[4])
    elif mode == "score":
        score(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    elif mode == "textcompare":
        textcompare(sys.argv[2], sys.argv[3])
    elif mode == "scorecompare":
        scorecompare(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
