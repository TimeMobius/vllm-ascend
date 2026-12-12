#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Chunked RWKV-7 prefill scan (WY transform) for Ascend 310P.

Drop-in replacement for
``vllm_ascend.models.rwkv7_batched_prefill.batched_varlen_scan``:

    out, final_state = chunked_varlen_scan(r, w, k, v, kk, a, cu_seqlens, initial_state)

The production per-token scan costs one Python step per token (1700 steps for a
1700-token prompt).  This module replaces it with a chunked (matmul) scan whose
state recursion only runs once per ``chunk_size`` tokens.

Math for one chunk of ``n`` tokens (``S0`` = chunk-start state, ``L = cumsum(w)``
inside the chunk):

    A[i][j]  = (kk_i . (a_j*kk_j)) * exp(L_{i-1} - L_j)      j < i
    B[i][j]  = (kk_i . k_j)        * exp(L_{i-1} - L_j)      j < i
    U[i]     = (exp(L_{i-1}) * kk_i) . S0
    sa       = -solve(I + A, U + B V)
    o        = (exp(L) * r) . S0 + P sa + Q V
    S_next   = exp(L_n) S0 + (exp(L_n - L) * (a*kk))^T sa + (exp(L_n - L) * k)^T V

``w`` is per-channel, so the decay cannot be factored into one 64x64 matrix; each
row block of ``row_block`` tokens is recomputed against its own reference point
and every factor stays bounded by ``exp(row_block * max|w|)``.

The 64x64 unit-lower-triangular solve uses block forward substitution with the
nilpotent doubling identity ``(I+A)^-1 = (I-A)(I+A^2)(I+A^4)(I+A^8)`` for the
16x16 diagonal blocks -- no Python loop over chunk rows.

Every matmul goes through :func:`_mm`.  On 310P a float32 matmul quantises its
inputs to fp16 (measured ~3.5e-4 relative error), so the default path uses the
fp16 hi/lo 3-term split (``hi.hi + hi.lo + lo.hi``) which measures 1.2e-7.  With
``chunk_size=16`` both split operands stay inside the fp16 range.

Performance notes for 310P (measured):
  * every new op/shape pays a one-time TBE JIT compile (5-15 s); the first call
    of this function can therefore take minutes, later calls are fast;
  * the aclnn kernel cache also keys on the storage offset, so the inter-chunk
    loop must never slice a tensor (``x[c]``).  It uses ``index_select`` to
    produce fresh offset-0 buffers instead; slicing compiled one asstrided
    kernel per chunk index (~6 s each, 100+ kernels).
"""

from __future__ import annotations

import os

import torch

_HI_LO = os.environ.get("VLLM_ASCEND_RWKV7_CHUNKED_HI_LO", "1") == "1"
_DEFAULT_CHUNK = int(os.environ.get("VLLM_ASCEND_RWKV7_CHUNKED_CHUNK", "16"))


def set_hi_lo(enabled: bool) -> None:
    global _HI_LO
    _HI_LO = bool(enabled)


def _mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if not _HI_LO:
        return torch.matmul(a, b)
    a = a.float()
    b = b.float()
    ah = a.half().float()
    al = (a - ah).half().float()
    bh = b.half().float()
    bl = (b - bh).half().float()
    return torch.matmul(ah, bh) + (torch.matmul(ah, bl) + torch.matmul(al, bh))


def _inv_unit_lower16(a: torch.Tensor) -> torch.Tensor:
    """``(I + a)^-1`` for batched strictly-lower 16x16 ``a`` (nilpotent)."""
    size = a.shape[-1]
    eye = torch.eye(size, dtype=a.dtype, device=a.device)
    a2 = _mm(a, a)
    a4 = _mm(a2, a2)
    a8 = _mm(a4, a4)
    return _mm(_mm(_mm(eye - a, eye + a2), eye + a4), eye + a8)


def _solve_lower_blocks(m: torch.Tensor, rhs: torch.Tensor, block: int = 16) -> torch.Tensor:
    """Solve ``m x = rhs`` with batched unit-lower-triangular ``m``."""
    n = m.shape[-1]
    eye = torch.eye(block, dtype=m.dtype, device=m.device)
    x = torch.zeros_like(rhs)
    for i0 in range(0, n, block):
        i1 = min(i0 + block, n)
        r = rhs[..., i0:i1, :]
        for j0 in range(0, i0, block):
            r = r - _mm(m[..., i0:i1, j0:j0 + block], x[..., j0:j0 + block, :])
        x[..., i0:i1, :] = _mm(_inv_unit_lower16(m[..., i0:i1, i0:i1] - eye), r)
    return x


def _bounds(cu_seqlens) -> list[int]:
    if isinstance(cu_seqlens, torch.Tensor):
        return [int(v) for v in cu_seqlens.cpu().tolist()]
    return [int(v) for v in cu_seqlens]


def chunked_varlen_scan(
    r: torch.Tensor,
    w: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kk: torch.Tensor,
    a: torch.Tensor,
    cu_seqlens,
    initial_state: torch.Tensor | None = None,
    chunk_size: int | None = None,
    row_block: int = 16,
    solve_block: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked prefill scan; same contract as ``batched_varlen_scan``."""
    cu = _bounds(cu_seqlens)
    if chunk_size is None:
        chunk_size = _DEFAULT_CHUNK
    num_seq = len(cu) - 1
    total = cu[-1]
    num_heads, key_dim = r.shape[1], r.shape[2]
    value_dim = v.shape[2]
    dev = r.device
    lengths = [cu[i + 1] - cu[i] for i in range(num_seq)]
    num_chunks = [(length + chunk_size - 1) // chunk_size for length in lengths]
    nt = max(num_chunks) if num_chunks else 0
    n = chunk_size
    if nt == 0:
        state = torch.zeros((num_seq, num_heads, key_dim, value_dim), device=dev, dtype=torch.float32)
        if initial_state is not None:
            state = initial_state.float().clone()
        return torch.zeros((0, num_heads, value_dim), device=dev, dtype=torch.float32), state

    def _chunk_pad(x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((num_seq, nt, n) + tuple(x.shape[1:]), device=dev, dtype=torch.float32)
        for i, length in enumerate(lengths):
            if length:
                start = cu[i]
                out[i, :num_chunks[i]].view(-1, *x.shape[1:])[:length] = x[start:start + length].float()
        return out

    r_p = _chunk_pad(r)
    w_p = _chunk_pad(w)
    k_p = _chunk_pad(k)
    v_p = _chunk_pad(v)
    kk_p = _chunk_pad(kk)
    a_p = _chunk_pad(a)
    b_p = kk_p * a_p

    def _bh(x: torch.Tensor) -> torch.Tensor:
        return x.permute(0, 1, 3, 2, 4).reshape(num_seq * nt, num_heads, n, -1).contiguous()

    r_b, k_b, v_b, b_b, kk_b = (_bh(x) for x in (r_p, k_p, v_p, b_p, kk_p))
    decay = torch.cumsum(w_p, dim=2)
    decay_prev = decay - w_p
    l_b, lp_b = _bh(decay), _bh(decay_prev)

    idx = torch.arange(n, device=dev)
    strict = (idx[:, None] > idx[None, :]).to(torch.float32)
    le = (idx[:, None] >= idx[None, :]).to(torch.float32)

    mat_a = torch.zeros(num_seq * nt, num_heads, n, n, device=dev, dtype=torch.float32)
    mat_b = torch.zeros_like(mat_a)
    mat_p = torch.zeros_like(mat_a)
    mat_q = torch.zeros_like(mat_a)
    for p0 in range(0, n, row_block):
        p1 = min(p0 + row_block, n)
        ref = torch.zeros_like(lp_b[:, :, p0:p0 + 1]) if p0 == 0 else lp_b[:, :, p0 - 1:p0]
        ref_o = l_b[:, :, p0:p0 + 1]
        f_ai = kk_b[:, :, p0:p1] * torch.exp(lp_b[:, :, p0:p1] - ref)
        f_pi = r_b[:, :, p0:p1] * torch.exp(l_b[:, :, p0:p1] - ref_o)
        mask_lt = strict[p0:p1].reshape(1, 1, p1 - p0, n)
        mask_le = le[p0:p1].reshape(1, 1, p1 - p0, n)
        mat_a[:, :, p0:p1] = _mm(f_ai, (b_b * torch.exp(ref - l_b)).transpose(-1, -2)) * mask_lt
        mat_b[:, :, p0:p1] = _mm(f_ai, (k_b * torch.exp(ref - l_b)).transpose(-1, -2)) * mask_lt
        mat_p[:, :, p0:p1] = _mm(f_pi, (b_b * torch.exp(ref_o - l_b)).transpose(-1, -2)) * mask_le
        mat_q[:, :, p0:p1] = _mm(f_pi, (k_b * torch.exp(ref_o - l_b)).transpose(-1, -2)) * mask_le

    eye = torch.eye(n, device=dev, dtype=torch.float32)
    mat_m = eye + mat_a
    rhs = torch.cat([torch.exp(lp_b) * kk_b, -_mm(mat_b, v_b)], dim=-1)
    sol = _solve_lower_blocks(mat_m, rhs, solve_block)
    w_wy, u_wy = sol[..., :key_dim], sol[..., key_dim:]

    ln = torch.exp(l_b[:, :, -1, :])
    v_dec = torch.exp(l_b[:, :, -1:, :] - l_b)
    b_dec, k_dec = v_dec * b_b, v_dec * k_b

    def _chunk_major(x: torch.Tensor) -> torch.Tensor:
        return x.permute(1, 0, 2, 3, 4).contiguous()

    w5 = _chunk_major(w_wy.view(num_seq, nt, num_heads, n, key_dim))
    u5 = _chunk_major(u_wy.view(num_seq, nt, num_heads, n, value_dim))
    r5 = _chunk_major(r_b.view(num_seq, nt, num_heads, n, key_dim))
    v5 = _chunk_major(v_b.view(num_seq, nt, num_heads, n, value_dim))
    l5 = _chunk_major(l_b.view(num_seq, nt, num_heads, n, key_dim))
    ln5 = ln.view(num_seq, nt, num_heads, key_dim).permute(1, 0, 2, 3).contiguous()
    bdt5 = _chunk_major(b_dec.view(num_seq, nt, num_heads, n, key_dim)).transpose(-1, -2).contiguous()
    kdt5 = _chunk_major(k_dec.view(num_seq, nt, num_heads, n, key_dim)).transpose(-1, -2).contiguous()

    state = torch.zeros((num_seq, num_heads, key_dim, value_dim), device=dev, dtype=torch.float32)
    if initial_state is not None:
        state = initial_state.float().clone()
    cidx = torch.zeros(1, dtype=torch.long, device=dev)

    def _pick(x: torch.Tensor, c: int) -> torch.Tensor:
        cidx.fill_(c)
        return torch.index_select(x, 0, cidx).squeeze(0)

    sa_list = []
    oi_list = []
    for c in range(nt):
        w_c = _pick(w5, c)
        u_c = _pick(u5, c)
        r_c = _pick(r5, c)
        v_c = _pick(v5, c)
        l_c = _pick(l5, c)
        ln_c = _pick(ln5, c)
        bdt_c = _pick(bdt5, c)
        kdt_c = _pick(kdt5, c)
        sac = u_c - _mm(w_c, state)
        oi_list.append(_mm(torch.exp(l_c) * r_c, state))
        sa_list.append(sac)
        state = (ln_c.unsqueeze(-1) * state
                 + _mm(bdt_c, sac)
                 + _mm(kdt_c, v_c))
    sa = torch.stack(sa_list, dim=0).permute(1, 0, 2, 3, 4).reshape(num_seq * nt, num_heads, n, value_dim)
    o_inter = torch.stack(oi_list, dim=0).permute(1, 0, 2, 3, 4).reshape(num_seq * nt, num_heads, n, value_dim)

    out = o_inter + _mm(mat_p, sa) + _mm(mat_q, v_b)
    result = torch.zeros((total, num_heads, value_dim), device=dev, dtype=torch.float32)
    out_p = out.view(num_seq, nt, num_heads, n, value_dim).permute(0, 1, 3, 2, 4)
    for i, length in enumerate(lengths):
        if length:
            start = cu[i]
            result[start:start + length] = out_p[i].reshape(nt * n, num_heads, value_dim)[:length]
    return result, state
