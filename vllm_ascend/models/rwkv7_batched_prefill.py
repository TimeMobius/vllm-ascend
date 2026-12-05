"""Batched cross-sequence RWKV-7 recurrent scan for varlen prefill.

The per-token loop costs sum(T_i) Python steps for a varlen batch, which
serialises concurrent prefill. When the scheduled sequences are of comparable
length, left-align them into ``[T_max, N, H, D]`` and advance every sequence in
one step: the arithmetic per sequence is unchanged, only the loop count drops to
``T_max``.

Sequences shorter than ``T_max`` stop updating their state once they run out of
tokens; only those tail steps pay for the mask, so the fast path stays cheap
while tolerating a reasonable length spread.
"""

import torch


def batched_varlen_scan(r, w, k, v, kk, a, cu_seqlens, initial_state=None):
    """Run one batched scan.

    Args:
        r, w, k, v, kk, a: flattened ``[T_total, H, D]`` tensors, sequence-major.
        cu_seqlens: ``N + 1`` exclusive prefix sums over the sequence lengths.
        initial_state: optional ``[N, H, K, V]`` recurrent state.

    Returns:
        ``(output [T_total, H, V], final_state [N, H, K, V])`` in float32.
    """
    num_sequences = len(cu_seqlens) - 1
    num_heads, key_dim = r.shape[1], r.shape[2]
    value_dim = v.shape[2]
    lengths = [int(cu_seqlens[i + 1] - cu_seqlens[i]) for i in range(num_sequences)]
    max_len = max(lengths)
    if max_len == 0:
        raise ValueError("batched prefill scan requires at least one token")
    device = r.device

    def _pad(x):
        padded = torch.zeros(
            (max_len, num_sequences) + tuple(x.shape[1:]),
            device=device,
            dtype=torch.float32,
        )
        for i, length in enumerate(lengths):
            if length:
                start = int(cu_seqlens[i])
                padded[:length, i] = x[start : start + length]
        return padded

    r_p, w_p, k_p, v_p, kk_p, a_p = (_pad(t) for t in (r, w, k, v, kk, a))

    # Only sequences that end before max_len need gating, and only after their
    # last token, so the mask covers a tail slice rather than the whole batch.
    min_len = min(lengths)
    tail_mask = None
    if min_len < max_len:
        tail_mask = torch.zeros(
            (max_len - min_len, num_sequences, 1, 1, 1), device=device, dtype=torch.float32
        )
        for i, length in enumerate(lengths):
            tail_mask[length - min_len :, i] = 1.0

    state = (
        torch.zeros((num_sequences, num_heads, key_dim, value_dim), device=device, dtype=torch.float32)
        if initial_state is None
        else initial_state.to(torch.float32)
    )
    outputs = torch.empty((max_len, num_sequences, num_heads, value_dim), device=device, dtype=torch.float32)

    for t in range(max_len):
        kk_t, k_t, v_t, a_t, r_t, w_t = kk_p[t], k_p[t], v_p[t], a_p[t], r_p[t], w_p[t]
        sa = (state * (-kk_t).unsqueeze(-1)).sum(dim=-2)
        next_state = (
            torch.exp(w_t).unsqueeze(-1) * state
            + (kk_t * a_t).unsqueeze(-1) * sa.unsqueeze(-2)
            + k_t.unsqueeze(-1) * v_t.unsqueeze(-2)
        )
        if tail_mask is not None and t >= min_len:
            gate = tail_mask[t - min_len]
            state = next_state * (1.0 - gate) + state * gate
        else:
            state = next_state
        outputs[t] = (state * r_t.unsqueeze(-1)).sum(dim=-2)

    total = int(cu_seqlens[-1])
    out = torch.zeros((total, num_heads, value_dim), device=device, dtype=torch.float32)
    for i, length in enumerate(lengths):
        if length:
            start = int(cu_seqlens[i])
            out[start : start + length] = outputs[:length, i]
    return out, state
