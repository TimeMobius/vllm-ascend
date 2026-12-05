"""Batched scan for equal-length varlen prefill: [T,N,...] layout, no masking."""
import torch


def batched_varlen_scan4(r, w, k, v, kk, a, cu_seqlens, initial_state=None):
    N = len(cu_seqlens) - 1
    H, K = r.shape[1], r.shape[2]
    V = v.shape[2]
    lens = [int(cu_seqlens[i + 1] - cu_seqlens[i]) for i in range(N)]
    tmax = max(lens)
    assert min(lens) == tmax and tmax > 0, "equal non-zero lengths only"
    dev = r.device

    def pad_T(x):
        out = torch.empty((tmax, N) + tuple(x.shape[1:]), device=dev, dtype=torch.float32)
        for i in range(N):
            s = int(cu_seqlens[i])
            out[:, i] = x[s:s + tmax]
        return out

    rp, wp, kp, vp, kkp, ap = (pad_T(t) for t in (r, w, k, v, kk, a))
    state = (torch.zeros((N, H, K, V), device=dev, dtype=torch.float32)
             if initial_state is None else initial_state.to(torch.float32))
    outs = torch.empty((tmax, N, H, V), device=dev, dtype=torch.float32)
    for t in range(tmax):
        kk_t, k_t, v_t, a_t, r_t, w_t = kkp[t], kp[t], vp[t], ap[t], rp[t], wp[t]
        sa = (state * (-kk_t).unsqueeze(-1)).sum(dim=-2)
        state = (torch.exp(w_t).unsqueeze(-1) * state
                 + (kk_t * a_t).unsqueeze(-1) * sa.unsqueeze(-2)
                 + k_t.unsqueeze(-1) * v_t.unsqueeze(-2))
        outs[t] = (state * r_t.unsqueeze(-1)).sum(dim=-2)
    return outs.transpose(0, 1).reshape(tmax * N, H, V), state
