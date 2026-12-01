"""Decompose the RWKV7 recurrent+epilogue kernel cost: copy / update / full."""
import statistics, torch, torch_npu
from vllm.triton_utils import tl, triton
torch.npu.set_device(0)

B, H, D, V = 128, 40, 64, 64
S = 160
cache = torch.randn(S, H, D, V, dtype=torch.float32).npu()
slot_ids = torch.arange(B, dtype=torch.long).npu()
w = torch.randn(B, H, D).npu(); kk = torch.randn(B, H, D).npu(); a = torch.randn(B, H, D).npu()
k = torch.randn(B, H, D).npu(); v = torch.randn(B, H, V).npu(); r = torch.randn(B, H, D).npu()
g = torch.randn(B, H * V, dtype=torch.bfloat16).npu()
nw = torch.randn(H * V).npu(); nb = torch.randn(H * V).npu(); rk = torch.randn(H, D).npu()
out = torch.empty(B, H * V, dtype=torch.bfloat16, device='npu')

@triton.jit
def k_copy(cache_ptr, slot_ptr, B, SLOT_STRIDE, H: tl.constexpr, D: tl.constexpr, V: tl.constexpr):
    b = tl.program_id(0); h = tl.program_id(1)
    slot = tl.load(slot_ptr + b).to(tl.int64)
    d = tl.arange(0, D)[:, None]; vv = tl.arange(0, V)
    base = cache_ptr + slot * SLOT_STRIDE + h * D * V
    st = tl.load(base + d * V + vv)
    tl.store(base + d * V + vv, st)

@triton.jit
def k_update(cache_ptr, slot_ptr, w_ptr, kk_ptr, a_ptr, k_ptr, v_ptr,
             B, SLOT_STRIDE, H: tl.constexpr, D: tl.constexpr, V: tl.constexpr):
    b = tl.program_id(0); h = tl.program_id(1)
    slot = tl.load(slot_ptr + b).to(tl.int64)
    d = tl.arange(0, D)[:, None]; vv = tl.arange(0, V)
    base = cache_ptr + slot * SLOT_STRIDE + h * D * V
    st = tl.load(base + d * V + vv).to(tl.float32)
    sb = (b * H + h) * D
    kk_ = tl.load(kk_ptr + sb + tl.arange(0, D)).to(tl.float32)
    w_ = tl.exp(tl.load(w_ptr + sb + tl.arange(0, D)).to(tl.float32))
    a_ = tl.load(a_ptr + sb + tl.arange(0, D)).to(tl.float32)
    k_ = tl.load(k_ptr + sb + tl.arange(0, D)).to(tl.float32)
    val = tl.load(v_ptr + (b * H + h) * V + vv).to(tl.float32)
    sa = tl.sum(st * (-kk_[:, None]), axis=0)
    ns = w_[:, None] * st + (kk_ * a_)[:, None] * sa[None, :] + k_[:, None] * val[None, :]
    tl.store(base + d * V + vv, ns)

@triton.jit
def k_copy_b2(cache_ptr, slot_ptr, B, SLOT_STRIDE, H: tl.constexpr, D: tl.constexpr, V: tl.constexpr):
    b0 = tl.program_id(0) * 2; h = tl.program_id(1)
    d = tl.arange(0, D)[:, None]; vv = tl.arange(0, V)
    for i in tl.static_range(2):
        slot = tl.load(slot_ptr + b0 + i).to(tl.int64)
        base = cache_ptr + slot * SLOT_STRIDE + h * D * V
        st = tl.load(base + d * V + vv)
        tl.store(base + d * V + vv, st)

@triton.jit
def k_update_b2(cache_ptr, slot_ptr, w_ptr, kk_ptr, a_ptr, k_ptr, v_ptr,
                B, SLOT_STRIDE, H: tl.constexpr, D: tl.constexpr, V: tl.constexpr):
    b0 = tl.program_id(0) * 2; h = tl.program_id(1)
    d = tl.arange(0, D)[:, None]; vv = tl.arange(0, V); dd = tl.arange(0, D)
    for i in tl.static_range(2):
        b = b0 + i
        slot = tl.load(slot_ptr + b).to(tl.int64)
        base = cache_ptr + slot * SLOT_STRIDE + h * D * V
        st = tl.load(base + d * V + vv).to(tl.float32)
        sb = (b * H + h) * D
        kk_ = tl.load(kk_ptr + sb + dd).to(tl.float32)
        w_ = tl.exp(tl.load(w_ptr + sb + dd).to(tl.float32))
        a_ = tl.load(a_ptr + sb + dd).to(tl.float32)
        k_ = tl.load(k_ptr + sb + dd).to(tl.float32)
        val = tl.load(v_ptr + (b * H + h) * V + vv).to(tl.float32)
        sa = tl.sum(st * (-kk_[:, None]), axis=0)
        ns = w_[:, None] * st + (kk_ * a_)[:, None] * sa[None, :] + k_[:, None] * val[None, :]
        tl.store(base + d * V + vv, ns)

def bench(fn, inner=20, iters=5):
    for _ in range(5): fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(iters):
        st = torch.npu.Event(enable_timing=True); en = torch.npu.Event(enable_timing=True)
        st.record()
        for _ in range(inner): fn()
        en.record(); torch.npu.synchronize()
        ts.append(st.elapsed_time(en) / inner)
    return statistics.median(ts)

stride = cache.stride(0)
variants = {
 'copy            (B,H) w8': (lambda: k_copy[(B,H)](cache, slot_ids, B, stride, H=H, D=D, V=V, num_warps=8)),
 'update          (B,H) w8': (lambda: k_update[(B,H)](cache, slot_ids, w, kk, a, k, v, B, stride, H=H, D=D, V=V, num_warps=8)),
 'update          (B,H) w4': (lambda: k_update[(B,H)](cache, slot_ids, w, kk, a, k, v, B, stride, H=H, D=D, V=V, num_warps=4)),
 'copy          (B/2,H) w8': (lambda: k_copy_b2[(B//2,H)](cache, slot_ids, B, stride, H=H, D=D, V=V, num_warps=8)),
 'update        (B/2,H) w8': (lambda: k_update_b2[(B//2,H)](cache, slot_ids, w, kk, a, k, v, B, stride, H=H, D=D, V=V, num_warps=8)),
 'update        (B/2,H) w4': (lambda: k_update_b2[(B//2,H)](cache, slot_ids, w, kk, a, k, v, B, stride, H=H, D=D, V=V, num_warps=4)),
}
for name, fn in variants.items():
    t = bench(fn)
    print(f"{name}: {t*1000:7.1f} us/layer  -> {t*32:5.2f} ms/step")
