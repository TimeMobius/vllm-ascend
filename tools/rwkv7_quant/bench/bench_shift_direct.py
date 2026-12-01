"""Fused shift-state prepare: gather + delta + cmix in one kernel vs the 3-kernel path."""
import statistics, torch, torch_npu
from vllm.triton_utils import tl, triton
torch.npu.set_device(0)
B, ROW = 128, 2560
S, LSTRIDE = 160, 168960   # per-layer strided view like the real mamba cache
buf = torch.randn(S, LSTRIDE, dtype=torch.bfloat16).npu()
view = buf[:, :ROW]
cache_a = view
cache_b = buf[:, ROW:2*ROW] if False else view
hidden = torch.randn(B, ROW, dtype=torch.bfloat16).npu()
xk = torch.randn(ROW, dtype=torch.bfloat16).npu()
slots = torch.arange(B, dtype=torch.long).npu()
has = torch.ones(B, dtype=torch.bool).npu()

@triton.jit
def shift_prepare(cache_a, cache_b, slot_ptr, has_ptr, hidden_ptr, xk_ptr, delta_ptr, mixed_ptr,
                  ROW: tl.constexpr, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    bi = tl.program_id(0); blk = tl.program_id(1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < ROW
    hi = tl.load(has_ptr + bi).to(tl.int1)
    slot = tl.load(slot_ptr + bi).to(tl.int64)
    valid = hi & (slot >= 0)
    base = slot * STRIDE
    h = tl.load(hidden_ptr + bi * ROW + offs, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(cache_a + base + offs, mask=valid & mask, other=0.0).to(tl.float32)
    b = tl.load(cache_b + base + offs, mask=valid & mask, other=0.0).to(tl.float32)
    dt = hidden_ptr.dtype.element_ty
    a = a.to(dt).to(tl.float32); b = b.to(dt).to(tl.float32)
    delta = (a - h).to(dt)
    xk = tl.load(xk_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    mixed = h + (b - h).to(dt).to(tl.float32) * xk
    tl.store(delta_ptr + bi * ROW + offs, delta, mask=mask)
    tl.store(mixed_ptr + bi * ROW + offs, mixed, mask=mask)

def bench(fn, inner=50, iters=5):
    for _ in range(10): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(iters):
        st=torch.npu.Event(enable_timing=True); en=torch.npu.Event(enable_timing=True)
        st.record()
        for _ in range(inner): fn()
        en.record(); torch.npu.synchronize(); ts.append(st.elapsed_time(en)/inner)
    return statistics.median(ts)

delta = torch.empty(B, ROW, dtype=torch.bfloat16).npu()
mixed = torch.empty(B, ROW, dtype=torch.bfloat16).npu()
def fused():
    shift_prepare[(B, triton.cdiv(ROW, 1024))](cache_a, cache_b, slots, has, hidden, xk, delta, mixed,
                                               ROW=ROW, STRIDE=cache_a.stride(0), BLOCK=1024, num_warps=4)

# reference path: gather (index_select) + delta + addcmul
def ref():
    ga = cache_a.index_select(0, slots)
    gb = cache_b.index_select(0, slots)
    d = ga.to(torch.bfloat16) - hidden
    m = hidden.addcmul(gb.to(torch.bfloat16) - hidden, xk)
    return d, m

d, m = ref()
fused()
print('delta match:', torch.equal(d, delta), ' mixed match:', torch.equal(m, mixed),
      ' max diff:', (d-delta).abs().max().item(), (m-mixed).abs().max().item())
t_f = bench(fused); t_r = bench(ref)
print(f"fused  : {t_f*1000:6.1f} us/layer -> {t_f*32:5.2f} ms/step")
print(f"ref(3) : {t_r*1000:6.1f} us/layer -> {t_r*32:5.2f} ms/step")
