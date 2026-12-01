"""grouped GEMM (3 groups) vs 3 separate GEMMs, bf16 and int8."""
import statistics, torch, torch_npu
torch.npu.set_device(0)
NZ=29; D=2560; M=128
def bench(fn, inner=20, iters=5):
    for _ in range(5): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(iters):
        st=torch.npu.Event(enable_timing=True); en=torch.npu.Event(enable_timing=True)
        st.record()
        for _ in range(inner): fn()
        en.record(); torch.npu.synchronize(); ts.append(st.elapsed_time(en)/inner)
    return statistics.median(ts)
x=[torch.randn(M,D,dtype=torch.bfloat16).npu() for _ in range(3)]
w=[torch_npu.npu_format_cast(torch.randn(D,D,dtype=torch.bfloat16).npu().t().contiguous(), NZ) for _ in range(3)]
xcat=torch.cat(x,0)
gl=torch.tensor([M,M,M],dtype=torch.int64).npu()
def three(): return [torch.matmul(x[i], w[i]) for i in range(3)]
def grouped(): return torch_npu.npu_grouped_matmul(x=[xcat], weight=w, group_list=gl, group_type=0, split_item=2, output_dtype=torch.bfloat16)
t3=bench(three); 
try:
    tg=bench(grouped); print(f"bf16: 3 separate {t3*1000:6.1f}us  grouped {tg*1000:6.1f}us  ratio {t3/tg:.2f}x")
except Exception as e:
    print('grouped failed:', repr(e)[:200])
# int8
def make_w8(N,K):
    ww=(torch.randn(N,K)*0.02).to(torch.bfloat16); am=ww.float().abs().amax(1); s=(am/127).to(torch.bfloat16)
    am=ww.float().abs().amax(1); s=(am/127).to(torch.bfloat16).float()
    q=(ww.float()/s[:,None]).round().clamp(-127,127).to(torch.int8); return q, s
q=[]; s=[]
for _ in range(3):
    qq,ss=make_w8(D,D); q.append(torch_npu.npu_format_cast(qq.npu().t().contiguous(),NZ)); s.append(ss.npu())
def three8():
    qx, xsc = torch_npu.npu_dynamic_quant(x[0], dst_type=torch.int8)
    return [torch_npu.npu_quant_matmul(qx, q[0], s[0], pertoken_scale=xsc, output_dtype=torch.bfloat16)]
qx, xsc = torch_npu.npu_dynamic_quant(xcat, dst_type=torch.int8)
def grouped8():
    return torch_npu.npu_grouped_matmul(x=[qx], weight=q, scale=s, per_token_scale=[xsc], group_list=gl,
                                        group_type=0, split_item=2, output_dtype=torch.bfloat16)
try:
    tg8=bench(grouped8); print(f"int8 grouped: {tg8*1000:6.1f}us (single-launch, activation quant total)")
except Exception as e:
    print('int8 grouped failed:', repr(e)[:300])
