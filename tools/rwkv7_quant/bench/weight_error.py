"""Offline weight-level error of the int8 per-channel quantization."""
import glob, json, torch
from safetensors import safe_open
src='/hikscale/models/XiaoKe/Xiaoke-5-3B-2611'
dst='/mnt/data/Codes/quant_out/xiaoke-3b-w8a8-ffn'
idx=json.load(open(dst+'/model.safetensors.index.json'))
names=[k for k in idx['weight_map'] if k.endswith(('.ffn.key.weight','.ffn.value.weight'))]
orig={}
for f in sorted(glob.glob(src+'/*.safetensors')):
    with safe_open(f, framework='pt') as sf:
        for k in sf.keys():
            if k in names: orig[k]=sf.get_tensor(k)
with safe_open(dst+'/quant_model_weight.safetensors', framework='pt') as sf:
    rel=[]; rowrel=[]; clip=[]
    for k in names:
        q=sf.get_tensor(k).float(); sc=sf.get_tensor(k.replace('.weight','.weight_scale')).float()
        w=orig[k].float(); dq=q*sc
        rel.append(((dq-w).norm()/w.norm()).item())
        rowmax=w.abs().amax(1, keepdim=True).clamp_min(1e-12)
        rowrel.append(((dq-w).abs()/rowmax).max().item())
        clip.append((q.abs()>=127).float().mean().item())
print(f"tensors: {len(rel)}  (FFN key/value, all 32 layers)")
print(f"relative Frobenius error : mean {sum(rel)/len(rel):.3e}  max {max(rel):.3e}")
print(f"max row-normalised error : mean {sum(rowrel)/len(rowrel):.4f}  max {max(rowrel):.4f}  (bound 1/254 = 0.0039+rounding)")
print(f"fraction of weights at +-127: {sum(clip)/len(clip):.5f}")
