import torch
import triton as tr
import triton.language as tl
from e5m3 import _dot_k64, _tile_mass, _finish_mass, _attention, _softmax_exp, _attention_p512

@tr.jit
def probe(A,B,C,S,E):
    x=tl.arange(0,128)
    i=x[:,None]*128+x[None,:]
    a=tl.load(A+i)
    b=tl.load(B+i)
    tl.store(C+i,_dot_k64(a,b,128,128,128))
    tl.store(S+x,_finish_mass(_tile_mass(a,128),128))
    tl.store(E+i,_softmax_exp(-a.to(tl.float32),"bf16"))

def rn(x):return x.bfloat16().float()
torch.set_default_device('cuda')
torch.manual_seed(1101)
a=torch.rand(128,128).bfloat16()
b=(torch.randint(-80,80,(128,128))/16).bfloat16()
c=torch.empty(128,128)
s=torch.empty(128)
e=torch.empty_like(c)
kernel=probe[(1,)](a,b,c,s,e,num_warps=8)
assert 'ex2.approx.ftz.bf16' in kernel.asm['ptx']
exp=rn(torch.exp2(rn(-a.float()*1.4426950408889634)))
assert (e-exp).abs().max()<=1/256
ref=rn(rn(a[:,:64].float()@b[:64].float()) + a[:,64:].float()@b[64:].float())
assert torch.equal(c,ref), (c-ref).abs().max()
diff=(c!=rn(a.float()@b.float())).sum().item()
assert diff>0
def tile(p):
    t=torch.zeros(128,4)
    for v in p.reshape(128,4,4,8).transpose(1,2).reshape(128,4,32).unbind(-1):
        t=rn(t+v.float())
    return t
def finish(t):return rn(rn(t[:,0]+t[:,1])+rn(t[:,2]+t[:,3]))
assert torch.equal(s,finish(tile(a)))
assert not torch.equal(s,rn(a.float().sum(-1)))
print('PASS exp PTX, serial BF16 sum, K64 exact, differences vs final-only rounding:',diff)
# Flat logits give a reconstructed P of 1 for valid keys, 0 for padding.
for n in (79,2048,2049,4217):
    pad=(n+127)//128*128
    q=torch.zeros_like(a)
    k=torch.zeros(pad,128,dtype=torch.bfloat16)
    v=(torch.randint(-80,80,(128,pad))/16).bfloat16()
    out=torch.empty_like(a)
    means=torch.zeros(128)
    _attention[(1,1)](q,k,v,None,out,means,128,n,128,pad,128,128,128,16,False,False,False,'bf16',False,num_warps=8,num_stages=2)
    total=group=torch.zeros(128,4)
    acc=torch.zeros_like(c)
    for j,i in enumerate(reversed(range(0,n,128)),1):
        p=(torch.arange(128)+i<n).float().repeat(128,1)
        group=rn(group+tile(p))
        if j%16==0:
            total=rn(total+group)
            group=torch.zeros_like(total)
        w=v[:,i:i+128].float().T
        acc+=rn(rn(p[:,:64]@w[:64])+p[:,64:]@w[64:])
    expected=rn(acc/finish(rn(total+group))[:,None])
    assert torch.equal(out.float(),expected),(n,(out.float()-expected).abs().max())
    print('PASS exact flat attention',n)

# Window 0 has logits -5 then -10, window 1 has logits 0. With a 512-key
# dynamic scale only the -5 tile survives in window 0. Fixed max 1 would
# zero both channels, while a per-128 maximum would preserve the -10 tile.
for length in (513, 1024):
    pad = tr.cdiv(length, 128) * 128
    query = torch.zeros((128, 128), dtype=torch.bfloat16)
    key = torch.zeros((pad, 128), dtype=torch.bfloat16)
    value = torch.zeros((128, pad), dtype=torch.bfloat16)
    value[0, :128] = 1
    value[1, 128:512] = 1
    value[2, :length] = 1
    value[:, length:] = 32
    delta = torch.zeros(pad, dtype=torch.bfloat16)
    delta[:128] = -5 * 128**0.5
    delta[128:512] = -10 * 128**0.5
    result = torch.empty_like(query)
    _attention_p512[(4, 1)](
        query, key, value, delta, result, torch.zeros(128),
        128, length, 128, pad, 128, 32, 128, 16, True, True, True, "bf16", True,
        num_warps=4, num_stages=1,
    )
    assert torch.isfinite(result).all()
    assert (result[:, 0] > 0).all() and (result[:, 1] == 0).all()
    assert (result[:, 2].float() - 1).abs().max() < 0.02
    assert (result[:, 3:] == 0).all()
    print("PASS dynamic P512 and tail mask", length)
