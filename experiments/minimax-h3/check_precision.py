import torch
import triton as tr
import triton.language as tl
from e5m3 import _dot_k64, _tile_mass, _finish_mass, _attention, _softmax_exp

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
