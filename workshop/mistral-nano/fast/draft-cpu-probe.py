from fast_drafts import *
torch.set_num_threads(6)
torch.manual_seed(130)
seq=torch.randint(1000,1500,(280,))
taps=torch.randn(6,279,D)*.1
inputs=np.array([[6,7,8],[7,1,1],[9,0,0],[0,0,0]])
assert lengths(inputs,np.array([0,6,7,8,2])).tolist()==[3,1,0,0]
x=torch.randn(5,16,D); z=torch.zeros(5,16,2,192)
k=torch.stack((torch.ones(D),torch.zeros(D)))
assert torch.equal(convolve(x,z,k),x)
assert torch.equal(convolve(x,z,k.flip(0)),F.pad(x[:,:-1],(0,0,1,0)))
v=torch.randn(4,2,128)
assert torch.allclose(rope(v,torch.arange(4)).norm(dim=-1),v.norm(dim=-1))
u=np.zeros((15,32));u[:,0]=100.
t=np.arange(15*32).reshape(15,32)
a=tree_hits(u,t,np.zeros((15,32,32)),0,t[:,0])
assert a==list(range(2,17))
print("PASS chain, tree, conv, RoPE",flush=True)
class Light:
    def __init__(self):
        self.model=GgufCheckpoint(str(next(Path(MODEL).glob('*.gguf'))))
        self.model.check()
    embed=Target.embed
    def project(self,h,k=1):
        assert torch.isfinite(h).all()
        print('head',h.shape,h.square().mean().sqrt().item(),flush=True)
        return torch.zeros(*h.shape[:-1],k),torch.arange(k).expand(*h.shape[:-1],k)
with torch.inference_mode():
    target=Light()
    e=Eagle(target)
    sel=np.array([0,1,3,7])
    h=torch.randn(4,D)
    res,attn,k,v=e.front(h,seq[:4])
    ff=e.moe(h,h)
    assert ff.isfinite().all() and k.shape==v.shape==(4,256)
    print("PASS EAGLE full front+experts",flush=True)
    e.moe=lambda x,y:torch.zeros_like(x)
    seq[:]=0
    assert (lengths(e.predict(seq,taps),seq[-256:].numpy())[:249]==7).all()
    print("PASS EAGLE indexing (forced identical labels)",flush=True)
    d=DFlash(target)
    chain,tree=d.predict(seq,taps)
    assert np.asarray(chain).shape==(255,15) and len(tree)==255
    print("PASS DFlash real layers, synthetic candidate IDs",flush=True)
