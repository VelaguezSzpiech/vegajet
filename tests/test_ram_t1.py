# SPDX-License-Identifier: AGPL-3.0-only
import torch
import ram_t1 as t


torch.manual_seed(100)
z = torch.tensor([.25,.75,1.25,1.75,2.5,3.5,5.,6.])
gold = torch.tensor([0.,1.,1.,2.,2.,4.,4.,6.])
assert torch.equal(t.compressed(torch.cat((z,-z))),torch.cat((gold,-gold)))
a = t.angles(9,True)
x = torch.randn(9,64,512)
torch.testing.assert_close(t.rotate(t.rotate(x,a),-a),x)
assert torch.equal(t.window(t.window(x)),t.window(x))


class Fake:
    def read(self,name,first=0,count=None):
        part = name.split('.')[2]
        if 'norm' in part:
            return torch.ones({'attn_kv_a_norm':512,'attn_q_a_norm':1280,'attn_compressor_norm':512}.get(part,5120))
        if part.startswith('hc_'):
            return torch.zeros({'base':(24,),'scale':(3,),'fn':(24,20480)}[part.split('_')[-1]])
        if part=='attn_sinks':
            return torch.zeros(64)
        if part=='exp_probs_b':
            return torch.arange(384).neg().float()
        if part.startswith('ffn_') and part!='ffn_gate_inp':
            down = 'down' in part
            rows,cols = (5120,2304) if down else (2304,5120)
            if 'exps' in part:
                assert count==rows and first%rows==0 and first//rows<6
            return torch.tensor(0.1/cols).expand(rows,cols)
        if part=='attn_output_a':
            return torch.zeros(8,1024,4096)
        rows,cols = {'attn_q_a':(1280,5120),'attn_q_b':(32768,1280),'attn_kv':(512,5120),
                     'attn_output_b':(5120,8192),'ffn_gate_inp':(384,5120),
                     'attn_compressor_gate':(512,5120),'attn_compressor_kv':(512,5120)}[part]
        return torch.zeros(rows,cols)


state = t.block(Fake(),2,torch.ones(8,4,5120),torch.eye(4)[0].expand(8,4),None,None)
assert state['latent'].shape==(4,512) and state['h'].shape==(8,4,5120)
assert state['ids'][0].tolist()==list(range(6))
torch.testing.assert_close(state['p'],torch.full((8,6),.25))
val = .1*.1*torch.nn.functional.silu(torch.tensor(.1))*2.5
torch.testing.assert_close(state['y'],val.expand_as(state['y']))
print('PASS CPU causal short layer, grouped projection, FP4 midpoint ties, RoPE, route and FFN weights')
