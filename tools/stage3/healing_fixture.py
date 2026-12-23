"""Synthetic native, draft and packed stages for selftest."""
import json
from pathlib import Path
import struct
import tempfile
import shutil
import unittest
from types import SimpleNamespace

import healing as f6
from healing import torch, v, save_file, load_file, sha, Pack, HEAD, SHARED
from train_dspark_kd import selected

KEEP = [list(range(44)) for _ in range(3)]


def fixture(base):
    base.mkdir()
    c = dict(hidden_size=32,vocab_size=48,dspark_noise_token_id=47,dspark_target_layer_ids=[37,38,39],
             dspark_block_size=5,dspark_num_experts_per_tok=3,dspark_n_routed_experts=44,
             scoring_func='sqrtsoftplus',norm_topk_prob=True,routed_scaling_factor=1.5,swiglu_limit=10.,
             rms_norm_eps=1e-20,rope_theta=10000,sliding_window=8,hc_mult=4,hc_eps=1e-6,
             hc_sinkhorn_iters=4,qk_rope_head_dim=8,num_attention_heads=1,head_dim=32,o_groups=1,o_lora_rank=32)
    q = dict(weight_block_size=[32,32],scale_fmt='ue8m0',quant_method='fp8')
    (base/'config.json').write_text(json.dumps(dict(text_config=c,quantization_config=q)))
    w = {}
    def bf(k,x):
        w[k+'.weight'] = x.bfloat16()
    def fp(k,x):
        w[k+'.weight'],w[k+'.scale'] = v.requant(x)
    bf('embed',torch.randn(48,32))
    bf('head',torch.randn(48,32)*.18)
    bf('mtp.2.markov_head.embed',torch.randn(48,8)*.2)
    bf('mtp.2.markov_head.head',torch.randn(48,8)*.15)
    bf('mtp.2.confidence_head.proj',torch.randn(1,40)*.05)
    fp('mtp.0.main_proj',torch.randn(32,96)*.1)
    for k,j in selected(v.Policy()).items():
        if j=='D':
            bf(k[:-7],torch.ones(32))
    for i in range(3):
        p = f'mtp.{i}.'
        for sub in ('attn','ffn'):
            h = p+'hc_'+sub+'_'
            w[h+'fn'] = torch.randn(24,128)*.03
            w[h+'scale'] = torch.ones(3)
            w[h+'base'] = torch.cat((torch.full((4,),-1.),torch.zeros(4),torch.eye(4).flatten()*3))
        w[p+'attn.attn_sink'] = torch.zeros(1)
        for k in ('attn.wq_a','attn.wq_b','attn.wo_a','attn.wo_b','attn.wkv',
                  'ffn.shared_experts.w1','ffn.shared_experts.w2','ffn.shared_experts.w3'):
            fp(p+k,torch.randn(32,32)*.13)
        bf(p+'ffn.gate',torch.randn(44,32)*.12)
        w[p+'ffn.gate.bias'] = torch.zeros(44)
        for e in KEEP[i]:
            for j in (1,2,3):
                k = p+f'ffn.experts.{e}.w{j}'
                w[k+'.weight'] = torch.randint(-128,128,(32,16),dtype=torch.int8)
                w[k+'.scale'] = torch.full((32,1),121,dtype=torch.uint8).view(v.UE)
    save_file(w,base/'tiny.safetensors')
    (base/v.INDEX).write_text(json.dumps({'weight_map':{k:'tiny.safetensors' for k in w}}))



V, D, T = 320, 32, 12


def checkpoint(base):
    fixture(base)
    config = json.loads((base/'config.json').read_text())
    c = config['text_config']
    c.update(vocab_size=V, num_hidden_layers=40, num_key_value_heads=1, q_lora_rank=D,
             moe_intermediate_size=D, num_experts_per_tok=3, n_routed_experts=8, n_shared_experts=1,
             hidden_act='silu', compress_ratios=[0]*20+[1]*20, compress_rope_theta=160000,
             kv_source_layer_ids=[2,8,14,20], engram_layer_ids=[1,14], index_topk=512,
             candidate_topk_blocks=2048, candidate_block_size=8,
             rope_scaling=dict(original_max_position_embeddings=65536, factor=16, beta_slow=1, beta_fast=32))
    (base/'config.json').write_text(json.dumps(config))
    draft = load_file(base/'tiny.safetensors')
    for k in ('head.weight', 'embed.weight', 'mtp.2.markov_head.embed.weight', 'mtp.2.markov_head.head.weight'):
        x = draft[k].float()
        draft[k] = torch.cat((x, torch.randn(V-len(x), x.shape[1])*x.std())).bfloat16()
    # Deliberately overconfident Markov prior: stable verification branch
    # across updates while the student must unlearn the draft's bad bias.
    draft['mtp.2.markov_head.embed.weight'][:, 0] = 1.
    draft['mtp.2.markov_head.head.weight'][42, 0] = 9.
    save_file(draft, base/'tiny.safetensors')
    trunk = {'norm.weight': torch.ones(D).bfloat16(), 'layers.1.engram.weight': torch.ones(D).bfloat16()}
    for i in v.LAYERS:
        p = f'layers.{i}.'
        trunk[p+'ffn.experts.0.w1.weight'] = torch.randint(-127,127,(D,16),dtype=torch.int8)
        trunk[p+'ffn.experts.0.w1.scale'] = torch.full((D,1),127,dtype=torch.uint8).view(v.UE)
        trunk[p+'ffn.gate.bias'] = torch.randn(8)
        for name, shape in v.schema(SimpleNamespace(**c), i).items():
            x, k = torch.randn(shape), p+name
            if name.startswith('hc_') or name == 'attn.attn_sink':
                x *= .05
                if name.endswith('_base'):
                    x[4:8] -= 2
                    x[8:] += torch.eye(4).flatten()*4
                # Both legitimate 16-bit deltas and non-eligible native F32.
                trunk[k] = x if i % 2 else x.bfloat16()
            elif 'norm' in name:
                trunk[k] = torch.ones(shape).bfloat16()
            elif name.startswith(('attn.compressor', 'ffn.gate')):
                trunk[k] = (x*.08).bfloat16()
            else:
                trunk[k], trunk[k[:-6]+'scale'] = v.requant(x*.08)
    save_file(trunk, base/'trunk.safetensors')
    index = {**dict.fromkeys(trunk, 'trunk.safetensors'), **dict.fromkeys(draft, 'tiny.safetensors')}
    (base/v.INDEX).write_text(json.dumps(dict(weight_map=index)))


def packed(root, base, run):
    # Synthetic stand-in for an EXTERNAL no-FWHT pack and trusted receipt.
    root.mkdir()
    payload, entries = bytearray(), bytearray()
    with f6.view(base, sorted((run/'overlay').glob('*.safetensors')), run) as view:
        src = v.Source(view)
        for name in (HEAD, *SHARED, 'layers.23.attn.wo_b.weight', 'mtp.0.attn.wo_b.weight'):
            x = src.weight(name).float().reshape(-1,32)
            scale = x.abs().amax(1, True).div(7).half()
            q = x.div(scale).round().clamp(-7,7).byte() & 15
            raw = (q[:,0::2] | (q[:,1::2]<<4)).numpy().tobytes()+scale.numpy().tobytes()
            entries += struct.pack('<I', len(name))+name.encode()
            entries += struct.pack('<4Q4I', len(payload), len(raw), len(x), 32, 32, 1, 0, 2)
            payload += raw
    (root/'pack-0000.vjdata').write_bytes(payload)
    (root/'pack.idx').write_bytes(struct.pack('<8sIQQ', b'VJIDX001', 1, 6, len(payload))+entries)
    Pack(root).initialize()
    f6.publish(root/'pack_receipt.json', f6.receipt(root, sha(run/'draft.json')))


def save_sets(folder, parent, records):
    for split, r in zip(('train','heldout'), records):
        d = folder/split
        d.mkdir(parents=True)
        n = len(r['target_logits'])
        if 'prefix_ids' not in r:
            r['token_ids'] = torch.arange(n)+(80 if split == 'train' else 150)
        r['teacher_ids'] = r.get('prefix_ids',r.get('token_ids')).clone()
        r['assistant_mask'] = torch.ones(n, dtype=torch.bool)
        r['assistant_mask'][-1] = False
        r['target_logits'][-2] = 0.  # high entropy; top256 mass == .8
        save_file({k:x.contiguous() for k,x in r.items()}, d/'a.safetensors',
                  metadata={'parent_sha256':parent, 'task_id':split+'-problem'})


def concentrated(logits):
    # Narrow the distribution and remove the long tail, without changing its mode.
    t = logits.float()*1.35
    return t.scatter(1, t.topk(160, largest=False).indices, -12.)


def native_samples(base):
    model = v.Decoder(base, adapters=False)
    h = torch.randn(T,4,D)
    pre = torch.rand(T,4)
    ids = torch.randn(20,T,8).topk(3).indices
    experts = torch.randn(20,T,3,D)*.25
    with torch.no_grad(), f6.Projections():
        for _ in range(2):
            r = dict(hidden=h+.25*torch.randn_like(h), pre_mix=pre, ids=ids, experts=experts)
            yield dict(r, target_logits=concentrated(model(r)))


def draft_samples(base, run):
    # Synthetic L19 replay; actual healed L37-39 inputs, target seed and five
    # verifier rows after consuming [seed, draft1..4] (not draft self-labels).
    model = f6.ds.DSpark(base, KEEP, folded=True)
    with f6.view(base, [run/'native.safetensors'], run) as view, torch.no_grad(), f6.Projections():
        target = v.Decoder(view, adapters=False)
        captured = []
        for block in target.layers[-3:]:
            block.register_forward_pre_hook(lambda module, args: captured.append(args[0].mean(1)))
        for _ in range(2):
            n = 8
            states = torch.randn(n+5,4,D)
            pre = torch.rand(n+5,4)
            ids = torch.randn(20,n+5,8).topk(3).indices
            experts = torch.randn(20,n+5,3,D)*.25
            def replay(t):
                captured.clear()
                return target(dict(hidden=states[:t], pre_mix=pre[:t], ids=ids[:,:t], experts=experts[:,:t]))
            seed = replay(n)[-1].argmax()
            h = torch.stack(captured, 1)
            s, _ = model(h, seed.item())
            prefix = torch.cat((seed.view(1), s[:-1].argmax(1)))
            states[n:] = model.embed[prefix].float()[:,None]
            # Sharpen tiny-model verifier logits to simulate a high-mass teacher.
            yield dict(h_L37_39=h, seed_id=seed.clone(), prefix_ids=prefix, target_logits=replay(n+5)[n:]*12)
    f6.ds.DSpark.expert_weight.cache_clear()


def scale_samples(pack, shared):
    layers = {k:f6.w4.FrozenW4.from_pack(pack,k) for k in (HEAD,*SHARED)}
    with torch.no_grad():
        for _ in range(2):
            r = dict(hidden=torch.randn(T,D).half())
            if shared:
                r = dict(ffn_x=r['hidden'], routed=torch.randn(T,D).half()*.01,
                         residual=torch.randn(T,4,D)*.1, post=torch.ones(T,4), pre=torch.ones(T,4)*.25)
            s = f6.packed_logits(layers, r, torch.ones(D) if shared else None)
            yield dict(r, target_logits=concentrated(s))


class Healing(unittest.TestCase):
    def test_controls(self):
        with self.assertRaisesRegex(ValueError, 'forbidden GEMM'), f6.Audit():
            x = torch.ones(3,3,dtype=torch.bfloat16)
            x @ x  # rejected BEFORE executing aten.mm
        with self.assertRaisesRegex(ValueError, 'outside symmetric'):
            f6.w4.FrozenW4(bytes([8])*16, b'\x00\x00', 1,32)
        x = dict(kl=1., positions=1, logits_sha256='a')
        with self.assertRaisesRegex(ValueError, 'did not drop'):
            f6.gate(x,x,x)
        with self.assertRaisesRegex(ValueError, 'rebound'):
            f6.gate(x,dict(x,kl=.5),dict(x,kl=.5,logits_sha256='b'))
        s = torch.eye(5)
        self.assertEqual(f6.aligned(s, {'prefix_ids':torch.tensor([9,0,3,2,3])}).tolist(),
                         [True,True,False,False,False])
        with self.assertRaisesRegex(ValueError, 'branch diverged'):
            f6.evaluate([dict(prefix_ids=torch.tensor([9,0,3,2,3]), mask=torch.ones(5,dtype=torch.bool))],
                        lambda _: (s,torch.zeros(5)), draft=True)
        with tempfile.TemporaryDirectory(dir=f6.ROOT) as temp:
            cap = Path(temp)
            r = dict(target_logits=concentrated(torch.randn(T,V)), hidden=torch.randn(T,D))
            save_sets(cap,'origin',[r,r.copy()])
            with self.assertRaisesRegex(ValueError, 'leakage'):
                f6.captures(cap, 'scales', 'origin', V, {'heldout':['train-problem']})
            with self.assertRaisesRegex(ValueError, 'stale'):
                f6.captures(cap, 'scales', 'other', V, {})
            path = cap/'train/a.safetensors'
            bad = load_file(path)
            bad['teacher_ids'][0] += 1
            save_file(bad, path, metadata={'parent_sha256':'origin','task_id':'task'})
            with self.assertRaisesRegex(ValueError, 'misaligned'):
                f6.captures(cap, 'scales', 'origin', V, {})
            bad['teacher_ids'][0] -= 1
            bad['assistant_mask'].zero_()
            save_file(bad, path, metadata={'parent_sha256':'origin','task_id':'task'})
            with self.assertRaisesRegex(ValueError, 'empty high-mass'):
                f6.captures(cap, 'scales', 'origin', V, {})
