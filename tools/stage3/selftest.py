"""CPU-only integration using synthetic checkpoints and captures."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import healing as h
import kd
import stage3b as run
import capture as cap
from healing import torch, sha, Pack, HEAD

import healing_fixture as fx
import tiny_fixture as tiny


def sparse_sets(root, parent, samples, stage):
    fx.save_sets(root,parent,samples)
    for path in root.glob('*/*.safetensors'):
        r = h.load_file(path)
        r.update(kd.sparse(r['target_logits']))
        h.save_file(r,path,metadata=dict(task_id=path.parent.name,parent_sha256=parent))
    return h.captures(root,stage,parent,fx.V,{})[0]


def tiny_pack(root, base):
    # Synthetic VJIDX001 with a nonidentity gate permutation, planar g64 Q3 and W4 head.
    root.mkdir()
    payload = bytearray()
    entries = []
    def add(k, shape, buf, group=0, fmt=0xffffffff):
        rows,cols = shape[0],shape[1] if len(shape)>1 else 1
        entries.append(struct.pack('<I',len(k))+k.encode()+struct.pack('<4Q4I',len(payload),len(buf),rows,cols,
                                                                     group,fmt,0,2 if group else 0))
        payload.extend(buf)
    order = [4,2,1,3,0,6,5]
    for name in sorted(base.glob('*.safetensors')):
        for k,t in h.load_file(name).items():
            if '.experts.' in k or '.engram.embed.' in k:
                continue
            if '.ffn.gate.' in k:
                t = t[order]
            if k==HEAD:
                add(k,t.shape,bytes([0x11])*(t.numel()//2)+torch.full((t.numel()//32,),.1,dtype=torch.half).numpy().tobytes(),32,1)
            else:
                add(k,t.shape,t.view(torch.uint8).numpy().tobytes())
    for i in range(2):
        for e in range(len(order)):
            for j in (1,2,3):
                raw = bytes([0x55])*(64*24)+bytes(16)+struct.pack('<ee',.001,2.)*64
                add(f'layers.{i}.ffn.experts.{e}.w{j}.weight',(64,64),raw,64,5)
    (root/'pack.idx').write_bytes(struct.pack('<8sIQQ',b'VJIDX001',1,len(entries),len(payload))+b''.join(entries))
    (root/'pack-0000.vjdata').write_bytes(payload)
    return Pack(root), [order,order]


class Test(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=h.ROOT)
        self.root = Path(self.tmp.name)
        torch.default_generator.manual_seed(41)
        kd.CHECKPOINT = None

    def tearDown(self):
        kd.CHECKPOINT = None
        self.tmp.cleanup()

    def test_sparse(self):
        t = torch.randn(33,320)*2
        r = kd.sparse(t)
        self.assertTrue(torch.equal(r['top_ids'][:,0],t.argmax(1)))
        self.assertTrue(torch.equal(kd.mask(r,320,h.w4),h.w4.teacher_mass_mask(t)))
        s = torch.randn_like(t,requires_grad=True)
        loss = kd.kl(s,r)
        def oracle(x):
            p = x.double().softmax(-1)
            a = p.gather(1,r['top_ids'])
            return torch.cat((a,1-a.sum(1,True)),1)
        pt, ps = oracle(t), oracle(s)
        ref = (pt*(pt.log()-ps.log())).sum(1)
        torch.testing.assert_close(loss,ref.float(),atol=2e-6,rtol=2e-6)
        torch.testing.assert_close(torch.autograd.grad(loss.sum(),s)[0],torch.autograd.grad(ref.sum(),s)[0],atol=2e-6,rtol=2e-5)
        self.assertEqual(kd.kl(t,r).abs().max().item(),0.)
        r['top_ids'][0,1] = r['top_ids'][0,0]
        with self.assertRaisesRegex(ValueError,'sparse'):
            kd.mask(r,320,h.w4)
        with self.assertRaisesRegex(ValueError,'forbidden GEMM'), h.Audit():
            x = torch.ones(3,3,dtype=torch.bfloat16)
            x @ x
        with self.assertRaisesRegex(ValueError,'lease'), patch.dict('os.environ',{'VJ_ALLOW_GPU':'0'}):
            try:
                kd.configure('cuda:0')
            finally:
                kd.configure('cpu')

    def test_capture(self):
        base = self.root/'base'
        tiny.fixture(base)
        data = h.load_file(base/'global.safetensors')
        data['norm.weight'] = torch.ones(64,dtype=torch.bfloat16)
        data[HEAD] = data['embed.weight'].clone()
        h.save_file(data,base/'global.safetensors')
        index = run.read(base/h.v.INDEX)
        index['weight_map'].update(dict.fromkeys(data,'global.safetensors'))
        (base/h.v.INDEX).write_text(json.dumps(index))
        pack, masks = tiny_pack(self.root/'pack',base)
        seqs = [torch.arange(10), torch.arange(20,25)]
        def teacher(key):
            return cap.stream(cap.p.Store(base,kd.DEVICE,True),seqs,self.root/'t',key,'cap1')
        def student():
            return cap.stream(cap.StudentStore(base,pack,masks,{},True),seqs,self.root/'s','a','cap3')
        audit = h.Audit()
        with audit, h.Projections():
            fresh = teacher('a')
            cached = teacher('a')
            for r,z in zip(fresh,cached):
                self.assertTrue(torch.equal(r['top_ids'],z['top_ids']))
                self.assertTrue(torch.equal(r['target_logits'],z['target_logits']))
            with self.assertRaisesRegex(ValueError,'stale'):
                teacher('b')
            store = cap.StudentStore(base,pack,masks,{},True)
            before = cap.p.initial(store,seqs)
            layer = cap.StudentLayer(store,0,cap.p.engram_hashes(base,store.c,seqs),False)
            replay = layer.replay(before,True)
            self.assertEqual(replay[0][1].shape,(10,6,64))
            self.assertTrue(set(replay[0][0].unique().tolist())<=set(masks[0]))
            self.assertTrue(torch.isfinite(replay[0][1]).all())
            st = student()
            self.assertEqual(st[0]['hidden'].shape,(10,64))
            self.assertTrue(torch.isfinite(st[0]['hidden']).all())
            self.assertTrue(torch.equal(st[0]['hidden'],student()[0]['hidden']))
            raw = cap.read_bytes(pack,'layers.0.ffn.experts.0.w1.weight')
            q = cap.q3(raw,(64,64),'cpu')
            # store_g64: low word 0x55 => 1 everywhere; high 0x55 sets even columns.
            # d is rounded to half BEFORE multiplying (q-m), not after.
            d = struct.unpack('<e',struct.pack('<e',.001))[0]
            self.assertEqual(q[0,:4].tolist(),torch.tensor([3*d,-d,3*d,-d],dtype=torch.half).tolist())
            raw[-257]=1
            with self.assertRaisesRegex(ValueError,'guard'):
                cap.q3(raw,(64,64),'cpu')
        self.assertGreater(audit.count['torch.float16'],0)

    def test_manifest(self):
        rows = [dict(split=s,task_id=s,token_ids=[0,j],assistant_mask=[False,True])
                for j,s in enumerate(('train','heldout'),1)]
        self.assertEqual(run.windows(rows,0,320),rows)
        rows[1]['task_id']='train'
        with self.assertRaisesRegex(ValueError,'leakage'):
            run.windows(rows,0,320)
        p = self.root/'marker.json'
        run.seal(p,dict(commit=1))
        with self.assertRaisesRegex(ValueError,'sealed'):
            run.seal(p,dict(commit=2))
        self.assertEqual(run.read(p),dict(commit=1))

    def test_heal(self):
        base, d = self.root/'base',self.root/'run'
        d.mkdir()
        fx.checkpoint(base)
        a = sparse_sets(self.root/'cap1','a',fx.native_samples(base),'native')
        audit = h.Audit()
        with audit, h.Projections():
            for i,(stage,sets) in enumerate([('native',a),('draft',None)]):
                if i:
                    sets = sparse_sets(self.root/'cap2','b',fx.draft_samples(base,d),'draft')
                t = time.monotonic()
                kd.CHECKPOINT = (self.root/(stage+'.pt'),stage)
                if not i:
                    store = kd.checkpoint
                    def interrupt(*args):
                        store(*args)
                        if args[0]==5:
                            raise InterruptedError()
                    with self.assertRaises(InterruptedError),patch.object(kd,'checkpoint',interrupt):
                        torch.default_generator.manual_seed(1214)
                        h.prepack(stage,base,d,d,sets,fx.KEEP,True)
                torch.default_generator.manual_seed(1214)
                state = h.prepack(stage,base,d,d,sets,fx.KEEP,True)
                self.assertEqual(state['metrics']['rebound'],0.)
                self.assertEqual(len(state['keys']) if i else len({k.split('.')[1] for k in state['keys']}),31 if i else 20)
                print(stage,round(time.monotonic()-t,3),state['metrics'])
                if i:
                    run.seal(d/'draft.json',state)
            (d/'overlay').mkdir()
            for stage in ('native','draft'):
                (d/'overlay'/(stage+'.safetensors')).write_bytes((d/(stage+'.safetensors')).read_bytes())
            parent = self.root/'preKD'
            fx.packed(parent,base,d)
            pack = Pack(parent)
            sets = sparse_sets(self.root/'cap3','c',fx.scale_samples(pack,False),'scales')
            kd.CHECKPOINT = (self.root/'scale.pt','scales')
            plane = d/'head.d'
            z = run.fit_head(pack,sets,plane)
            print('scales',z['metrics'])
            self.assertEqual(z['metrics']['rebound'],0.)
            out = d/'pack'
            run.install(pack,out,z,plane)
            after = Pack(out)
            self.assertEqual(after.read_rows(HEAD)[0],pack.read_rows(HEAD)[0])
            self.assertNotEqual(after.read_rows(HEAD)[1],pack.read_rows(HEAD)[1])
            with self.assertRaisesRegex(PermissionError,'refit would erase'):
                after.require_refit_allowed()
            with after.data.open('r+b') as f:
                f.write(bytes([f.read(1)[0]^1]))
            with self.assertRaisesRegex(ValueError,'protected plane'):
                after.verify()
            plane.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'trained scale hash'):
                run.install(pack,d/'corrupt',z,plane)
        print(run.audit_result(audit))
        self.assertNotIn('torch.bfloat16',audit.count)


if __name__=='__main__':
    print('CPU sandbox',torch.__version__,torch.version.hip)
    import fitq_fixture
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(fitq_fixture.Fitq)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(Test))
    suite.addTest(fx.Healing('test_controls'))
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        sys.exit(1)
    print('PASS --self-test (CPU fixtures only)')
