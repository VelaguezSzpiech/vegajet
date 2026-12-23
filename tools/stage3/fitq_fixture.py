"""CPU only, synthetic tensors. No model data, HIP compiler or device access needed."""
from dataclasses import replace
import os
from pathlib import Path
import struct
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import healing as h
from healing import torch
import capture as cap
import stage3b as run
import fitq_t3 as ft


class Fitq(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=h.ROOT)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        torch.default_generator.manual_seed(6248)

    @unittest.skipUnless(os.getenv('VJ_FITQ_ORACLE'), 'optional CPU oracle: set VJ_FITQ_ORACLE')
    def test_cpp(self):
        repo = run.REPO
        for path, digest in [
            ('tools/fitq_t3.cpp','eaf8abdca3177693748bdac8d70bdc5a2818d249f1685d213da65182d7530880'),
            ('tools/fitq_t3.hpp','f6253add04cb8556879e9f80a5161a6d6192e78550275c5feaec32ec18b9a1e2'),
            ('core/vjpack_manifest.hpp','5dc5fe2854eddfb6bba6b32e8884e882fb48abc730e30ddce48362d22b7e6551')]:
            self.assertEqual(h.sha(repo/path),digest,'b267f3a oracle drift: '+path)
        exe = Path(os.environ['VJ_FITQ_ORACLE'])
        self.assertTrue(exe.is_absolute() and exe.is_file())
        total = 0
        for n,k,mode in [(128,128,'zero'),(256,384,'plain'),(384,256,'weighted'),
                         (2304,5120,'ring'),(5120,2304,'ring')]:
            out = subprocess.check_output([exe,str(n),str(k),mode])
            z = ft.size(n,k)
            self.assertEqual(len(out),z+n*k*4)
            image = torch.frombuffer(bytearray(out[:z]),dtype=torch.uint8)
            ref = torch.frombuffer(bytearray(out[z:]),dtype=torch.float32).reshape(n,k)
            got = ft.decode(image,(n,k))
            mismatch = (got.view(torch.int32)!=ref.view(torch.int32)).sum().item()
            self.assertEqual(mismatch,0)
            total += n*k
            print(f'C++ {mode} {n}x{k}: {mismatch}/{n*k} FP32 bit mismatches')
            if mode=='weighted':
                x = torch.randn(19,k).half()
                self.assertTrue(torch.equal((x @ got.half().T).argmax(1),(x @ ref.half().T).argmax(1)))
                image[95] ^= 128  # damage last word, including wraparound states
                self.assertFalse(torch.equal(ft.decode(image,(n,k)),ref))
                with self.assertRaisesRegex(ValueError,'byte image'):
                    ft.decode(image[:-1],(n,k))
                for bad in (0.,float('inf'),float('nan')):
                    image[-2:].view(torch.float16).fill_(bad)
                    with self.assertRaisesRegex(ValueError,'scale'):
                        ft.decode(image,(n,k))
        print('FP32 exact:',total,'weights; 19/19 projected IDs; corruption detected')

    @unittest.skipUnless(run.PINNED.is_file() and run.UNIFORM.is_file() and run.MTP.with_suffix('.json').is_file(),
                         'requires both recipe masks and MTP selection')
    def test_giga_contract(self):
        with patch.multiple(run,FMT='fitq_t3',MASK=run.PINNED,PACKER=run.RECIPES['fitq_t3'][2],RESUME_PACKER=None):
            masks = run.backbone()
            self.assertEqual(sum(map(len,masks)),6248)
            self.assertNotEqual(masks[0],sorted(masks[0]))
            self.assertEqual(list(map(len,run.keeps())),[44]*3)
            args = run.pack_args()
            self.assertEqual(args[args.index('--fmt')+1],'fitq_t3')
            self.assertEqual(args[args.index('--expert-keep-list')+1],run.PINNED)
            self.assertEqual(args[args.index('--overlay-dir')+1],run.RUN/'overlay')
            self.assertNotIn('--fitq-gpu',args)
            self.assertEqual(args[0],run.REPO/'build-fitq-gpu/vj_fp8_pack')
            run.seal(self.root/'input.json',{})
            def fake(*cmd):
                if '--out' in cmd:
                    for name in ('pack.json','pack-0000.vjdata'):
                        (dest/name).write_bytes(b'test')
            dest = self.root/'.repack'
            with patch.multiple(run,INPUT=self.root/'input.json',W=self.root), \
                    patch.object(run,'command',side_effect=fake) as call, \
                    patch.object(run,'verify_chain',return_value=({},'draft',{})), \
                    patch.object(run.shutil,'disk_usage',return_value=SimpleNamespace(free=1<<40)):
                run.convert(dest,args,'draft',True)
                self.assertEqual(call.call_args_list[0].args,(*args,'--plan-only'))
                self.assertEqual(call.call_args_list[1].args,(*args,'--out',dest,'--fitq-gpu'))
                self.assertTrue((dest/'converted.json').is_file())
        self.assertEqual(sum(map(len,run.backbone())),5440)

    @unittest.skipUnless(run.PINNED.is_file() and run.MTP.with_suffix('.json').is_file(), 'requires GIGA mask and MTP selection')
    def test_full_scope(self):
        # Exercise every production slot without allocating the 86+ GiB payload.
        with patch.multiple(run,FMT='fitq_t3',MASK=run.PINNED):
            masks = run.backbone()
        entries = {}
        entry = h.lineage.Entry
        for i, ids in enumerate(masks):
            prefix = f'layers.{i}.ffn.'
            for name,cols,width in [('bias',1,4),('weight',5120,2)]:
                entries[prefix+'gate.'+name] = entry(0,len(ids)*cols*width,len(ids),cols,0,0xffffffff,0,0)
            for e in range(len(ids)):
                for j,(n,k) in enumerate(((2304,5120),(5120,2304),(2304,5120)),1):
                    entries[prefix+f'experts.{e}.w{j}.weight'] = entry(0,n*k*3//8+2*n,n,k,0x10080,0x4651000c,0x3cab35f1,2)
        draft = run.keeps()
        for i, ids in enumerate(draft):
            for e in ids:
                for j in (1,2,3):
                    entries[f'mtp.{i}.ffn.experts.{e}.w{j}.weight'] = entry(0,128*128//64*28+16,128,128,64,5,0,3)
        run.check_banks(entries,masks,draft,'fitq_t3')
        self.assertEqual(len(entries),80+6248*3+44*3*3)
        key = 'layers.39.ffn.gate.weight'
        entries[key] = replace(entries[key],rows=136)
        with self.assertRaisesRegex(ValueError,'packed gate'):
            run.check_banks(entries,masks,draft,'fitq_t3')
        print('40L: 18,744 FITQ projections, 396 MTP projections, 80 gate slices; uniform-width substitution rejected')

    def emulate_repack(self, args, reference):
        # Optional CPU-only emulator: its init_gpu is a no-op, no HIP linkage.
        exe = run.REPO/'build-gpu/vj_fp8_pack.emu'
        self.assertEqual(h.sha(exe),'32251e50d2e7f57abb1abfd3508268d0dbb515685bd9b5b0bd78cfc436440d21')
        root = self.root
        dest = root/'.repack'
        pre = root/'preKD'
        args = [exe,*args[1:]]
        run.seal(root/'input.json',{'format':'fitq_t3'})
        def command(*cmd):
            cmd = list(map(str,cmd))
            if '--max-seconds' in cmd and '--resume' not in cmd:
                cmd[cmd.index('--max-seconds')+1] = '0.001'  # force one clean pause
            p = subprocess.run(cmd,capture_output=True,text=True,cwd=root)
            self.assertEqual(p.returncode,0,p.stderr+p.stdout[-1000:])
        with patch.multiple(run,FMT='fitq_t3',W=root,INPUT=root/'input.json',PRE=pre,RESUME_PACKER=str(exe),
                            command=command,pack_args=lambda:args,preflight=lambda:None,sidecars=lambda p:None,
                            verify_chain=lambda n:({},'draft',{})), \
                patch.object(run.shutil,'disk_usage',return_value=SimpleNamespace(free=1<<40)):
            with self.assertRaises(SystemExit) as pause:
                run.convert(dest,args,'draft',True)
            self.assertEqual(pause.exception.code,75)
            self.assertFalse((dest/'converted.json').exists())
            with self.assertRaisesRegex(ValueError,'checkpoint'):
                run.convert(dest,args,'changed',True)
            run.convert(dest,args,'draft',True)
            run.repack(finish=True)
            run.proof('draft',True)
            for f in ('pack.idx','pack.json','pack-0000.vjdata'):
                self.assertEqual(h.sha(pre/f),h.sha(reference/f),f)
        print('CPU emulation: --fitq-gpu pause/resume + finish, byte-identical data/manifest/index')

    @unittest.skipUnless((run.REPO/'build-gpu/vj_fp8_pack').is_file() and run.MTP.with_suffix('.json').is_file()
                         and run.MTP.with_suffix('.vjscore').is_file(), 'requires host packer and MTP selection')
    def test_overlay_pack(self):
        # Real CPU vj_fp8_pack against a small safetensors model, two different dense bank
        # widths and the actual 3x44 source-ID MTP list. No real weights or model directories.
        root = self.root
        masks = [[7,2,1,6,0,4], [3,0,6,5,4,7,2]]
        draft = run.keeps()
        base, native, draft_patch = {}, {}, {}
        def expert(prefix):
            for j in (1,2,3):
                key = prefix+f'.w{j}.'
                base[key+'weight'] = torch.randint(-128,128,(128,64),dtype=torch.int8)
                base[key+'scale'] = torch.full((128,4),120,dtype=torch.uint8).view(h.v.UE)
        for i in range(2):
            name = f'layers.{i}.ffn.'
            for e in range(8):
                expert(name+f'experts.{e}')
            base[name+'gate.weight'] = torch.zeros(8,128,dtype=torch.bfloat16)
            native[name+'gate.weight'] = torch.randn(8,128).bfloat16()
            base[name+'gate.bias'] = torch.arange(8).float()
            tri = struct.pack('<136f',*(float(u==v) for u in range(16) for v in range(u+1)))
            (root/f'layer_{i:02}_H.bin').write_bytes(struct.pack('<4s4I',b'VJH1',i,128,16,16384)+tri*8)
        for i, ids in enumerate(draft):
            for e in [*ids,next(e for e in range(128) if e not in ids)]:
                expert(f'mtp.{i}.ffn.experts.{e}')
        base['mtp.2.norm.weight'] = torch.zeros(128,dtype=torch.bfloat16)
        draft_patch['mtp.2.norm.weight'] = torch.ones(128,dtype=torch.bfloat16)
        base[h.HEAD] = torch.randn(320,128).bfloat16()
        shard = root/'model.safetensors'
        h.save_file(base,shard)
        overlay = root/'overlay'
        overlay.mkdir()
        h.save_file(native,overlay/'native.safetensors')
        h.save_file(draft_patch,overlay/'draft.safetensors')
        run.seal(root/'config.json',dict(model_type='deepseek_v41',hidden_size=128,num_hidden_layers=2,n_routed_experts=8))
        mask = root/'keep.json'
        run.seal(mask,dict(n_expert=8,layers=[dict(layer=i,keep=a) for i,a in enumerate(masks)]))
        with patch.multiple(run,FMT='fitq_t3',BASE=shard,RUN=root,H=root,MIRROR=root,MASK=mask,RESUME_PACKER=None,
                            PACKER=run.REPO/'build-gpu/vj_fp8_pack'):
            args = run.pack_args()
        args[args.index('--threads')+1]='2'
        dest = root/'pack'
        for flags in (['--plan-only'],['--out',dest],['--out',dest,'--write-index'],['--out',dest,'--verify-index']):
            result = subprocess.run([*args,*flags],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr+result.stdout[-1000:])
            if '--plan-only' in flags:
                self.assertIn('26 routed w1/w3 tensors, 2 layer(s)',result.stdout)
        if os.getenv('STAGE3B_TEST_EMU')=='1':
            self.emulate_repack(args,dest)
        pack = h.Pack(dest)
        run.check_banks(pack.entries,masks,draft,'fitq_t3',128,128)
        model = h.Draft.__new__(h.Draft)
        model.dev = torch.device('cpu')
        model.packed_expert = cap.draft_bank(pack)
        for i, ids in enumerate(draft):
            k = f'mtp.{i}.ffn.experts.{ids[-1]}.w1'
            mat = model.expert_weight(k)
            self.assertEqual(mat.shape,(128,128))
            self.assertTrue(torch.isfinite(mat).all() and mat.abs().sum()>0)
        h.Draft.expert_weight.cache_clear()
        manifest = run.read(dest/'pack.json')
        self.assertEqual(manifest['prune']['layers'],[[i,a] for i,a in enumerate(masks)])
        self.assertEqual(manifest['overlay']['dir'],str(overlay))
        self.assertTrue(torch.equal(cap.read_bytes(pack,'mtp.2.norm.weight').view(torch.bfloat16),draft_patch['mtp.2.norm.weight']))
        key = 'layers.1.ffn.experts.6.w2.weight'
        entry = pack.entries[key]
        for field in ('fmt','flags','group','disk','size','rows','cols'):
            damaged = dict(pack.entries)
            damaged[key] = replace(entry,**{field:getattr(entry,field)^1})
            with self.assertRaisesRegex(ValueError,'FITQ'):
                run.check_banks(damaged,masks,draft,'fitq_t3',128,128)
        for i, ids in enumerate(masks):
            # Skip only the 40-layer base schema; exercise actual cap3 router validation,
            # prefetch, expert decode and cap1 dense -> source-ID remap.
            with patch.object(cap.p.Store,'__init__',return_value=None):
                store = cap.StudentStore(root,pack,masks,native,fmt='fitq_t3',repacked=True)
            store.device = torch.device('cpu')
            gate = f'layers.{i}.ffn.gate.weight'
            store.meta = {gate:(None,None,None,(8,128),'BF16')}
            self.assertTrue(torch.equal(store.load(gate),native[gate][ids].half()))
            store.expected_gates = {gate:base[gate]}
            with self.assertRaisesRegex(ValueError,'router order'):
                store.load(gate)
            layer = cap.StudentLayer.__new__(cap.StudentLayer)
            layer.store,layer.i,layer.device,layer.prefix = store,i,store.device,f'layers.{i}.'
            layer.c = SimpleNamespace(hidden_size=128,moe_intermediate_size=128)
            slots = torch.tensor([list(range(6)),list(range(len(ids)-6,len(ids)))])
            batch = SimpleNamespace(ids=slots,x=torch.randn(2,128).half(),p=torch.ones(2,6)/4,shared=torch.zeros(2,128))
            layer.prepare = lambda states: batch
            layer.mixes = lambda x,part: (torch.ones(2,1),torch.ones(2,1),x)
            state = SimpleNamespace(x=torch.zeros(2,1,128))
            source, outputs = layer.replay([state],True)[0]
            self.assertTrue(torch.equal(source,torch.tensor(ids)[slots]))
            self.assertTrue(torch.isfinite(outputs).all() and outputs.abs().sum()>0)
        pack.initialize()
        q,d = pack.read_rows(h.HEAD)
        plane = root/'head.d'
        plane.write_bytes(torch.full((320*4,),.01,dtype=torch.half).numpy().tobytes())
        run.install(pack,root/'final',dict(plane_sha256=h.sha(plane),before_d=h.lineage.digest(d),
                    codes_sha256={h.HEAD:h.lineage.digest(q)}),plane)
        final = h.Pack(root/'final')
        self.assertTrue(torch.equal(cap.read_bytes(pack,key),cap.read_bytes(final,key)))
        self.assertEqual(final.read_rows(h.HEAD),(q,plane.read_bytes()))
        print('CPU overlay + index: 6/7 nonuniform FITQ, 3x44 Q3 MTP, W4 scale-only install')
