# SPDX-License-Identifier: AGPL-3.0-only
"""Pure CPU tests. Set NANO_RSLORA_BASE/ADAPTER/PARAMS to add the opt-in pinned real test."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'm5n'))
import nano_rslora as rs
from nano_rslora_reference import ExactCheckpoint


class Quantization(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.raw = np.empty((48,34), np.uint8)
        self.raw[:,:2] = np.full((48,1), .012, '<f2').view(np.uint8)
        self.raw[:,2:] = rng.integers(-127, 128, (48,32)).astype(np.int8).view('u1')
        self.a = rng.normal(size=(4,96)).astype('f')
        self.u = np.linalg.qr(self.a.T)[0]
        self.delta = rng.normal(0,.001,(16,4)).astype('f') @ self.a

    def test_zero_disables_bit_exact(self):
        original, _ = rs.fit_rows(self.raw, self.delta*0, self.u, 'subspace')
        np.testing.assert_array_equal(original, self.raw)

    def test_residual_bound_and_signal(self):
        nearest, n = rs.fit_rows(self.raw, self.delta, self.u, 'nearest')
        better, b = rs.fit_rows(self.raw, self.delta, self.u, 'subspace')
        self.assertLess(b[4], n[4])
        self.assertLessEqual(b[3], 4*n[3]*(1+1e-5))
        self.assertLessEqual(n[3], n[0])
        self.assertFalse(np.array_equal(nearest, better))

    def test_nan_fails(self):
        self.delta[0,0] = np.nan
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            rs.fit_rows(self.raw, self.delta, self.u, 'nearest')

    def test_refuse_wrong_base_or_existing_destination(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td); base = p/'base'; base.write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError, 'wrong base GGUF size'):
                rs.compile_overlay(base, p, p/'new', .85)
            self.assertFalse((p/'new').exists())
            with self.assertRaisesRegex(ValueError, 'overwrite'):
                rs.compile_overlay(base, p, base, .85)
            self.assertEqual(base.read_bytes(), b'wrong')

    def test_reject_other_adapter_revision(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); (p/'adapter_config.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'revision'):
                rs.load_adapter(p)

    def test_guarded_launcher(self):
        files = json.loads((ROOT/'engines/engines.json').read_text())['mistral-nano']['files']
        with tempfile.TemporaryDirectory() as td:
            p = Path(td); b = p/'build/engines/mistral-nano'; b.mkdir(parents=True)
            (b/'BUILT').touch(); long=b.parent/'mistral-nano-long'; long.mkdir(); (long/'BUILT').touch()
            d = p/'weights/mistral-nano'; d.mkdir(parents=True)
            overlay = p/'test.vjoverlay'; overlay.touch()
            for f in files:
                name = f['path'] + ('.'+f['ext'] if 'ext' in f else '')
                with (d/name).open('wb') as out: out.truncate(f['size'])
            for chats in (1,8,10):
                for option in (str(overlay),'off'):
                    cmd = [sys.executable, str(ROOT/'vegajet-run'), 'serve','mistral-nano',
                           '--chats',str(chats),'--nano-rslora',option,'--dry-run']
                    words = subprocess.check_output(cmd, env=dict(os.environ,VEGAJET_HOME=td), text=True).split()
                    self.assertTrue(words[words.index('--model')+1].endswith('.gguf'))
                    self.assertEqual(words[words.index('--profile') + 1], 'q8')
                    self.assertEqual('--swarm' in words, chats >= 8)
                    self.assertEqual('--independent' in words, chats >= 8)
                    self.assertEqual(int(words[words.index('--max-concurrent-requests')+1]), chats)
                    self.assertEqual('VJ_NANO_R5D_OVERLAY='+str(overlay) in words, option != 'off')

    def test_reference_writer_and_lane_reset(self):
        from nano_rslora_reference import run
        class Tiny:
            def reset(self): self.pos = 0
            def forward(self, feed):
                self.pos += sum(feed)
                return np.array([self.pos]), {}
            def logits(self, state):
                out = np.zeros((1,262144), 'f')
                out[0,int(state[0]) % 262144] = 2.
                return out
        prompts=[{'id':i,'ids':[1,2], 'max_new':2} for i in ('a','b')]
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'ids'
            run(Tiny(),prompts,out,2,False)
            self.assertEqual(json.loads((out/'ids.json').read_text()),{'a':[3,6],'b':[3,6]})
            with self.assertRaisesRegex(ValueError, '10 prompts'): run(Tiny(),prompts,out,2,True)
            forced = Path(d)/'forced'
            run(Tiny(),prompts,forced,2,False,{'a':[8,9], 'b':[2,4]})
            self.assertEqual(json.loads((forced/'ids.json').read_text()),{'a':[3,11], 'b':[3,5]})
            for invalid in ({}, {'a':[2,3], 'b':[-1,4]}, {'a':[2,False], 'b':[3,4]}):
                output=Path(d)/'invalid'
                with self.assertRaises(ValueError): run(Tiny(),prompts,output,2,False,invalid)
                self.assertFalse(output.exists())

    def test_reference_provenance(self):
        from nano_rslora_reference import study_key, verified_full_base
        from unittest.mock import patch
        a=[{'id':'one', 'ids':[11,12], 'max_new':2}]; b=[{'id':'one','ids':[11,13], 'max_new':2}]
        key=study_key(a,2,False,.85)
        for other in (study_key(b,2,False,.85), study_key(a,2,False,1.0), study_key(a,2,True,.85)):
            self.assertNotEqual(key,other)
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'missing-banks'; f.write_bytes(b'header and target ranges only')
            with patch('nano_rslora_reference.verify_header'):
                with self.assertRaisesRegex(ValueError,'complete pinned GGUF'): verified_full_base(f)

    @unittest.skipUnless(all(os.environ.get(k) for k in ('NANO_RSLORA_BASE','NANO_RSLORA_ADAPTER','NANO_RSLORA_PARAMS','NANO_RSLORA_085','NANO_RSLORA_100')), 'both real folded overlays not configured')
    def test_real_folded_cpu_reference(self):
        from nano_rslora_reference import FoldedCheckpoint
        from m5n_gguf import GGUF
        env=os.environ
        for scale,key in ((.85,'NANO_RSLORA_085'),(1.0,'NANO_RSLORA_100')):
            overlay=Path(env[key]); side=GGUF(overlay)
            ck=FoldedCheckpoint(env['NANO_RSLORA_BASE'],env['NANO_RSLORA_PARAMS'],env['NANO_RSLORA_ADAPTER'],scale,overlay)
            self.assertEqual(ck.arm,f"{scale}:{side.meta['nano.fold']}:{side.meta['nano.folded_targets']}")
            for name,(gg,fn) in ck.map.items():
                if gg not in side.tensors: continue
                self.assertIsNone(fn)
                shape,fmt,off=side.tensors[gg]; cols=shape[1]; row=shape[0]//2
                raw=np.fromfile(overlay,np.uint8,cols//32*34,offset=off+row*cols//32*34).reshape(-1,34)
                reference=raw[:,2:].view(np.int8).astype('f') * raw[:,:2].copy().view('<f2').astype('f')
                np.testing.assert_array_equal(ck.f32(name)[row],reference.reshape(-1))
            with self.assertRaisesRegex(ValueError,'scale'):
                FoldedCheckpoint(env['NANO_RSLORA_BASE'],env['NANO_RSLORA_PARAMS'],env['NANO_RSLORA_ADAPTER'],1. if scale==.85 else .85,overlay)

    @unittest.skipUnless(all(os.environ.get(k) for k in ('NANO_RSLORA_BASE','NANO_RSLORA_ADAPTER','NANO_RSLORA_PARAMS')), 'pinned real public weights not configured')
    def test_exact_teacher_all_29(self):
        # Entire real official target matrix on CPU, independent operator order.
        # Read ONLY the 29 target projections, never the MTP/expert banks here.
        base, d, params = (os.environ[k] for k in ('NANO_RSLORA_BASE','NANO_RSLORA_ADAPTER','NANO_RSLORA_PARAMS'))
        ck = ExactCheckpoint(base, params, d, .85)
        inverse = {n:k for k,(n,fn) in ck.map.items() if not fn}
        factors = rs.load_adapter(Path(d))
        self.assertEqual(len(factors),29)
        self.assertEqual(sum(a.size+b.size for a,b,_ in factors.values()),3694592)
        self.assertEqual({a.shape[0] for a,b,_ in factors.values()},{8,32,64})
        rng = np.random.default_rng(123)
        for k,(a,b,m) in factors.items():
            w = ck.g.read(k)
            x = rng.normal(size=w.shape[1]).astype('f') / math.sqrt(w.shape[1])
            got = ck.f32(inverse[k]) @ x
            want = w @ x + (b @ (a @ x)) * np.float32(.85*m)
            np.testing.assert_allclose(got, want, atol=3e-7,rtol=4e-5,err_msg=k)


if __name__ == '__main__':
    unittest.main()
