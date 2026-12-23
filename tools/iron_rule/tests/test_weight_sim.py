"""iron-rule sim: sealed samples, integer paths, router unions, encoders, and the Qwen4 path end to end on a toy model."""
import contextlib
import ctypes
import io
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools')]
import numpy as np
from cli import vj_math_cli as cli
from engine import registry, weight_sim as ws
import build_qwen4_spec as builder
import sample_weights as sw
import seal_samples
import seal_specs

CFG = dict(text_config=dict(
    num_hidden_layers=2, num_experts=16, num_experts_per_tok=4, hidden_size=64, moe_intermediate_size=128,
    shared_expert_intermediate_size=128, num_attention_heads=6, num_key_value_heads=2, vocab_size=320,
    max_position_embeddings=1024, layer_types=['linear_attention', 'full_attention']))


def safetensors(path, tensors):
    head, blob = {}, b''
    for name, (dtype, a) in tensors.items():
        raw = a.tobytes()
        head[name] = dict(dtype=dtype, shape=list(a.shape), data_offsets=[len(blob), len(blob) + len(raw)])
        blob += raw
    h = json.dumps(head).encode()
    Path(path).write_bytes(struct.pack('<Q', len(h)) + h + blob)


def ct_int4(rng, rows, cols, g):
    """compressed-tensors pack-quantized: value + 8, eight per int32, lowest nibble first."""
    q = rng.integers(-8, 8, (rows, cols))
    words = ((q + 8).reshape(rows, -1, 8).astype(np.uint32) << (4*np.arange(8, dtype=np.uint32))).sum(-1, dtype=np.uint32)
    scale = (rng.random((rows, cols//g))*0.01 + 0.001).astype(np.float16)
    return words.astype(np.int32), scale, q*np.repeat(scale.astype(np.float64), g, 1)


def kblocks(rng, planes, n):
    """Random K-quant blocks with finite FP16 super-scales."""
    b = rng.integers(0, 256, (n, (144, 176, 210)[planes]), dtype=np.uint8)
    for at in ((208,) if planes == 2 else (0, 2)):
        b[:, at:at + 2] = (rng.random(n)*0.02 - 0.01).astype('<f2')[:, None].view(np.uint8)
    return b.ravel()


GGML = Path(__import__("os").environ.get("VJ_GGML_BASE", "libggml-base.so"))


class KQuants(unittest.TestCase):
    TYPES = {'ggml_q4_k': (0, 'q4_K'), 'ggml_q5_k': (1, 'q5_K'), 'ggml_q6_k': (2, 'q6_K')}

    @unittest.skipUnless(GGML.exists(), 'no ggml library on this machine')
    def test_source_values_equal_ggml(self):
        lib, rng = ctypes.CDLL(str(GGML)), np.random.default_rng(6)

        def ggml(fn, b, n):
            out = np.empty(n, np.float32)
            getattr(lib, 'dequantize_row_' + fn)(b.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.c_void_p),
                                                 ctypes.c_int64(n))
            return out
        for name, (t, fn) in self.TYPES.items():
            b = kblocks(rng, t, 200)
            want, got = ggml(fn, b, 51200), ws.CODECS[name].source({'data': b}.__getitem__, 1, 51200)[0]
            self.assertLess(np.abs(got - want).max(), 3e-7*np.abs(want).max(), name)
        b = rng.integers(0, 256, (1600, 18), dtype=np.uint8)
        b[:, :2] = rng.random(1600).astype('<f2')[:, None].view(np.uint8)
        got = ws.CODECS['ggml_iq4_nl'].kernel({'data': b}.__getitem__, 1, 51200)[0]
        np.testing.assert_array_equal(got, ggml('iq4_nl', b.ravel().copy(), 51200))

    def test_image_size_and_fp16_cost(self):
        rng = np.random.default_rng(7)
        for name, (t, _) in self.TYPES.items():
            c, b = ws.CODECS[name], kblocks(rng, t, 64)
            self.assertEqual(c.planes(b, 2048).shape, (8, 2048//32*(20 + 4*t)))
            self.assertEqual(c.bpw, (20 + 4*t)*8/32)
            got = c.values(c.kernel({'data': b}.__getitem__, 8, 2048))
            src = c.source({'data': b}.__getitem__, 8, 2048)
            self.assertLess(np.linalg.norm(got - src)/np.linalg.norm(src), 1e-3)

    def test_wrong_plane_order_is_caught(self):
        rng = np.random.default_rng(8)
        c, p = ws.CODECS['ggml_q6_k'], {'data': kblocks(rng, 2, 64)}
        image = c.planes(p['data'], 2048)
        k = image[:, 1024:1536].reshape(8, 64, 2, 4)[:, :, ::-1].reshape(8, 512)  # planes 4 and 5 swapped
        bad = c.unplane(np.concatenate((image[:, :1024], k, image[:, 1536:]), 1), 8, 2048)
        self.assertGreater((bad.f64() != c.independent(p.__getitem__, 8, 2048)).sum(), 1000)

    def test_integer_path_against_float64(self):
        rng = np.random.default_rng(9)
        x = rng.standard_normal((4, 2048)).astype(np.float32)
        for name, t in (('ggml_q4_k', 0), ('ggml_q5_k', 1), ('ggml_q6_k', 2), ('ggml_q6_k_head', 2)):
            c, p = ws.CODECS[name], {'data': kblocks(rng, t, 128)}
            r = ws.compare(c, c.kernel(p.__getitem__, 16, 2048), x)
            self.assertLess(r['arithmetic_worst_relative_error'], ws.ARITH_LIMIT, name)
            self.assertGreater(r['min_cosine'], 0.999, name)
            self.assertLessEqual(r['accumulator']['max_partial_bound'], 32*63*127)


class Toy(unittest.TestCase):
    """A made-up Qwen4-shaped safetensors model: table -> spec -> seal -> samples -> seal -> simulate."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        t = cls.tmp = Path(cls.dir.name)
        rng = np.random.default_rng(1)
        pre, out = 'model.language_model.', {}
        f32 = lambda *s: ('F32', rng.standard_normal(s).astype(np.float32))
        out['lm_head.weight'], out[pre + 'embed_tokens.weight'] = f32(320, 64), f32(320, 64)
        out[pre + 'norm.weight'] = f32(64)
        cls.true, st = {}, t/'states'
        st.mkdir()
        for l in range(2):
            p = f'{pre}layers.{l}.'
            gate = rng.standard_normal((16, 64)).astype(np.float32)
            norm = np.abs(rng.standard_normal(64)).astype(np.float32)
            out[p + 'mlp.gate.weight'], out[p + 'post_attention_layernorm.weight'] = ('F32', gate), ('F32', norm)
            out[p + 'self_attn.q_proj.weight'] = f32(96, 64)
            out[p + 'self_attn.k_proj.weight'] = f32(32, 64)
            for e in range(16):
                for w, (r, c) in dict(gate=(128, 64), up=(128, 64), down=(64, 128)).items():
                    g = 32
                    words, scale, value = ct_int4(rng, r, c, g)
                    n = f'{p}mlp.experts.{e}.{w}_proj.weight'
                    out[n + '_packed'], out[n + '_scale'] = ('I32', words), ('F16', scale)
                    cls.true[n] = value
            x = rng.standard_normal((40, 64)).astype(np.float32)
            np.save(st/f'L{l:02d}.ffn_in.npy', x)
            np.save(st/f'L{l:02d}.ids.npy', np.argsort(-(x @ gate.T), 1, kind='stable')[:, :4])
        (st/'texts.json').write_text(json.dumps([dict(name='a', first=0, rows=20, skip=0), dict(name='b', first=20, rows=20, skip=0)]))
        (t/'model').mkdir()
        safetensors(t/'model'/'model.safetensors', out)
        (t/'config.json').write_text(json.dumps(CFG))
        with contextlib.redirect_stdout(io.StringIO()):
            with mock.patch.object(sys, 'argv', ['x', '--safetensors', str(t/'model'), '--config', str(t/'config.json'),
                                                 '--spec-id', 'toy', '--out', str(t/'built')]):
                builder.main()
            shutil.copytree(ROOT/'specs', t/'specs')
            for role in ('models', 'plans'):
                shutil.copy(t/'built'/role/'toy.json', t/'specs'/role)
            seal_specs.seal(t/'specs', t/'specs'/'LOCKFILE.json')
        cls.enterClassContext(mock.patch.object(registry, 'LOCK_SHA256', registry.sha256_file(t/'specs'/'LOCKFILE.json')))
        a = mock.Mock(source=t/'model', header=None, states=str(st), prefix=pre, stride=1, extra=None)
        reader = sw.Reader(t/'cache')
        b = sw.Bundle(reader, 'toy', 'toy', t/'specs')
        b.write(t/'samples', *sw.moe(b, a))
        cls.anchor = None
        with mock.patch.object(registry, 'default_specs_dir', lambda: t/'specs'):
            cls.anchor = seal_samples.seal(t/'samples')

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        cls.dir.cleanup()

    def load(self, root=None):
        return ws.load('toy', root or self.tmp/'samples', self.anchor, self.tmp/'specs')

    def cli(self, *argv, root=None):
        out = io.StringIO()
        with mock.patch.object(ws, 'SAMPLES', root or self.tmp/'samples'), \
                mock.patch.object(ws, 'SAMPLES_LOCK_SHA256', self.anchor), \
                mock.patch.object(registry, 'default_specs_dir', lambda: self.tmp/'specs'), contextlib.redirect_stdout(out):
            code = cli.main(['sim', *argv])
        return code, json.loads(out.getvalue())

    def test_spec_from_table(self):
        s = json.loads((self.tmp/'built/models/toy.json').read_text())
        each = 3*(128*64//2 + 128*64//32*2)
        self.assertEqual(s['prune_summary']['avg_bytes_per_routed_expert_full'], each)
        self.assertEqual(s['active_bytes_per_step']['M1']['routed_active_full_bytes'], each*2*4)
        self.assertEqual(s['quantization']['routed-expert'], ['packed4-g32'])
        self.assertEqual(s['totals']['total_bytes'], sum(p['bytes_total'] for p in s['patterns']))
        with self.assertRaisesRegex(ValueError, 'unclassified'):
            builder.build([('blk.0.mystery.weight', 'F32', [4], 16)], CFG, 'x', dict(table_sha256='0'))

    def test_simulation_passes_and_samples_are_the_real_values(self):
        code, out = self.cli('--model', 'toy', '--check', 'codec')
        self.assertEqual((code, out['checks']['codec']['mismatches']), (0, 0))
        sm, _ = self.load()
        for t in sm.tensors(role='routed-expert'):
            c, d = ws.decode(sm, t)
            np.testing.assert_array_equal(c.values(d), self.true[t['tensor']][:64])
        code, out = self.cli('--model', 'toy', '--check', 'union')
        u = out['checks']['union']
        self.assertEqual(code, 0)
        self.assertTrue(all(r['id_overlap'] == 1 for r in u['router_reproduces_recorded_ids']))
        self.assertEqual({r['provenance'] for r in u['one_text']}, {ws.REAL})
        self.assertEqual({r['provenance'] for r in u['independent_streams_synthetic']}, {ws.SYNTH})
        self.assertEqual(u['one_text'][0]['distinct_experts_per_layer'], 4)

    def test_every_gemv_and_format_row_names_its_provenance(self):
        sm, spec = self.load()
        for r in ws.check_gemv(sm)['tensors']:
            self.assertIn(r['provenance'], (ws.REAL, ws.SYNTH))
            self.assertLess(r['arithmetic_worst_relative_error'], ws.ARITH_LIMIT)
        f = ws.check_formats(sm, spec)
        self.assertIn('NOT a quality claim', f['measure'])

    def test_flipped_sample_byte_is_exit_3(self):
        for name in ('weights.bin', 'router.bin', 'states.bin', 'MANIFEST.json'):
            root = self.tmp/f'bad_{name}'
            shutil.copytree(self.tmp/'samples', root)
            raw = bytearray((root/'toy'/name).read_bytes())
            raw[len(raw)//2] ^= 1
            (root/'toy'/name).write_bytes(raw)
            code, out = self.cli('--model', 'toy', root=root)
            self.assertEqual((code, out['status']), (3, 'TAMPERED_SPEC'), name)

    def test_unsealed_file_and_unreviewed_lock_are_exit_3(self):
        root = self.tmp/'extra'
        shutil.copytree(self.tmp/'samples', root)
        (root/'toy'/'more.bin').write_bytes(b'x')
        self.assertEqual(self.cli('--model', 'toy', root=root)[0], 3)
        with self.assertRaises(registry.TamperedSpecError):
            ws.load('toy', self.tmp/'samples', '0'*64, self.tmp/'specs')

    def test_input_errors_are_exit_1(self):
        self.assertEqual(self.cli('--model', 'nothing_here')[0], 1)
        self.assertEqual(self.cli('--model', 'toy', '--rows', '65')[0], 1)

    def test_wrong_decoder_fails_the_codec_check(self):
        class Swapped(ws.CtInt4):
            def kernel(self, p, R, C):
                d = super().kernel(p, R, C)
                d.codes = d.codes.reshape(R, -1, 2)[..., ::-1].reshape(R, C)  # high nibble first
                return d
        sm, _ = self.load()
        r = ws.check_codec(sm, {**ws.CODECS, 'ct_int4_g32_f16': Swapped(32, 'f16')})
        self.assertFalse(r['ok'])
        self.assertGreater(r['mismatches'], 0)
        with mock.patch.dict(ws.CODECS, ct_int4_g32_f16=Swapped(32, 'f16')):
            self.assertEqual(self.cli('--model', 'toy', '--check', 'codec')[0], 2)

    def test_wrong_router_rule_is_caught(self):
        sm, spec = self.load()
        sm.m['router']['layers'][0]['weight'] = 'gate.1'
        self.assertFalse(ws.check_union(sm, spec)['ok'])


class Arithmetic(unittest.TestCase):
    def test_accumulator_overflow_is_caught(self):
        exact, wrapped, bound = ws.int_dot(np.full((1, 140_000), 127), np.full((1, 140_000), 127))
        self.assertGreater(int(bound[0, 0]), ws.INT32_MAX)
        self.assertNotEqual(int(exact[0, 0]), int(wrapped[0, 0]))
        cols = 128*1100  # one accumulator over the whole row, as in the T3 kernel
        d = ws.Decoded(np.full((2, cols), 127, np.int8), np.ones((2, 1), np.float32), cols, np.zeros((2, 1), np.float32))
        x = ws.h128(np.ones((1, cols), np.float32)*0 + np.tile(np.eye(128, dtype=np.float32)[0], 1100))
        codec = ws.CODECS['fitq_t3']
        with mock.patch.object(ws, 'act_bridge', None), \
                mock.patch.object(type(codec), 'act', staticmethod(lambda v: (np.full(v.shape, 127, np.int8), np.ones(len(v), np.float32),
                                                                             dict(sum_q=np.full(len(v), 127*cols))))):
            st = ws.kernel_gemv(codec, d, x)[3]
        self.assertGreater(st['int32_overflows'], 0)
        self.assertGreater(st['max_abs_accumulator'], ws.INT32_MAX)

    def test_empty_activation_means_synthetic_not_skipped(self):
        sm = mock.Mock()
        sm.m = dict(tensors=[dict(tensor='t', codec='vj_q4_dot8_g32', role='x', rows=2, cols=32, activation={})])
        sm.part = lambda t, n: np.full(32 if n == 'codes' else 4, 0x21, np.uint8)
        self.assertEqual([r['provenance'] for r in ws.check_gemv(sm)['tensors']], [ws.SYNTH])

    def test_overflow_fails_the_gemv_check(self):
        sm = mock.Mock()
        sm.m = dict(tensors=[dict(tensor='t', codec='vj_q4_dot8_g32', role='x', rows=2, cols=32, activation={'note': 'n'})])
        sm.part = lambda t, n: np.zeros(32 if n == 'codes' else 4, np.uint8)
        ok = ws.check_gemv(sm)
        self.assertNotIn('int32_overflow', ok['tensors'][0]['failed'])
        with mock.patch.object(ws, 'int_dot', lambda c, a: (lambda e: (e + 2**32, e, abs(e) + 2**32))(np.asarray(c, np.int64) @ np.asarray(a, np.int64).T)):
            bad = ws.check_gemv(sm)
        self.assertFalse(bad['ok'])
        self.assertIn('int32_overflow', bad['tensors'][0]['failed'])

    def test_every_codec_agrees_with_its_definition_on_random_bits(self):
        rng, R, C = np.random.default_rng(3), 32, 256
        half = lambda n: (rng.random(n)*0.01 + 0.001).astype('<f2').tobytes()
        by = lambda n: rng.integers(0, 256, n, dtype=np.uint8)
        arr = lambda b: np.frombuffer(b, np.uint8)
        ggml = lambda payload: np.concatenate((arr(half(R*C//32)).reshape(-1, 2), by(R*C//32*payload).reshape(-1, payload)), 1).ravel()
        parts = {
            'fitq_t3': dict(codes=by(R*C*3//8), s_row=arr(half(R))),
            'vj_q4_dot8_g32': dict(codes=by(R*C//2), scales=arr(half(R*C//32))),
            'vj_q3_dot8_g64': dict(codes=by(R*C*3//8), meta=arr(half(2*R*C//64))),
            'vj_q2_dot8_g64': dict(codes=by(R*C//4), meta=arr(half(2*R*C//64))),
            'fp8_e4m3_b32': dict(codes=by(R*C) & 0xF7, scale=rng.integers(100, 130, R*C//1024).astype(np.uint8)),
            'ggml_q8_0': dict(data=ggml(32)), 'ggml_q4_0': dict(data=ggml(16)),
            'ggml_mxfp4': dict(data=np.concatenate((rng.integers(1, 140, (R*C//32, 1)).astype(np.uint8), by(R*C//2).reshape(-1, 16)), 1).ravel()),
            **{n: dict(data=kblocks(rng, t, R*C//256)) for n, t in (('ggml_q4_k', 0), ('ggml_q5_k', 1), ('ggml_q6_k', 2),
                                                                    ('ggml_q6_k_head', 2))},
            'ggml_q8_0_q4': dict(data=ggml(32)), 'ggml_iq4_nl': dict(data=ggml(16)),
            'ct_int4_g64_f16': dict(codes=by(R*C//2), scales=arr(half(R*C//64))),
        }
        for name, p in parts.items():
            c = ws.CODECS[name]
            got, ref = c.values(c.kernel(p.__getitem__, R, C)), c.independent(p.__getitem__, R, C)
            np.testing.assert_allclose(got, ref, rtol=1e-12, atol=0, err_msg=name)

    def test_encoders(self):
        w = np.random.default_rng(4).standard_normal((64, 256))
        db = {n: ws.error_of(w, enc(w))['sqnr_db'] for n, (enc, _, _) in ws.ENCODERS.items()}
        self.assertGreater(db['q8_g32'], 40)
        self.assertGreater(db['int4_sym_g32'], db['int4_sym_g64'])
        self.assertGreater(db['int4_sym_g64'], db['q3_affine_g64'])
        self.assertGreater(db['q2_sym_g64'], db['ternary_g64'])
        mx = ws.enc_mxfp4(w)
        self.assertTrue(ws.error_of(mx.f64(), ws.enc_mxfp4(mx.f64()))['exact'])  # a fixed point of itself

    def test_uniform_formula_against_sampling(self):
        rng = np.random.default_rng(5)
        ids = np.array([rng.choice(256, 8, replace=False) for _ in range(4000)])
        got = ws.distinct(ids, rng.integers(0, 4000, (3000, 4))).mean()
        self.assertAlmostEqual(got, ws.uniform_union(256, 8, 4), delta=0.2)

    def test_reader_waits_while_cards_are_busy_and_stops_mid_read(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t)/'hot.bin'
            f.write_bytes(bytes(3*sw.CHUNK))
            answers = iter([False, True, False, False, True, True])
            calls = []
            r = sw.Reader(Path(t)/'c', guarded=(t,), idle=lambda: calls.append(1) or next(answers), poll=0)
            self.assertEqual(len(r.read(f, 0, 3*sw.CHUNK)), 3*sw.CHUNK)
            self.assertEqual(len(calls), 6)  # asked before every chunk, waited twice
            r.read(f, 0, 3*sw.CHUNK)
            self.assertEqual((len(calls), r.fresh), (6, 3*sw.CHUNK))  # second time from the cache
            with self.assertRaisesRegex(ValueError, 'budget'):
                sw.Reader(Path(t)/'c', budget=10).read(f, 0, 11)


HEAD = ROOT.parents[1]/'claude/work/meta/q4head.bin'


@unittest.skipUnless(HEAD.exists(), 'no Qwen4 GGUF header on this machine')
class Qwen4Rehearsal(unittest.TestCase):
    """The real tensor table with made-up contents: every name, offset and codec of the recipe, without the weights."""

    class Made(sw.Reader):
        def read(self, path, offset, size):
            if str(path) == str(HEAD):
                return HEAD.read_bytes()
            self.used += size
            name, (shape, t, at) = next((n, v) for n, v in self.t.items()
                                        if v[2] <= offset < v[2] + int(np.prod(v[0]))//sw.GgufSource.TYPES[v[1]][1]*sw.GgufSource.TYPES[v[1]][2])
            rng = np.random.default_rng(offset % 2**32)
            if t in (12, 13, 14):
                return kblocks(rng, t - 12, size//(144, 176, 210)[t - 12]).tobytes()
            if t in (8, 20):
                b = rng.integers(0, 256, (size//(34 if t == 8 else 18), 34 if t == 8 else 18), dtype=np.uint8)
                b[:, :2] = (rng.random(len(b))*0.01 + 0.001).astype('<f2')[:, None].view(np.uint8)
                return b.tobytes()
            v = rng.standard_normal(size//4).astype('<f4').view('<u4') & 0xFFFF0000  # exactly bf16, like the file
            return v.tobytes()

    def run_recipe(self, tmp, states):
        ids = ['qwen4_35b_a3b_udq4kxl_replica', 'qwen4_35b_a3b_udq4kxl_tp3']
        r = self.Made(tmp/'cache')
        r.t = sw.GgufSource(r, HEAD).t
        b = sw.Bundle(r, 'rehearsal', ids[0], others=ids[1:])
        size = b.write(tmp/'samples', *sw.qwen4(b, mock.Mock(source='made-up.g' 'guf', header=HEAD, states=states)))
        self.assertLess(size['stored_bytes'], sw.MAX_STORE)
        return ws.simulate('rehearsal', root=tmp/'samples', anchor=seal_samples.seal(tmp/'samples')), r

    def test_without_states(self):
        with tempfile.TemporaryDirectory() as t:
            out, _ = self.run_recipe(Path(t), None)
        c = out['checks']
        self.assertEqual((c['codec']['ok'], c['union']['ok'], c['formats']['ok']), (True, True, True))
        self.assertEqual({r['provenance'] for r in c['gemv']['tensors']}, {ws.SYNTH})
        self.assertFalse(c['union']['independent_streams_real'])
        self.assertTrue(all(r['distinct_experts_per_layer'] is None for r in c['union']['one_text']))
        for r in c['gemv']['tensors']:
            self.assertEqual([f for f in r['failed'] if f != 'cosine'], [], r['tensor'])
        self.assertIn('qwen4_35b_a3b_udq4kxl_tp3', c['union']['independent_streams_synthetic'][0]['other_placements_total_per_gpu'])

    def test_with_states(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            (t/'st').mkdir()
            r = self.Made(t/'cache')
            r.t = sw.GgufSource(r, HEAD).t
            rng = np.random.default_rng(1)
            for l in range(40):
                w = np.frombuffer(r.read('x', r.t[f'blk.{l}.ffn_gate_inp.weight'][2], 256*2048*4), '<f4').reshape(256, 2048)
                x = rng.standard_normal((256, 2048)).astype(np.float32)
                np.save(t/'st'/f'L{l:02d}.ffn_in.npy', x)
                np.save(t/'st'/f'L{l:02d}.ids.npy', np.argsort(-(x @ w.T), 1, kind='stable')[:, :8])
            (t/'st/texts.json').write_text(json.dumps([dict(name=str(i), first=32*i, rows=32, skip=0) for i in range(8)]))
            out, _ = self.run_recipe(t, str(t/'st'))
        u = out['checks']['union']
        self.assertTrue(u['ok'])
        self.assertGreaterEqual(len(u['router_reproduces_recorded_ids']), 3)
        self.assertEqual([r['m_rows'] for r in u['independent_streams_real'] if 'different texts' in r['sampling']], [1, 2, 3, 4, 8])
        self.assertEqual([r['distinct_experts_per_layer'] is not None for r in u['one_text']], [True]*7)
        self.assertIn(ws.REAL, {r['provenance'] for r in out['checks']['gemv']['tensors']})


@unittest.skipIf(ws.SAMPLES_LOCK_SHA256 == 'UNSEALED' or not (ws.SAMPLES/'LOCK.json').exists(), 'real samples not in this checkout')
class RealSamples(unittest.TestCase):
    def test_real_codecs_and_routers(self):
        for model in ws.list_samples():
            sm, spec = ws.load(model)
            self.assertEqual(ws.check_codec(sm)['mismatches'], 0, model)
            self.assertTrue(ws.check_union(sm, spec)['ok'], model)


if __name__ == '__main__':
    unittest.main()
