#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Produce IDs for vj_m5n_bench --ref, optionally 10x64 logits for teacher_gate. CPU only."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
from m5n_oracle import Model
from m5n_gguf import GGUF, GgufCheckpoint
from nano_rslora import ARCH, BASE_SHA, TARGET_SHA, PINS, load_adapter, verify_header, require


class ExactCheckpoint(GgufCheckpoint):
    """Reference only: unrounded BF16 factors on the dequantized native base."""
    def __init__(self, path, params, adapter_dir=None, scale=0.85):
        verify_header(Path(path))
        super().__init__(path, params)
        require(scale in (0.85, 1.0), "unsupported Nano rsLoRA reference scale")
        self.rslora = load_adapter(Path(adapter_dir)) if adapter_dir is not None else {}
        self.scale = scale
        direct = {g for g, transform in self.map.values() if transform is None}
        require(not (set(self.rslora) - direct), "missing or transformed adapter target in reference")
        self.check()

    def f32(self, key):
        matrix = super().f32(key)
        name = self.map[key][0]
        if name not in self.rslora:
            return matrix
        a, b, mul = self.rslora[name]
        require(matrix.shape == (b.shape[0], a.shape[1]), "bad adapted oracle shape: " + name)
        return matrix + (b @ a) * np.float32(mul * self.scale)


def verified_full_base(path):
    # Tensor-range fixtures are valid for linear-operator tests only. A complete
    # GGUF header, shape and file length say nothing about unpopulated banks.
    verify_header(path)
    with path.open('rb') as f:
        require(hashlib.file_digest(f, 'sha256').hexdigest() == BASE_SHA,
                'full-model CPU qualification requires the complete pinned GGUF')


class FoldedCheckpoint(ExactCheckpoint):
    """Independent CPU forward through the actual fixed-Q8 arm, not ideal B@A."""
    def __init__(self, path, params, adapter, scale, overlay):
        super().__init__(path, params, adapter, scale)
        self.side = GGUF(overlay)
        meta = self.side.meta
        require(meta.get('general.architecture') == ARCH and meta.get('nano.base') == BASE_SHA
                and meta.get('nano.adapter') == PINS['adapter_model.safetensors']
                and meta.get('nano.scale') == str(scale) and meta.get('nano.fold') in ('nearest', 'subspace')
                and meta.get('nano.source_targets') == TARGET_SHA and set(self.side.tensors) == set(self.rslora),
                'folded arm, scale or target set differs from requested teacher')
        sha = hashlib.sha256(); end = None
        with Path(overlay).open('rb') as f:
            for name in sorted(self.rslora):
                shape, fmt, start = self.side.tensors[name]
                require((shape, fmt) == self.g.tensors[name][:2] and fmt == 8 and (end is None or start == end),
                        'bad folded tensor layout: ' + name)
                n = self.side.nbytes(name); f.seek(start); raw = f.read(n)
                require(len(raw) == n, 'short folded tensor: ' + name)
                sha.update(raw); end = start + n
        require(end == Path(overlay).stat().st_size and sha.hexdigest() == meta.get('nano.folded_targets'),
                'corrupt folded payload')
        self.arm = f"{scale}:{meta['nano.fold']}:{sha.hexdigest()}"

    def f32(self, key):
        name = self.map[key][0]
        if name in self.side.tensors:
            return self.side.read(name)
        return GgufCheckpoint.f32(self, key)


def study_key(prompts, steps, teacher, scale):
    fields = [[p['id'], p['ids'], p['max_new']] for p in prompts]
    return {'prompts_sha256': hashlib.sha256(json.dumps(fields,separators=(',',':')).encode()).hexdigest(),
            'steps': steps, 'teacher': teacher, 'scale': scale, 'base_sha256': BASE_SHA,
            'adapter_sha256': PINS['adapter_model.safetensors']}


def run(model, prompts, output, steps, teacher, followed=None):
    if not prompts or len({p['id'] for p in prompts}) != len(prompts):
        raise ValueError('empty prompts or duplicate ids')
    if teacher and (len(prompts) != 10 or steps != 64):
        raise ValueError('teacher trace needs exactly 10 prompts and --steps 64')
    if not 1 <= steps <= 64: raise ValueError('steps must be in [1,64]')
    if followed is not None:
        require(isinstance(followed, dict) and set(followed) == {p['id'] for p in prompts}, 'reference prompt IDs differ')
        for p in prompts:
            row = followed[p['id']]; n = 64 if teacher else min(steps, int(p['max_new']))
            require(isinstance(row, list) and len(row) == n and all(type(t) is int and 0 <= t < 262144 for t in row),
                    'invalid reference continuation')
    output.mkdir(mode=0o700,parents=True,exist_ok=False)
    ids, truth = {}, []
    trace = (output/'teacher.f32').open('xb') if teacher else None
    try:
        for i,p in enumerate(prompts):
            model.reset()
            feed = p['ids']; count = 64 if teacher else min(steps,int(p['max_new']))
            if not feed or count < 1: raise ValueError('empty prompt or prediction')
            predicted = []
            for j in range(count):
                h,_ = model.forward(feed)
                logits = np.asarray(model.logits(h[-1:])[0], '<f4')
                if logits.shape != (262144,) or not np.isfinite(logits).all():
                    raise ValueError('wrong vocabulary or non-finite logits')
                token = int(logits.argmax()); predicted.append(token); feed = [token if followed is None else followed[p['id']][j]]
                if trace:
                    trace.write(struct.pack('<ii',i,j)); trace.write(logits.tobytes()); truth.append(token)
            ids[p['id']] = predicted
    finally:
        if trace: trace.close()
    if teacher: np.asarray(truth, '<i4').tofile(output/('truth.i32' if followed is None else 'argmax.i32'))
    (output/'ids.json').write_text(json.dumps(ids)+'\n')  # completion marker; no partial false PASS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',required=True); p.add_argument('--params',required=True)
    p.add_argument('--adapter-dir',help='omit to produce base control')
    p.add_argument('--scale',type=float,choices=(0.85,1.0),default=0.85)
    p.add_argument('--prompts',required=True,type=Path,help='local pre-encoded JSONL: id, ids, max_new')
    p.add_argument('--out',required=True,type=Path,help='new private directory')
    p.add_argument('--steps',type=int,default=2);p.add_argument('--teacher',action='store_true')
    p.add_argument('--folded-overlay', type=Path, help='evaluate the Q8 arm, not the exact BF16 factors')
    p.add_argument('--follow-reference', type=Path, help='teacher-force the IDs from a matching exact-adapter run')
    p.add_argument('--cache-gb',type=float,default=8)
    a=p.parse_args()
    if bool(a.folded_overlay) != bool(a.follow_reference) or (a.folded_overlay and not a.adapter_dir):
        p.error('a folded run needs --folded-overlay, --follow-reference and --adapter-dir together')
    prompts = [json.loads(s) for s in a.prompts.read_text().splitlines() if s.strip()]
    key = study_key(prompts, a.steps, a.teacher, a.scale if a.adapter_dir else None)
    followed = None
    if a.follow_reference:
        origin = json.loads((a.follow_reference/'study.json').read_text())
        require(origin == {'arm': 'exact', **key}, 'wrong reference: adapter, prompts, scale or trace mode differ')
        followed = json.loads((a.follow_reference/'ids.json').read_text())
    verified_full_base(Path(a.base))
    if a.folded_overlay:
        ck = FoldedCheckpoint(a.base,a.params,a.adapter_dir,a.scale,a.folded_overlay); arm = ck.arm
    else:
        ck = ExactCheckpoint(a.base,a.params,a.adapter_dir,a.scale); arm = 'exact' if a.adapter_dir else 'off'
    run(Model(ck,cache_gb=a.cache_gb,taps=False),prompts,a.out,a.steps,a.teacher,followed)
    (a.out/'study.json').write_text(json.dumps({'arm':arm, **key}, sort_keys=True)+'\n')

if __name__ == '__main__': main()
