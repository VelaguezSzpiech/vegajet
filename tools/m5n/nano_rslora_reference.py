#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Produce IDs for vj_m5n_bench --ref, optionally 10x64 logits for teacher_gate. CPU only."""
import argparse
import json
from pathlib import Path
import struct
import numpy as np
from m5n_oracle import Model
from m5n_gguf import GgufCheckpoint
from nano_rslora import load_adapter, verify_header, require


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


def run(model, prompts, output, steps, teacher):
    if not prompts or len({p['id'] for p in prompts}) != len(prompts):
        raise ValueError('empty prompts or duplicate ids')
    if teacher and (len(prompts) != 10 or steps != 64):
        raise ValueError('teacher trace needs exactly 10 prompts and --steps 64')
    if not 1 <= steps <= 64: raise ValueError('steps must be in [1,64]')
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
                token = int(logits.argmax()); predicted.append(token); feed = [token]
                if trace:
                    trace.write(struct.pack('<ii',i,j)); trace.write(logits.tobytes()); truth.append(token)
            ids[p['id']] = predicted
    finally:
        if trace: trace.close()
    if teacher: np.asarray(truth, '<i4').tofile(output/'truth.i32')
    (output/'ids.json').write_text(json.dumps(ids)+'\n')  # completion marker; no partial false PASS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',required=True); p.add_argument('--params',required=True)
    p.add_argument('--adapter-dir',help='omit to produce base control')
    p.add_argument('--scale',type=float,choices=(0.85,1.0),default=0.85)
    p.add_argument('--prompts',required=True,type=Path,help='local pre-encoded JSONL: id, ids, max_new')
    p.add_argument('--out',required=True,type=Path,help='new private directory')
    p.add_argument('--steps',type=int,default=2);p.add_argument('--teacher',action='store_true')
    p.add_argument('--cache-gb',type=float,default=8)
    a=p.parse_args()
    ck=ExactCheckpoint(a.base,a.params,a.adapter_dir,a.scale);m=Model(ck,cache_gb=a.cache_gb,taps=False)
    run(m,[json.loads(s) for s in a.prompts.read_text().splitlines() if s.strip()],a.out,a.steps,a.teacher)

if __name__ == '__main__': main()
