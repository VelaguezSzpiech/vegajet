#!/usr/bin/env python3
"""Turn the log of the Qwen4 lane engine (vj_q4_engine) into a baseline file of format measured_v1.

The log must hold standard output with the "== chats .." blocks. Profiled runs are skipped because they are slower.
Identical runs are repeats: the median run is stored, with the fastest and slowest step beside it. One run gives repeats = 1.

--stages FILE adds what the log alone does not say, for one-chat decode without drafts: {"workload": NAME, "launches": packets per
step, "fences": .., "launches_source": .., "launches_per_stage": {STAGE: n}, "note": .., "merged": {..}}. The stage times come from
the profiled run of the same chats and prompt: a stage whose count is a multiple of the decode steps belongs to decode. Every other
stage is left out, because prefill (wider steps) had a part in it.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.schema import MEASURED_FORMAT, validate_baseline

HEAD = re.compile(r'^== chats (\d+), mtp (\d+), n (\d+), copies (\d+)(, profiled \(slower\))?$')
PREFILL = re.compile(r'^prefill (\d+) tokens in ([\d.]+) ms = ')
DECODE = re.compile(r'^decode (\d+) tokens in ([\d.]+) ms = [\d.]+ tok/s, (\d+) steps, [\d.]+ ms per step, output ([0-9a-f]{16})$')
STAGE = re.compile(r'^\s+([\d.]+) us\s+(\S+) x(\d+)$')
DRAFTS = re.compile(r'^drafts (\d+), accepted (\d+)$')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def parse(text):
    runs = []
    for line in text.splitlines():
        if m := HEAD.match(line):
            runs.append(dict(zip(('chats', 'mtp', 'n', 'copies'), map(int, m.groups()[:4])), profiled=bool(m[5]), stages={}))
        elif m := STAGE.match(line):
            runs[-1]['stages'][m[2]] = (int(m[3]), float(m[1]))
        elif m := PREFILL.match(line):
            runs[-1].update(prompt_tokens=int(m[1]), prefill_ms=float(m[2]))
        elif m := DECODE.match(line):
            runs[-1].update(decoded=int(m[1]), decode_ms=float(m[2]), steps=int(m[3]), output=m[4], drafted=0, accepted=0)
        elif m := DRAFTS.match(line):
            runs[-1].update(drafted=int(m[1]), accepted=int(m[2]))
    if any('output' not in r or 'prefill_ms' not in r for r in runs):
        raise ValueError('the log holds an unfinished run')
    return runs


def add_stages(out, runs, extra):
    wl = out[extra['workload']]
    if (wl['kind'], wl['chats'], wl['mtp'], wl['copies']) != ('decode', 1, 0, 1):
        raise ValueError('stages: only one chat without drafts can be told from prefill')
    [p] = [r for r in runs if r['profiled'] and all(r[k] == wl[k] for k in ('chats', 'mtp', 'copies', 'prompt_tokens'))]
    per, rows = extra['launches_per_stage'], {}
    for stage, (count, us) in p['stages'].items():
        if count % p['steps'] == 0:
            n = count//p['steps']
            rows[stage] = dict(calls=n*per.get(stage, 1), stages=n, total_ms=us/p['steps']/1000, mri_stamped=True)
    if not per.keys() <= rows.keys():
        raise ValueError('stages: unknown name in launches_per_stage')
    wl.update(kernels=rows, launches=extra['launches'], fences=extra['fences'], launches_source=extra['launches_source'],
              kernel_profile=dict(n=p['n'], steps=p['steps'], step_ms=p['decode_ms']/p['steps'], note=extra['note']), merged=extra['merged'])


def workloads(runs):
    groups = {}
    for r in runs:
        if r['profiled']:
            continue
        groups.setdefault(tuple(r[k] for k in ('chats', 'mtp', 'copies', 'n', 'prompt_tokens')), []).append(r)
    out = {}
    for (chats, mtp, copies, n, prompt), same in groups.items():
        name = f'c{chats}_mtp{mtp}_x{copies}_n{n}_p{prompt}'
        if len({r['output'] for r in same}) > 1:
            raise ValueError(f'{name}: repeats gave different output tokens')
        for kind in ('decode', 'prefill'):
            def step(r):
                return r['decode_ms']*copies/r['steps'] if kind == 'decode' else r['prefill_ms']*copies/prompt
            order = sorted(same, key=step)
            r = order[(len(order) - 1)//2]
            wl = dict(kind=kind, chats=chats, mtp=mtp, copies=copies, n=n, prompt_tokens=prompt, repeats=len(same),
                      step_ms=step(r), step_ms_min=step(order[0]), step_ms_max=step(order[-1]), kernels={})
            if kind == 'decode':
                wl.update(scope='step', wall_ms=r['decode_ms'], accepted_tokens=r['decoded']/r['steps'],
                          tok_s=r['decoded']*1000/r['decode_ms'], **{k: r[k] for k in ('decoded', 'steps', 'drafted', 'accepted')})
            else:
                wl.update(scope='token', wall_ms=r['prefill_ms'], accepted_tokens=1, tok_s=prompt*1000/r['prefill_ms'])
            out[f'{kind}_{name}'] = wl
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--log', type=Path, required=True)
    p.add_argument('--command', required=True, help='exact command line that produced the log')
    p.add_argument('--engine', type=Path, required=True)
    p.add_argument('--kernels', type=Path, required=True, help='folder with the .hsaco files of the run')
    p.add_argument('--weights-sums', type=Path, required=True, help='SHA256SUMS of the weights')
    p.add_argument('--model', required=True, help='sealed model spec id')
    p.add_argument('--hw', default='3x_mi50_gfx906')
    p.add_argument('--stages', type=Path, help='see above')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    raw = a.log.read_bytes()
    runs = parse(raw.decode())
    work = workloads(runs)
    if a.stages:
        add_stages(work, runs, json.loads(a.stages.read_text()))
    sums = dict(reversed(line.split(maxsplit=1)) for line in a.weights_sums.read_text().splitlines() if line.strip())
    base = dict(
        schema_version=1, spec_type='baselines', format=MEASURED_FORMAT, spec_id=a.out.stem, hw_id=a.hw, model_id=a.model, tp=3,
        evidence=dict(command=a.command, log=str(a.log.resolve()), log_sha256=hashlib.sha256(raw).hexdigest(),
                      engine_sha256=sha(a.engine), kernels_sha256={f.name: sha(f) for f in sorted([*a.kernels.glob('*.hsaco'), *a.kernels.glob('*.co')])},
                      weights_sha256={name.lstrip('*'): digest for name, digest in sums.items()}),
        workloads=work)
    validate_baseline(base)
    a.out.write_text(json.dumps(base, indent=2, sort_keys=True) + '\n')
    print(f"{a.out}: {len(base['workloads'])} workloads")


if __name__ == '__main__':
    main()
