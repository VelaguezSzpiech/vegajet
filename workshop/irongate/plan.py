#!/usr/bin/env python3
"""What one token must cost on this hardware, from the weights of ANY model (GGUF or safetensors headers). No model names, no tuning per model.
  python3 plan.py MODEL_DIR [--rows N] [--int8] [--measured MS] [--top N]
Per matrix and card: us = launch + bytes/rate + unpacking + further rows; constants from the card measurements (kernel_model.py), hardware in HARDWARE.
Experts count with used/total; with several rows every row is assumed to use other experts (upper bound). Every matrix is one launch and is split evenly over the cards.
NOT included: attention over the context, exchange between cards, norms, host work, waiting, expert data coming from RAM. So this is the time of the matrices, not of the step.
'?' = this format was never timed on its own; its unpacking is taken from Q5_K and is an ESTIMATE."""
import argparse
import re
import sys
from pathlib import Path

import gguf
sys.path.insert(0, '/srv/dev/projects/ds41-iq1m/gate/math_engine')
from engine import general, kernel_model  # noqa: E402

HARDWARE = dict(name='3 x MI50', cards=3)
SKIP = re.compile(r'token_embd|embed_tokens|per_layer_token|nextn|mtp|engram.*embd|mmproj|vision', re.I)
PLAIN = general.PLAIN


def used_total(meta):
    def find(*names):
        return next((v for k, v in meta.items() for n in names if k.split('.')[-1] == n and isinstance(v, int)), 0)
    return find('expert_used_count', 'num_experts_per_tok'), find('expert_count', 'n_routed_experts', 'num_experts')


def plan(path, rows=1, arith='fp32'):
    tensors, meta = gguf.read(path)
    used, total = used_total(meta)
    fit, cards, blocks = kernel_model.load(), HARDWARE['cards'], {}
    for name, shape, fmt, size in tensors:
        if len(shape) < 2 or min(shape[:2]) < 32 or SKIP.search(name):
            continue
        expert = bool(re.search(r'_exps|experts\.\d+\.', name))
        if expert and not (used and total):
            raise ValueError('expert matrices, but the header does not say how many are used')
        part = used/total if expert else 1.0
        if expert and 'experts.' in name:
            launches = part/used        # one file entry per expert, one launch for all
        else:
            launches = 1
        w = part/cards
        for d in shape:
            w *= d
        b = size*part/cards
        guess = False
        if fmt in fit['speed']:
            us = general.law(dict(launches=launches, bytes=b*rows, weights=w, format=fmt, rows=rows), fit)[0]
        else:
            guess = fmt not in PLAIN+kernel_model.PACKED
            reads = rows if expert else 1   # rows choose different experts
            law = dict(launches=launches, bytes=b*reads, weights=w*(rows if expert else 1), rows=1 if expert else rows, arith=arith, format='Q8_0' if fmt in PLAIN else 'Q5_K')
            us = kernel_model.dense_us(law, fit['dense'])
        key = re.sub(r'\d+', '#', name), fmt
        x = blocks.setdefault(key, dict(us=0.0, bytes=0.0, launches=0.0, guess=guess))
        x['us'] += us
        x['bytes'] += b*(rows if expert else 1)
        x['launches'] += launches
    return blocks


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('model'), a.add_argument('--rows', type=int, default=1), a.add_argument('--measured', type=float), a.add_argument('--int8', action='store_true', help='kernels with int8 dot products; default FP32'), a.add_argument('--top', type=int, default=12)
    a = a.parse_args()
    b = plan(Path(a.model), a.rows, 'int8' if a.int8 else 'fp32')
    us, size = sum(x['us'] for x in b.values()), sum(x['bytes'] for x in b.values())
    print(f'{HARDWARE["name"]}, {a.rows} row(s): {3*size/1e9:.2f} GB read per step; matrices {us/1e3:.2f} ms, of it reading {size*kernel_model.load()['dense'][1]/1e3:.2f} ms, '
          f'launches {kernel_model.load()['dense'][0]*sum(x["launches"] for x in b.values())/1e3:.2f} ms; estimated formats {100*sum(x["us"] for x in b.values() if x["guess"])/us:.0f} % of the time')
    if a.measured:
        print(f'measured step {a.measured:.2f} ms: {a.measured-us/1e3:+.2f} ms is not explained by the matrices')
    for (n, f), x in sorted(b.items(), key=lambda t: -t[1]['us'])[:a.top]:
        print(f'{x["us"]:8.0f} us  {x["bytes"]/1e6:8.1f} MB/card  {x["launches"]:4.0f} launches  {f}{"?" if x["guess"] else ""}  {n}')


if __name__ == '__main__':
    main()
