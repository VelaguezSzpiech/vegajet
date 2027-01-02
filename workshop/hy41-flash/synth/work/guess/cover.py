#!/usr/bin/env python3
"""cover.py  How many tokens of real text have an id below N? (hit rate of an early look at the first N rows of the output matrix). CPU only."""
import json, re, sys, glob, collections, numpy as np
try: import regex; R = regex
except ImportError: R = None
J = json.load(open('/srv/dev-bulk/builds/hy41/ref/tencent/tokenizer.json')); V = J['model']['vocab']; M = {tuple(m.split(' ') if isinstance(m, str) else m): i for i, m in enumerate(J['model']['merges'])}
def b2u():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs)))
B = b2u(); memo = {}
def bpe(w):
    if w in memo: return memo[w]
    p = [B[b] for b in w.encode()]
    while len(p) > 1:
        r, i = min((M.get((p[i], p[i+1]), 1 << 30), i) for i in range(len(p) - 1))
        if r == 1 << 30: break
        p[i:i+2] = [p[i] + p[i+1]]
    memo[w] = [V[x] for x in p]; return memo[w]
pat = r"""(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+""" if R else r"""[^\r\n\w]?[^\W\d_]+|\d{1,3}| ?[^\s\w]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+|_"""
pre = [q.get('pattern', {}).get('Regex') for q in J['pre_tokenizer'].get('pretokenizers', [J['pre_tokenizer']]) if q.get('pattern')]
if R and pre: pat = pre[0]
print('pattern from the tokenizer' if R and pre else 'approximate pattern', '| ids below N:')
enc = lambda t: [i for w in (R or re).findall(pat, t) for i in bpe(w if isinstance(w, str) else w[0])]
def text(fs, most=400000): return ''.join(open(f, errors='ignore').read()[:60000] for f in fs)[:most]
P = '/srv/dev/projects/hy41-flash/'
S = {}
log = open(P + 'synth/work/cards/real23speed.log').read()
S['written by the model, real23speed new (110)'] = [int(x) for x in re.search(r'case new: 31 tokens in, out: ([\d ]+)', log)[1].split()]
for n in ('en', 'code'): S[f'reference text draft_{n}'] = np.load(f'/srv/dev-bulk/builds/hy41/ref/golden/exact/draft_{n}/tokens.npy').ravel().astype(int).tolist()
S['long1200 prompt'] = np.fromfile(P + 'core/work/long1200.i32', '<i4').tolist()
S['project notes, English'] = enc(text(sorted(glob.glob(P + '*/work/NOTES.md'))))
S['C++ code'] = enc(text(sorted(glob.glob(P + 'synth/src/core/hy41_*.hpp'))))
S['Python code'] = enc(text(sorted(glob.glob('/usr/lib/python3*/[a-e]*.py'))))
S['English text (licences, docs)'] = enc(text(sorted(glob.glob('/usr/share/common-licenses/*')) + sorted(glob.glob('/usr/share/perl/5*/pod/perlf*.pod'))))
N = (2048, 4096, 8192, 12288, 16384, 20480, 40320)
print(f'{"":46s}{"tokens":>8s}' + ''.join(f'{n:>8d}' for n in N) + '   card 0 / 1 / 2')
for k, t in S.items():
    t = np.array(t); print(f'{k:46s}{len(t):8d}' + ''.join(f'{100*np.mean(t < n):7.1f}%' for n in N) + '   ' + ' / '.join(f'{100*np.mean((t >= a) & (t < b)):.0f}' for a, b in ((0, 40320), (40320, 80576), (80576, 1 << 30))))
print('\nrows sorted by how often they occur in the OTHER texts of this table (unseen ones follow by id):')
print(f'{"":46s}{"tokens":>8s}' + ''.join(f'{n:>8d}' for n in N))
for k, t in S.items():
    c = collections.Counter(); [c.update({x: v / len(o) for x, v in collections.Counter(o).items()}) for q, o in S.items() if q != k and len(o) > 5000]
    rank = {x: i for i, (x, _) in enumerate(sorted(c.items(), key=lambda a: (-a[1], a[0])))}; rest = sorted(set(range(120832)) - set(rank)); rank.update({x: len(rank) + i for i, x in enumerate(rest)})
    r = np.array([rank.get(x, 1 << 30) for x in t]); print(f'{k:46s}{len(t):8d}' + ''.join(f'{100*np.mean(r < n):7.1f}%' for n in N))
