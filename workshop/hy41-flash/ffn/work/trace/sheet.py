#!/usr/bin/env python3
"""sheet.py TRACE LISTS [--old TRACE LISTS] [POS:LEN ...]   whole-step sheet of a stamped prefill, any way, 64 or 128 rows; --old: last column = time of a block minus its time in that older trace. TRACE from the cards (B S L E lines), LISTS the dry run of the same build (D lines).
Every microsecond of a batch belongs to one block on every card; mean of the three cards, so the blocks add up to the batch (checked).
Time MEASURED minus the stamps (stamped against the two plain passes of the same batches, spread evenly over the launches). Floors DERIVED: 842 GB/s, 6.624 G sums a ms a card (3840 lanes, 1725 MHz), link 6.85 GB/s."""
import collections, re, struct, sys
import numpy as np
BW, MAC, LINK = 842e3, 3840 * 1725., 6850.; N = VEC = 0      # N rows of a batch, from the trace; VEC bytes of one vector set on a link, lines of 64 with 60 of data
D, L, B, S, E = {}, collections.defaultdict(list), {}, collections.defaultdict(list), {}; KEEP = set()      # KEEP: (position, layer) whose plan keeps the tile groups of the two halves of 128 rows
KNOWN = re.compile(r'vj_hy41_pre_((up|down)_iq\w+?_v[79]_t[1248]|begin|site_(mix|out|norm|part)(_v2)?|site|diag|gemm_(q8|q8_multi|f32|bf16)|query(_s)?|index_store(_s)?|router(_v2|_s)|plan(_v2|_s|_mix|_keep)|turn|score_v2|attend_(sparse|window|window32)|'
                   r'values_v2|vals_(sparse|wparts)|same_vals_(sparse|window)|gate|act|act_all|gather(_all)?|combine(_v2)?|engram_(rows|apply)|relay_(tx|rx)|head_last|argmax)$')
def load(trace, lists):
    """one trace and its lists; a kernel whose sums and bytes this file does not know is refused, not counted as zero"""
    global N, VEC
    for x in (D, L, B, S, E, KEEP): x.clear()
    for f, kinds in ((lists, 'D'), (trace, 'LBSE')):
        for l in open(f):
            if l[0] not in kinds: continue
            if l[0] == 'D': q = l.rstrip('\n').split(' ', 9); r = q[9].rsplit(' ', 1); D[int(q[1]), int(q[2]), int(q[3])] = (*r[0].split('|', 1), int(q[4]), q[8], r[1])
            elif l[0] == 'L': q = l.rstrip('\n').split(' ', 8); L[int(q[1]), int(q[2])].append((int(q[3]), int(q[4]), int(q[5]), int(q[6]) / 25., int(q[7]) / 25., *q[8].split('|', 1)))
            elif l[0] == 'B': q = l.split(); B[int(q[1]), int(q[2])] = (int(q[3]), float(q[4]))
            elif l[0] == 'S': q = l.split(); S[int(q[1]), int(q[2])].append((float(q[4]), float(q[5])))
            else: q = l.split(); E[int(q[1]), int(q[2])] = np.array(q[3:], int).reshape(-1, 16)
    KEEP.update((p, v[2]) for (p, c, i), v in D.items() if v[0] == 'vj_hy41_pre_plan_keep')
    N = {len(x) for x in E.values()}; assert len(N) == 1, N; N = N.pop(); VEC = -(-N * 3072 * 2 // 60) * 64
    odd = sorted({x[5] for v in L.values() for x in v if not KNOWN.match(x[5])}); assert not odd, ('kernels not known to sheet.py', odd)
def u32(ka, at, n=1): return struct.unpack_from('<%dI' % n, bytes.fromhex(ka), at)
def tiles(pos, layer):
    """tiles of 8 4 2 1, experts asked for, pairs of token and expert in each class; plan_keep (vj_hy41_prefill_rows128.hip): the last 1 or 2 tokens of an expert in each half of 64 rows go to tiles of 2 and 1, all others to 8 and 4"""
    ids = E[pos, layer]; n = np.bincount(ids.ravel(), minlength=512)
    if (pos, layer) in KEEP:
        assert N == 128; h = [np.bincount(x.ravel(), minlength=512) for x in (ids[:64], ids[64:])]; b = sum(np.where((x % 8 == 1) | (x % 8 == 2), x % 8, 0) for x in h); a = n - b; r = a % 8
        t = [int((a // 8).sum() + (r > 4).sum()), int(((r > 0) & (r < 5)).sum()), int((b // 2).sum()), int((b % 2).sum())]; p = [int((a // 8 * 8).sum() + r[r > 4].sum()), int(r[(r > 0) & (r < 5)].sum()), 2 * t[2], t[3]]
    else:
        r = n % 8; t = [int((n // 8).sum() + (r > 4).sum()), int(((r > 2) & (r < 5)).sum()), int((r == 2).sum()), int((r == 1).sum())]; p = [int((n // 8 * 8).sum() + r[r > 4].sum()), int(r[(r > 2) & (r < 5)].sum()), 2 * t[2], t[3]]
    assert sum(p) == ids.size; return t, int((n > 0).sum()), p
def floors(pos, k, layer, ex, ka):
    """bytes, sums, link bytes of one launch (experts: weights of every asked expert once, set on the launch of the class with tiles of 8)"""
    e = [(x[0], int(x[1:])) for x in ex.split(',')] if ex != '-' else []; pairs = N * 16
    if 'relay' in k: return 0, 0, 0
    if m := re.match(r'vj_hy41_pre_(up|down)_.*_t(\d)$', k):
        gs, us, nt, _ = u32(ka, 64, 4); up = struct.unpack_from('<Q', bytes.fromhex(ka), 8)[0]; t, used, p = tiles(pos, layer); c = {8: 0, 4: 1, 2: 2, 1: 3}[int(m[2])]
        p = p[c]; s = 2 if up and m[1] == 'up' else 1
        w = used * (gs + (us if s == 2 else 0)) if c == 0 else 0; return w + p * 4 * (1536 + 512 * s), p * s * 512 * 1536, 0
    if k.startswith('vj_hy41_pre_gather'): return pairs * 1536 * 4 + N * 1536 * 4, 0, 0
    if k == 'vj_hy41_pre_act_all': return pairs * 512 * 12, 0, 0
    if k.startswith('vj_hy41_pre_combine'): return pairs * 1536 * 4 + N * 1536 * 4, pairs * 1536, 0
    if 'site' in k and len(e) > 2 and e[1] == ('w', 24): e = e[2:]                                     # its own notes between groups, no result
    if re.search('gemm|diag|vals', k) or ('values_v2' in k and len(e) == 6): e = e[:-2]      # scratch and counters; values_v2 with one piece has none
    b = sum(n for _, n in e); s = 0; h = bytes.fromhex(ka)
    if k == 'vj_hy41_pre_diag':
        rows = u32(ka, 88, 4); cols, xc, g, mats, n, _ = u32(ka, 184, 6); s = sum(rows[:n]) * cols * g * 32
    elif k.startswith('vj_hy41_pre_gemm_q8_multi'): rows = u32(ka, 72, 3); cols, g, st, ch, chs, n = u32(ka, 96, 6); s = sum(rows[:n]) * cols * g * 32
    elif 'gemm' in k: cols, rows, g = u32(ka, 40, 3); s = cols * rows * g * 32
    elif 'score' in k or 'attend_' in k: pos_, nh, W, sp = u32(ka, 56, 4); s = nh * 576 * sum(pos + i + 1 if sp else min(512, pos + i + 1) for i in range(N))
    elif 'vals' in k or 'values_v2' in k: pos_, nh, W, sp = u32(ka, 48, 4); s = nh * 512 * sum(pos + i + 1 if sp else min(512, pos + i + 1) for i in range(N))
    return b, s, 0
def offsets(st, en):
    """clock of card c minus clock of card 0, from exchanges: nobody is through before the last card has started plus one vector on the x8 link"""
    o = [0., 0., 0.]; w = [0., 0., 0.]; T = 2 * VEC / LINK
    for c in (1, 2):
        lo, hi = max(st[c] + T - en[0]), min(en[c] - st[0] - T); o[c] = (lo + hi) / 2; w[c] = (hi - lo) / 2
    return o, w
def window(a, n, old=None, show=True):
    say = __builtins__.print; P = [p for p in range(a, a + n, N) if (1, p) in B]; acc = collections.defaultdict(lambda: np.zeros((3, 6))); cls = collections.defaultdict(lambda: np.zeros(3)); tot = plain = stam = 0; unc = []; who = np.zeros((3, 3)); ntile = np.zeros(4)
    for p in P:
        assert B[1, p][0] == 1 and B[0, p][0] == B[2, p][0] == 0; base = (B[0, p][1] + B[2, p][1]) / 2; full = B[1, p][1]; plain += base; stam += full
        for l in {l for q, l in E if q == p}: ntile += tiles(p, l)[0]
        nl = [len(L[p, c]) for c in range(3)]; cost = (full - base) / max(nl)
        rel = [[i for i, x in enumerate(L[p, c]) if x[5] == 'vj_hy41_pre_relay_tx'] for c in range(3)]; assert len({len(r) for r in rel}) == 1
        late = [{} for _ in range(3)]
        for seg in sorted({x[0] for x in L[p, 0]}):
            ks = [k for k in range(len(rel[0])) if L[p, 0][rel[0][k]][0] == seg]
            if not ks: continue
            st, en = [np.array([L[p, c][rel[c][k]][3] for k in ks]) for c in range(3)], [np.array([L[p, c][rel[c][k] + 1][4] for k in ks]) for c in range(3)]
            o, w = offsets(st, en); unc.append(max(w)); assert min(w[1:]) >= 0, ('clocks do not fit', p, seg, o, w)
            for j, k in enumerate(ks):
                s = [st[c][j] - o[c] for c in range(3)]; last = int(np.argmax(s))
                for c in range(3): late[c][rel[c][k]] = (max(0., min(s[last] - s[c], en[c][j] - st[c][j])), last)
        for c in range(3):
            x = L[p, c]; inside = 0.; tail = 0.
            for i, (seg, li, layer, t0, t1, k, what) in enumerate(x):
                dk, dw, dl, ex, ka = D[p, c, li]; assert (dk, dw) == (k, what), (p, c, li, dk, k); d = t1 - t0; inside += d
                if 'relay' in k:
                    if i in late[c]: tail, last = late[c][i]
                    wt = min(tail, d); tail -= wt; who[c][last] += wt; acc['waiting for another card'][c] += (0, wt, 0, 0, 0, 0)
                    fl = 2 * VEC / LINK if 'rx' in k else 0; acc['exchange (send, add, receive)'][c] += (1, d - wt - cost, 0, 0, fl, fl); continue
                b, s, _ = floors(p, k, layer, ex, ka); fb, fs = b / BW, s / MAC
                name = what + (' sparse' if what == 'latents' and u32(ka, 60)[0] else ''); acc[name][c] += (1, d - cost, fb, fs, 0, 0); cls[k][:] += (c == 0, (d - cost) / 3, 0)
            # host, segment changes, traced ids: the batch as the host sees it minus everything between two stamps
            acc['between lists, start and end'][c] += (0, full - inside - (full - base) + cost * len(x), 0, 0, 0, 0)
        tot += base
    n = len(P) * N; print = say if show else (lambda *x: None); print(f'\n== positions {a} to {a + n - 1}, {len(P)} batches: plain {plain / n:.1f} us a token, stamped {stam / n:.1f}, stamps {(stam - plain) / n:.1f}, clocks known to +-{max(unc):.1f} us')
    if old: print('  NOTE on "before" and "diff": ' + {'trace64a': 'trace64a ran fullwide, other sums in products and latents: diff is not a pure gain', 'trace64b': 'trace64b ran way 26 (bundle) with 64 rows, the same sums'}.get(OLD, 'older trace ' + OLD) + ('' if OLDN == N else f'; n and us/lch belong to a batch of {N} rows here, {OLDN} there'))
    rows = []
    for name, v in acc.items():
        m = v.mean(0) / n; fl = m[4] if m[4] else 0; rows.append((name, v[0][0] / len(P), v[:, 1] / n, m[1], m[2], m[3], fl))
    # floor of a block: the larger of bytes and sums over the whole block
    out = [(nm, k, c, t, fb, fs, max(fb, fs, fl)) for nm, k, c, t, fb, fs, fl in rows]; out.sort(key=lambda r: -(r[3] - r[6]))
    print('  %-34s %5s %8s %8s %8s %8s %8s %8s | %7s %7s %7s%s' % ('block (us a token)', 'n', 'time', 'bytes', 'sums', 'floor', 'gap', 'us/lch', 'card 0', 'card 1', 'card 2', ' |  before    diff' if old else ''))
    was = lambda nm: ' | %7.1f %+7.1f' % (old.get(nm, 0.), {r[0]: r[3] for r in out}.get(nm, 0.) - old.get(nm, 0.)) if old else ''
    for nm, k, c, t, fb, fs, fl in out: print('  %-34s %5.0f %8.1f %8.1f %8.1f %8.1f %8.1f %8.1f | %7.1f %7.1f %7.1f' % (nm, k, t, fb, fs, fl, t - fl, t * N / k if k else 0, *c) + was(nm) + ('   FLOOR ABOVE TIME' if fl > t else ''))
    for nm in sorted(set(old or ()) - {r[0] for r in out}): print('  %-34s %5.0f %8.1f %68s' % (nm + ' (gone)', 0, 0, '') + was(nm))
    s = sum(r[3] for r in out); print('  %-34s %5.0f %8.1f %17s %8.1f %8.1f' % ('sum', sum(r[1] for r in out), s, '', sum(r[6] for r in out), s - sum(r[6] for r in out)) + (' %27s | %7.1f %+7.1f' % ('', sum(old.values()), s - sum(old.values())) if old else '')); assert abs(s - plain / n) < .1, 'blocks do not add up'
    print('  waiting, us a token, row waits for column:', ' | '.join(f'card {c}: ' + ' '.join('%.1f' % (x / n) for x in who[c]) for c in range(3)))
    print('  tiles of 8 4 2 1 a batch:', ' '.join('%.0f' % (x / len(P)) for x in ntile)); print('  expert launches:', ', '.join(f'{k[12:]} {v[0] / len(P):.0f} x {v[1] / v[0]:.0f} us' for k, v in sorted(cls.items()) if re.search('_(up|down)_', k)))
    return out
if __name__ == '__main__':
    a = sys.argv[1:]; before = {}; old = None
    if '--old' in a: i = a.index('--old'); old = a[i + 1:i + 3]; del a[i:i + 3]
    W = a[2:] or ['0:384', '1536:384']; W = [tuple(map(int, w.split(':'))) for w in W]
    if old: OLD = next((x for x in ('trace64a', 'trace64b') if x in old[0]), old[0]); load(*old); OLDN = N; before = {w: {r[0]: r[3] for r in window(*w, show=False)} for w in W}
    load(*a[:2])
    for w in W: window(*w, old=before.get(w))
