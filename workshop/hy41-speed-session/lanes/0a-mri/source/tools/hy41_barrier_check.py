#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_barrier_check.py FILE.hsaco..   Barriers in the built gfx9 code of a kernel.
For every kernel: (1) at each s_barrier the exec mask is the full mask of the wave on every path (tracked through all scalar registers, anything not
understood counts as partly masked); (2) no s_barrier lies in a loop; (3) lists each branch after which the number of barriers still to come differs:
these decide who leaves early, and their condition must be the same for all waves of the group (s_cbranch on a value from v_readfirstlane).
It knows nothing about the values themselves: that all waves read the same word is for the reader of the source. Exit 1 if (1) or (2) fails or a branch
of (3) is a vector branch."""
import os, re, subprocess, sys
OD = '/opt/rocm-6.4.1/llvm/bin/llvm-objdump'

def regs(op):
    m = re.fullmatch(r's\[(\d+):(\d+)\]', op)
    if m: return set(range(int(m[1]), int(m[2])+1))
    m = re.fullmatch(r's(\d+)', op)
    return {int(m[1])} if m else {106, 107} if op == 'vcc' else {106} if op == 'vcc_lo' else {107} if op == 'vcc_hi' else set()

# What is known about a mask: FULL, or the set of register pairs r with (mask | r) = full. A loop whose lanes leave one by one keeps such a pair: it starts
# with 0, only grows (s_or r, x, r), exec loses the same lanes (s_andn2 exec, exec, r), and after the loop s_or exec, exec, r is full again.
FULL = None
meet = lambda a, b: b if a is FULL else a if b is FULL else a & b
def meet_state(x, y): return meet(x[0], y[0]), {k: meet(x[1][k], y[1][k]) for k in x[1].keys() & y[1].keys()}

def step(state, name, ops):
    """state: (exec, {first register of a pair: what is known about it}); a pair that is not listed is unknown"""
    ex, held = state; none = frozenset()
    if not ops or name.startswith(('s_cbranch', 's_branch', 's_barrier', 's_waitcnt', 's_cmp', 's_bitcmp', 's_nop', 's_endpgm', 's_store', 's_dcache', 's_sleep', 's_setreg')): return state
    pair = lambda o: min(regs(o)) if len(regs(o)) == 2 else None
    val = lambda o: ex if o == 'exec' else FULL if o == '-1' else held.get(pair(o), none)
    def write(rs, ex, held, grows=None):
        gone = {h for r in rs for h in (r, r-1)} - {grows}
        cut = lambda v: v if v is FULL else v - gone
        return cut(ex), {k: cut(v) for k, v in held.items() if k not in gone and k != grows}
    def union(a, b): return FULL if a is FULL or b is FULL else a | b
    d = ops[0]
    if name.endswith('_saveexec_b64'):
        was = ex; src = val(ops[1])
        if name == 's_andn2_saveexec_b64' and ex is not FULL and pair(ops[1]) in ex:      # else part: src | exec is full; now d = old exec, exec = src & ~old exec: together full again
            _, held = write(regs(d), was, held); return frozenset([pair(d)]), held
        new = union(was, src) if name == 's_or_saveexec_b64' else FULL if name == 's_and_saveexec_b64' and was is FULL and src is FULL else none
        e, held = write(regs(d), was, held); held[pair(d)] = e
        return write(regs(d), new, {})[0], held
    if name == 's_mov_b64':
        v = val(ops[1])
        if d == 'exec': return v, held
        e, held = write(regs(d), ex, held)
        held[pair(d)] = write(regs(d), v, {})[0]; return e, held
    if d in ('exec', 'exec_lo', 'exec_hi'):
        if name == 's_or_b64' and d == 'exec':
            o = [x for x in ops[1:] if x != 'exec']
            if len(o) == 1 and ex is not FULL and pair(o[0]) in ex: return FULL, held
            return union(val(ops[1]), val(ops[2])), held
        if name == 's_andn2_b64' and d == ops[1] == 'exec' and pair(ops[2]) is not None:
            r = pair(ops[2]); return (frozenset([r]) if ex is FULL or r in ex else none), held
        return none, held
    if name == 's_xor_b64' and pair(d) is not None and 'exec' in ops[1:]:      # d = exec ^ m, so exec | d holds all of m
        whole = val([x for x in ops[1:] if x != 'exec'][0]) is FULL if ops[1] != ops[2] else False
        ex, held = write(regs(d), ex, held)
        return (ex if ex is FULL or not whole else ex | {pair(d)}), held
    w = regs(d)
    if name.startswith(('v_add_co', 'v_addc_co', 'v_sub_co', 'v_subb_co', 'v_subrev_co', 'v_subbrev_co', 'v_div_scale', 'v_mad_u64', 'v_mad_i64')) and len(ops) > 1: w = w | regs(ops[1])
    if name.startswith('v_cmpx'): ex = none
    return write(w, ex, held, pair(d) if name == 's_or_b64' and d in ops[1:] else None)

def check(path):
    bad = 0; body = {}; cur = None
    for l in subprocess.run([OD, '-d', '--no-show-raw-insn', path], capture_output=True, text=True, check=True).stdout.splitlines():
        m = re.match(r'[0-9a-f]+ <(\S+)>:', l)
        if m: cur = body.setdefault(m[1], []); continue
        m = re.match(r'\s+(\S+)\s*(.*?)\s*// ([0-9A-F]+):(?:.*<\S+\+0x([0-9a-f]+)>)?', l)
        if m and cur is not None: cur.append((int(m[3], 16), m[1], [x.strip() for x in m[2].split(',')] if m[2] else [], m[4]))
    for k, ins in body.items():
        base = ins[0][0]; at = {a-base: i for i, (a, *_ ) in enumerate(ins)}; nxt = []
        for i, (a, n, ops, t) in enumerate(ins):
            j = at[int(t or '0', 16)] if n.startswith(('s_branch', 's_cbranch')) else None
            nxt.append([] if n == 's_endpgm' else [j] if n == 's_branch' else [i+1, j] if j is not None else [i+1] if i+1 < len(ins) else [])
        st = {0: (FULL, {})}; todo = [0]; every = nxt; nxt = [[] for _ in ins]
        while todo:
            i = todo.pop(); out = step(st[i], ins[i][1], ins[i][2])
            nxt[i] = every[i]
            if st[i][0] is FULL and ins[i][1] in ('s_cbranch_execz', 's_cbranch_execnz'): nxt[i] = [every[i][ins[i][1] == 's_cbranch_execnz']]   # the full mask is not empty
            for j in nxt[i]:
                new = out if j not in st else meet_state(st[j], out)
                if st.get(j) != new: st[j] = new; todo.append(j)
        bars = [i for i in st if ins[i][1] == 's_barrier']; masked = [i for i in bars if st[i][0] is not FULL]
        def reach(i):
            seen = set(); q = list(nxt[i])
            while q:
                x = q.pop()
                if x not in seen: seen.add(x); q += nxt[x]
            return seen
        loops = [i for i in bars if i in reach(i)]
        # numbers of barriers that can still follow, for branches; loops without barriers do not change them
        cnt = {i: set() for i in st}; todo = [i for i in st if not nxt[i]]
        for i in todo: cnt[i] = {0}
        prev = {i: [] for i in st}
        for i in st:
            for j in nxt[i]: prev[j].append(i)
        while todo and not loops:
            j = todo.pop()
            for i in prev[j]:
                new = cnt[i] | {c+(ins[i][1] == 's_barrier') for c in cnt[j]}
                if new != cnt[i]: cnt[i] = new; todo.append(i)
        decide = [i for i in st if len(nxt[i]) == 2 and cnt[nxt[i][0]] != cnt[nxt[i][1]]]
        vector = [i for i in decide if 'exec' in ins[i][1] or 'vcc' in ins[i][1]]
        print(f'{k}: {len(ins)} instructions, {len(bars)} barriers, partly masked {len(masked)}, in a loop {len(loops)}, branches that decide who leaves: {len(decide)}, of these by a vector condition {len(vector)}')
        for i in sorted(decide): print('  at %#x: %s | %s' % (ins[i][0]-base, ' ; '.join(n+' '+','.join(o) for _, n, o, _ in ins[max(0, i-3):i+1]), 'barriers still to come %s or %s' % tuple(sorted(cnt[x]) for x in nxt[i])))
        for i in masked: print('  MASKED at %#x' % (ins[i][0]-base))
        bad += bool(masked or loops or vector)
    return bad
def selftest():
    ok = lambda prog: (lambda st: [st := step(st, n, o) for n, o in prog][-1][0] is FULL)((FULL, {}))
    assert ok([('s_and_saveexec_b64', ['s[2:3]', 'vcc']), ('s_or_b64', ['exec', 'exec', 's[2:3]'])])
    assert not ok([('s_and_saveexec_b64', ['s[2:3]', 'vcc'])])
    assert not ok([('s_and_saveexec_b64', ['s[2:3]', 'vcc']), ('s_mov_b32', ['s3', '0']), ('s_or_b64', ['exec', 'exec', 's[2:3]'])])
    assert ok([('s_and_saveexec_b64', ['s[2:3]', 'vcc']), ('s_xor_b64', ['s[8:9]', 'exec', 's[2:3]']), ('s_or_b64', ['exec', 'exec', 's[8:9]'])])
    assert not ok([('s_and_saveexec_b64', ['s[2:3]', 'vcc']), ('s_xor_b64', ['s[8:9]', 'exec', 's[6:7]']), ('s_or_b64', ['exec', 'exec', 's[8:9]'])])
    half = [('s_and_saveexec_b64', ['s[2:3]', 'vcc']), ('s_xor_b64', ['s[2:3]', 'exec', 's[2:3]'])]
    for d in ('s[2:3]', 's[6:7]'):
        other = [('s_andn2_saveexec_b64', [d, 's[2:3]'])]; end = [('s_or_b64', ['exec', 'exec', d])]
        assert ok(half+other+end) and not ok(half+other) and not ok(half[:1]+other+end) and not ok(half+other+[('s_mov_b32', ['s' + d[2], '0'])]+end)
    assert not ok(half+[('s_andn2_saveexec_b64', ['s[6:7]', 's[2:3]']), ('s_or_b64', ['exec', 'exec', 's[2:3]'])]) and not ok(half+[('s_mov_b32', ['s3', '0']), ('s_andn2_saveexec_b64', ['s[2:3]', 's[2:3]']), ('s_or_b64', ['exec', 'exec', 's[2:3]'])])
    loop = [('s_mov_b64', ['s[4:5]', '0']), ('s_or_b64', ['s[4:5]', 'vcc', 's[4:5]']), ('s_andn2_b64', ['exec', 'exec', 's[4:5]'])]
    assert ok(loop+[('s_or_b64', ['exec', 'exec', 's[4:5]'])]) and not ok(loop)
    assert not ok(loop+[('s_and_b64', ['s[4:5]', 's[4:5]', 'vcc']), ('s_or_b64', ['exec', 'exec', 's[4:5]'])])
if __name__ == '__main__':
    selftest()
    r = [(p, check(p)) for p in sys.argv[1:]]; print('FAIL ' + ' '.join(os.path.basename(p) for p, b in r if b) if any(b for _, b in r) else 'PASS'); sys.exit(any(b for _, b in r))
