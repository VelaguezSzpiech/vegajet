#!/usr/bin/env python3
"""Compare a real draft-loop timeline TSV against clmega/work/traces/mega8-trace-p1200.tsv
using clmri/src/tools/vj_step_crit.py and vj_step_budget.py group definitions."""
import re, subprocess, sys
from collections import Counter
from pathlib import Path

R = Path('/srv/dev/projects/ds41-iq1m')
CRIT = R / 'clmri/src/tools/vj_step_crit.py'
sys.path.insert(0, str(R / 'clmri/src/tools'))
import vj_step_budget as b

def parse_crit(tsv: Path, rows: int, arm: int):
    cmd = [sys.executable, str(CRIT), str(tsv), str(rows), '--arm', str(arm), '--top', '1000', '--pairs']
    out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
    m = re.search(r'steps=(\d+) step=(\d+) us', out)
    if not m:
        return None, out
    steps, wall = int(m[1]), int(m[2])
    groups = Counter()
    detail = Counter()
    for val, lbl in re.findall(r'^\s*([\d.]+) us\s+[\d.]+%\s+(.+)$', out, re.M):
        v = float(val); w = lbl.split()
        if lbl.startswith('parallel launch '):
            g = 'overlap'
        elif w[0] == 'flag':
            g = 'copy/pub/wait'
        elif w[0] == 'gap':
            g = 'CSA/rest'
        elif w[0] == 'host:':
            g = 'host'
        else:
            sym = w[2] if w[0] == 'kernel' else w[0]
            g = next((k for k, p in b.GROUPS.items() if sym.startswith(p)), 'other')
        groups[g] += v
        detail[(g, lbl)] += v
    groups['total'] = wall
    return (steps, wall, groups, detail), out

def main():
    if len(sys.argv) < 2:
        print("usage: compare_trace_to_mega8.py SPEC_TRACE.tsv [ROWS=6] [ARM=1]")
        sys.exit(2)
    spec_tsv = Path(sys.argv[1])
    rows = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    arm = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    ref_tsv = R / 'clmega/work/traces/mega8-trace-p1200.tsv'

    ref, ref_raw = parse_crit(ref_tsv, rows, 2)
    spc, spc_raw = parse_crit(spec_tsv, rows, arm)
    if not ref or not spc:
        print("REF:\n", ref_raw[:1500])
        print("SPEC:\n", spc_raw[:1500])
        sys.exit(1)

    r_steps, r_wall, rg, rd = ref
    s_steps, s_wall, sg, sd = spc
    order = ['dense', 'GU', 'Down', 'state', 'overlap', 'host', 'router', 'copy/pub/wait', 'CSA/rest', 'other', 'total']
    print(f"=== BLOCK-BY-BLOCK CRITICAL PATH COMPARISON (rows={rows}) ===")
    print(f"  REF  = mega8-trace-p1200 arm=2 (steps={r_steps}, wall={r_wall/1000:.3f} ms)")
    print(f"  SPEC = {spec_tsv.name} arm={arm} (steps={s_steps}, wall={s_wall/1000:.3f} ms)")
    print(f"{'block':16s} | {'mega8 (ms)':>10s} | {'spec (ms)':>10s} | {'delta (ms)':>10s}")
    print("-" * 56)
    for k in order:
        if k == 'other' and rg[k] == 0 and sg[k] == 0: continue
        rv, sv = rg[k]/1000.0, sg[k]/1000.0
        print(f"{k:16s} | {rv:10.3f} | {sv:10.3f} | {sv-rv:+10.3f}")

    print("\n=== TOP POSITIVE DELTAS (SPEC - MEGA8) BY CRITICAL-PATH ITEM ===")
    keys = set(rd.keys()) | set(sd.keys())
    diffs = sorted([(sd[k] - rd[k], k, rd[k], sd[k]) for k in keys], reverse=True)
    for d, (g, lbl), rv, sv in diffs[:20]:
        if abs(d) < 30.0: continue
        print(f"  {d/1000:+7.3f} ms | [{g:13s}] {lbl:42s} | mega8={rv/1000:6.3f} -> spec={sv/1000:6.3f}")

    print("\n=== TOP NEGATIVE DELTAS (SPEC FASTER THAN MEGA8) ===")
    for d, (g, lbl), rv, sv in diffs[-10:]:
        if d > -30.0: continue
        print(f"  {d/1000:+7.3f} ms | [{g:13s}] {lbl:42s} | mega8={rv/1000:6.3f} -> spec={sv/1000:6.3f}")

if __name__ == '__main__':
    main()
