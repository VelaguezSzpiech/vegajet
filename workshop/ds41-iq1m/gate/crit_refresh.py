#!/usr/bin/env python3
"""crit_refresh.py TRACE.tsv POS COMMIT [ARM [CLEAN_M1_MS CLEAN_M6_MS]]: write the critical path of a new step trace (one row and six rows) to math_engine/catalogs/critpath,
where the gate reads it. Run by hand: it executes clmri's permanent copy of clstep/work/crit.py, which merge_gate.py itself never does.
COMMIT is the traced build: its proofs are already inside the path, so no path credit is asked of them again.
POS 262144 or 1048000: long context, read with step_crit_far.py; no proof is excused by these files (PROOFS_BEFORE_CRITPATH stays as it is).
CLEAN_*_MS are the untraced paired medians of the same build: only traced steps within 2 percent of them are averaged."""
import hashlib, subprocess, sys
from pathlib import Path
G = Path(__file__).resolve().parent
CRIT = G.parent/'clmri/src/tools/vj_step_crit.py'
trace, pos, commit = Path(sys.argv[1]).resolve(), int(sys.argv[2]), sys.argv[3]
arm = int(sys.argv[4]) if len(sys.argv) > 4 else 0
near = dict(zip((1, 6), sys.argv[5:7])) if len(sys.argv) == 7 else {}
if len(sys.argv) not in (4, 5, 7): raise ValueError('give both clean medians or none')
FAR = pos in (262144, 1048000)
if FAR: CRIT = G/'step_crit_far.py'
if pos not in (16, 1200) and not FAR or arm < 0: raise ValueError('invalid position or arm')
reports = {}
for m in (1, 6):
    out = subprocess.run([sys.executable, '-I', '-B', str(CRIT), str(trace), str(m), '--top', '1000', '--pairs', '--arm', str(arm), *(['--near', near[m]] if near else [])], check=True, capture_output=True, text=True).stdout
    assert 'parts add up to' in out, out[:300]
    f = G/'math_engine/catalogs/critpath'/f'pos{pos}_m{m}.txt'
    reports[f] = f'# trace {trace} arm {arm} build {commit}\n' + out.split('\nper kernel')[0] + '\n'
if FAR:
    for f, text in reports.items(): f.write_text(text); print(f)
    sys.exit(0)
git = lambda *a: subprocess.run(['git', '-C', str(G.parent/'main/src'), *a], check=True, capture_output=True).stdout
old = G/'math_engine/catalogs/PROOFS_BEFORE_CRITPATH.txt'
have = set(old.read_text().split()) if old.exists() else set()
have |= {hashlib.sha256(git('show', f'{commit}:{f}')).hexdigest() for f in git('ls-tree', '-r', '--name-only', commit, 'proofs').decode().split() if f.endswith('/proof.json')}
for f, text in reports.items():
    tmp = f.with_suffix('.tmp')
    tmp.write_text(text)
    tmp.replace(f)
    print(f)
old.write_text('\n'.join(sorted(have))+'\n')
