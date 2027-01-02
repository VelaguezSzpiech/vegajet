#!/usr/bin/env python3
"""crit_refresh.py TRACE.tsv POS COMMIT: write the critical path of a new step trace (one row and six rows) to math_engine/catalogs/critpath,
where the gate reads it. Run by hand: it executes clstep/work/crit.py, which merge_gate.py itself never does.
COMMIT is the traced build: its proofs are already inside the path, so no path credit is asked of them again."""
import hashlib, subprocess, sys
from pathlib import Path
G = Path(__file__).resolve().parent
CRIT = G.parent/'clstep/work/crit.py'
trace, pos, commit = Path(sys.argv[1]).resolve(), int(sys.argv[2]), sys.argv[3]
for m in (1, 6):
    out = subprocess.run([sys.executable, '-I', '-B', str(CRIT), str(trace), str(m), '--top', '1000'], check=True, capture_output=True, text=True).stdout
    assert 'parts add up to' in out, out[:300]
    f = G/'math_engine/catalogs/critpath'/f'pos{pos}_m{m}.txt'
    f.write_text(f'# trace {trace}\n' + out.split('\nper kernel')[0] + '\n')
    print(f)
git = lambda *a: subprocess.run(['git', '-C', str(G.parent/'main/src'), *a], check=True, capture_output=True).stdout
old = G/'math_engine/catalogs/PROOFS_BEFORE_CRITPATH.txt'
have = set(old.read_text().split()) if old.exists() else set()
have |= {hashlib.sha256(git('show', f'{commit}:{f}')).hexdigest() for f in git('ls-tree', '-r', '--name-only', commit, 'proofs').decode().split() if f.endswith('/proof.json')}
old.write_text('\n'.join(sorted(have))+'\n')
