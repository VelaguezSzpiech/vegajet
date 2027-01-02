#!/usr/bin/env python3
"""The card.sh of Hy4.1 and DeepSeek with the shared checks, in temporary copies and with a stand-in for gpuq. Argument: suffix of the scripts to test (default none)."""
import os, subprocess, sys, tempfile
from pathlib import Path
SUF = sys.argv[1] if len(sys.argv) > 1 else ''; bad = 0
for eng, src in (('hy41', '/srv/dev/projects/hy41-flash'), ('ds41', '/srv/dev/projects/ds41-iq1m')):
    with tempfile.TemporaryDirectory() as t:
        T = Path(t); (T/'bin').mkdir(); (T/'lane/work').mkdir(parents=True); (T/'main/work/overnight').mkdir(parents=True); subprocess.run(['git', 'init', '-q', str(T/'lane/src')])
        s = Path(src, 'card.sh'+SUF).read_text(); assert s.count('R='+src) >= 1 and '--wait 180' in s
        (T/'card.sh').write_text(s.replace('R='+src, f'R={t}', 1).replace('--wait 180', '--wait 0')); (T/'lanes.cards').write_text('lane\n'); (T/'lane/work/INBOX.md').write_text('')
        for f in ('loop.py', 'card_gate.py', 'fault_gate.py', 'preflight.py', 'hwsum.py'): (T/f).write_text('')
        for f in ('news.sh', 'settle.sh'): (T/f).write_text('exec "$@"\n' if f == 'settle.sh' else ''); (T/f).chmod(0o755)
        (T/'bin/gpuq').write_text('#!/bin/bash\ncase $1 in explain) [ "$FAKE" = closed ] && { echo \'{"result":"admission_closed","mode":"closed: HOLD"}\'; exit 2; }; echo \'{"result":"preflight_passed"}\';; status) echo \'{"jobs":[]}\';; run) echo run >> $FAKELOG; [ "$FAKE" = late ] && { echo "gpuq: closed: HOLD"; exit 1; }; echo STARTED;; esac\n'); (T/'bin/gpuq').chmod(0o755)
        def card(n, *cmd, fake=''): return subprocess.run(['bash', str(T/'card.sh'), '-d', 'Tests the card script with a stand-in queue', '-c', '0,1,2', '-m', 'exact', n, '--', *cmd], capture_output=True, text=True, timeout=60, env={**os.environ, 'PATH': f'{T}/bin:'+os.environ['PATH'], 'VJ_LANE': 'lane', 'FAKE': fake, 'FAKELOG': str(T/'calls'), 'VJ_RETRY_SEC': '0'})
        calls = lambda: len((T/'calls').read_text().splitlines()) if (T/'calls').exists() else 0
        for name, args, fake, rc, n in (('good run', ('a', '/bin/true'), '', 0, 1), ('missing program', ('b', '/no/prog'), '', 6, 1), ('missing kernel folder', ('c', 'env', 'VJ_X_MODS=/no/m', '/bin/true'), '', 6, 1), ('queue closed', ('d', '/bin/true'), 'closed', 75, 1)):
            r = card(*args, fake=fake); ok = r.returncode == rc and calls() == n; bad += not ok; print('PASS' if ok else 'FAIL', eng, name, '' if ok else f'rc={r.returncode} calls={calls()} {(r.stdout+r.stderr)[-500:]}')
        r = card('e', '/bin/true', fake='late'); ok = r.returncode and calls() - 1 <= 3; bad += not ok; print('PASS' if ok else 'FAIL', eng, f'closed after the check: {calls()-1} tries')
print('ALL PASS' if not bad else f'{bad} FAILED'); sys.exit(bool(bad))
