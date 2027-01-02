#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Capture two full serial control sets, forward then reverse, for the four-row probe."""
import json
from pathlib import Path
import struct
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import live
from live import Case, boundary, require, sha, write
from postboot import PAIRED_SEAL

# A and B reproduce the originally drifting lengths. The other tails use
# independent input IDs. This is a raw alignment test, never a coding score.
CASES=(('a2633',2633,None),('b3497',3497,None),('c2177',2177,1229),('d2306',2306,271))

def controls():
    return [Case('serial',name,boundary(n,seed)) for name,n,seed in CASES]

def order():
    first=controls()
    return first+list(reversed(first))

def verify(r):
    turns=order()
    require(r['stage']=='serial' and r['stock'] and r['reset'] and r['trace']==2 and
            r['context']==262144 and r['pack']==PAIRED_SEAL,'wrong serial policy')
    require(r['status']=='COLLECTED' and r['server_rc']==0 and r['drained'] is True and
            r['native_count']==len(r['attempts'])==len(turns),'incomplete serial controls')
    for s,case in zip(r['attempts'],turns,strict=True):
        require(all(s[k]==v for k,v in case.identity().items()) and s['finish']=='length' and
                len(s['ids'])==12 and not s['timings']['reused_tokens'],'wrong serial turn')
    require(len(r['pairs'])==len(CASES) and all(t['diagnostic_match'] for t in r['pairs']),
            'serial mismatch')
    require(len({tuple(s['ids']) for s in r['attempts'][:len(CASES)]})==len(CASES),
            'independent completion streams required')

def main():
    p=live.options(['serial'])
    p.add_argument('--live',action='store_true')
    a=p.parse_args()
    require(a.pin==PAIRED_SEAL==sha(live.PACK/'live.sha256') and a.ctx==262144 and
            a.reset and not a.prefix_ram and not a.overlay and a.trace==2 and
            400<=a.seconds<=750 and not a.process,'only sealed Q8 serial controls')
    turns=order()
    if not a.live:
        print(json.dumps([case.identity() for case in turns],sort_keys=True))
        return 0
    a.sources=[Path(__file__).resolve(),live.HERE/'postboot.py']
    client=live.initialize(a)
    for case in controls():
        name=case.label+'.ids'
        with (a.out/name).open('xb') as f:
            f.write(struct.pack('<%dI'%len(case.prompt),*case.prompt))
        require(sha(a.out/name)==case.identity()['sha256'],'serialized prompt changed')
        client.bind(name)
    client.report.update(expected_turns=len(turns),require_pairs=True)
    with client.opened():
        for case in turns:client.turn(case)
    verify(client.report)
    write(a.out/'serial.json',dict(live_sha256=sha(a.out/'live.json'),job=client.report['job'],
          serial_only=True,controls=[case.identity() for case in controls()]))
    return 0

if __name__=='__main__':sys.exit(main())
