#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Challenge pre-launch guard with fake timestamps and a Popen call recorder."""
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).absolute().parent))
import live
from coding_block import RAW_R
from transcript import clear_queue


def check(root,mode,delta,should_call):
    pack=root/'ras-builds/raw6r-a'
    assert live.sha(pack/'live.sha256')==RAW_R
    t=10**11
    with tempfile.TemporaryDirectory(dir=root) as tmp,ExitStack() as stack:
        p=Path(tmp)
        (p/'card.sh').write_text('never execute')
        out=p/'s'
        out.mkdir()
        state=json.loads((root/'n6jorder/prequeue.json').read_bytes())
        assert clear_queue(state)
        if mode=='bad queue':state['jobs']=[{'state':'reserved'}]
        live.write(out/'prequeue.json',state)
        (out/'ready.frame').write_text(f'49 66 114 0 {t-250000000}\n')
        a=SimpleNamespace(out=out,ctx=262144,seconds=310,stage='postboot',reset=True,
                          prefix_ram=False,trace=1,pin=RAW_R,overlay=False)
        a.admission_hashes={k:live.sha(out/k) for k in ('prequeue.json','ready.frame')}
        if mode=='edit frame':(out/'ready.frame').write_text(f'50 60 112 0 {t-1234}\n')
        if mode=='edit json':(out/'prequeue.json').write_text(json.dumps(state))
        for obj,name,val in [(live,'PROJECT',p),(live,'PACK',pack),(live,'choose_port',lambda _:12345),
                             (signal,'alarm',lambda *_:None),(signal,'signal',lambda *_:None)]:
            stack.enter_context(patch.object(obj,name,val))
        now=stack.enter_context(patch.object(time,'monotonic_ns',return_value=t))
        class Forbidden(Exception):pass
        launcher=stack.enter_context(patch.object(subprocess,'Popen',side_effect=Forbidden))
        c=live.Client(a)
        now.return_value=t+delta
        try:
            with c.opened():raise AssertionError
        except Forbidden:assert should_call
        except ValueError as exc:
            assert not should_call and any(s in str(exc) for s in ('preflight','eligibility','prequeue'))
        else:raise AssertionError('mock launch returned')
        assert launcher.call_count==int(should_call)
        assert json.loads((out/'live.json').read_bytes())['status']=='INCOMPLETE'
        print('PASS',mode,delta,'mock calls',launcher.call_count)


def main(root):
    if not __debug__:raise SystemExit('assertions required')
    sample=json.loads((root/'n6jorder/prequeue.json').read_bytes())
    for k,bad in (('mode','closed'),('result','queue_conflict'),('jobs',[{}]),('blocked_by',[1]),
                  ('blocked_by',False),('queue_clear_cards',[False,True,2]),('queue_clear_cards',[1,2]),
                  ('requested',[0]),('grants_ownership',True)):
        state=deepcopy(sample)
        state[k]=bad
        assert not clear_queue(state)
        del state[k]
        assert not clear_queue(state)
    for delta in (0,500000000,500000001,60*10**9):
        check(root,'age',delta,delta<=500000000)
    for mode in ('bad queue','edit frame','edit json'):
        check(root,mode,0,False)
    print('PASS 18 submission field changes and seven mocked launch decisions. CPU only.')

if __name__=='__main__':main(Path(sys.argv[1]))
