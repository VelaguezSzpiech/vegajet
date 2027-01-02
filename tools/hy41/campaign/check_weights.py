#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Challenge stock, first-plane and full Q08 receipt recognition without model reads."""
from copy import deepcopy
from pathlib import Path
import sys
import hashlib
import json
import re
import tempfile
import shutil
sys.path.insert(0,str(Path(__file__).absolute().parent))
import live,crosscheck,transcript as tr,attest

def main(root):
    rejected=0
    def deny(fn,*args):
        nonlocal rejected
        try:fn(*args)
        except ValueError:
            rejected+=1
            return
        raise AssertionError('unsupported phenotype accepted')
    src=root/'afterpaired1a'
    info,events=crosscheck.load(src)
    before,_=crosscheck.load(root/'n6over')
    assert before['weight_kind']=='hybrid-first-plane' and info['weight_kind']=='stock'
    # Replay the exact historical attack, with real hashes of every changed
    # artifact. Only disposable, private copies are mutated.
    for folder in ('n6over','afterpaired1a'):
        start=root/folder
        read=lambda file:live.drain.strict_json((start/file).read_bytes())
        with tempfile.TemporaryDirectory(dir=root) as work:
            copy=Path(work)/folder
            shutil.copytree(start,copy)
            assert crosscheck.load(copy)[0]==crosscheck.load(start)[0]
            for change in ('rename','argv','plan-argv','stock','host','guard','drop-plan','drop-ready',
                           'inputs','false-kind','bad-launch','both-argv','unknown','qa-raw','qa-numeric',
                           'qa-r-raw','qa-r-numeric','replan-r-raw','replan-r-numeric',
                           'replan-raw','replan-numeric','wrong-ready','double-ready','missing-ready',
                           'late-ready','source','frozen','modules'):
                r,plan,ready=map(read,('live.json','plan.json','ready.json'))
                log=(start/'server.log').read_text()
                marker,=[x for x in log.splitlines(True) if x.startswith('ready on ')]
                if change=='wrong-ready':
                    log=log.replace(marker,marker.replace('stock weights','uncensored weights')
                        if r['stock'] else marker.replace('uncensored weights','stock weights'))
                if change=='double-ready':log=log.replace(marker,marker*2)
                if change=='missing-ready':log=log.replace(marker,'')
                if change=='late-ready':log=log.replace(marker,'')+marker
                if change=='source':r['source_sha256']=plan['source_sha256']='0'*64
                if change=='modules':r.update(loaded_modules={},child_diagnostics={},observer_channels={})
                (copy/'server.log').write_text(log)
                r['server_sha256']=r['evidence_sha256']['server.log']=live.sha(copy/'server.log')
                if change=='rename':plan['stock']=not r['stock']
                if change=='argv':r['command']=['--stock']
                if change=='plan-argv':r['command']=plan['command']=['--stock']
                if change=='stock':
                    r['stock']=not r['stock']
                    ready['health']['weights']='stock' if r['stock'] else 'uncensored'
                if change=='host':ready['launch']['host']=r['launch']['host']='0'*64
                if change=='guard':r['guard_sha256']='0'*64
                if change=='inputs':r['input_hashes'][str(live.PACK/'live.sha256')]='0'*64
                if change=='false-kind':plan['weight_kind']='q08-full'
                if change=='bad-launch':ready['launch']['job']='0'*32
                if change=='both-argv':r['launch']['command']=r['command']=['--stock']
                if change=='unknown':r['pack']=plan['pack']='0'*64
                if change.startswith(('qa-','replan-')):
                    arm=change.split('-')[-1]
                    pin=tr.Q08_RAW if arm=='raw' else tr.Q08_NUM
                    pack=root/tr.Q08_ARCHIVES[pin] if '-r-' in change else root/'q08-eval/qa-a2'/arm
                    r['pack']=live.sha(pack/'live.sha256')
                    ready['health']['overlay_sha256']=None if r['stock'] else tr.Q08_PAYLOAD
                    if change.startswith('replan-'):
                        plan['pack']=r['pack']
                        r['weight_kind']=plan['weight_kind']=tr.weight_kind(r['pack'],r['stock'])
                        for k in ('server.py','serve.sh','vegajet-run','assets.json',
                                  'build/engines/hy41/runtime.sha256','live.sha256'):
                            r['input_hashes'][str(live.PACK/k)]=live.sha(pack/k)
                        plan['input_hashes']=r['input_hashes']
                for file,doc in (('ready.json',ready),('plan.json',plan)):
                    (copy/file).write_text(json.dumps(doc))
                    r['evidence_sha256'][file]=live.sha(copy/file)
                    r['receipt_sha256'][file]=r['evidence_sha256'][file]
                if change=='frozen':r['receipt_sha256']['plan.json']='0'*64
                if change.startswith('drop-'):del r['evidence_sha256'][change.split('-')[1]+'.json']
                (copy/'live.json').write_text(json.dumps(r))
                deny(crosscheck.load,copy)
    # A missing long reader used to turn divergent diagnostics into an
    # apparent pass. Recompute the trace and both affected commitments
    # so these tests exercise the evidence semantics, not just checksums.
    for folder in ('n6stock','code8b2'):
        start=root/folder
        archive=live.drain.strict_json((start/'live.json').read_bytes())
        raw_log=(start/'server.log').read_bytes()
        for change in ('reader','expected','flag','trace','mode','finish','native','cache','width','ids'):
            with tempfile.TemporaryDirectory(dir=root) as work:
                copy=Path(work)/folder
                shutil.copytree(start,copy)
                r=deepcopy(archive)
                idx=next(i for i,t in enumerate(r['attempts']) if t['prompt']==8192)
                t=r['attempts'][idx]
                if change=='reader':
                    shortened,n=re.subn(rb'^HY41V2 READER [^\n]*\n',b'',raw_log,flags=re.M)
                    assert n==sum(q['prompt']>=512 for q in r['attempts'])
                    (copy/'server.log').write_bytes(shortened)
                    r['server_sha256']=r['evidence_sha256']['server.log']=live.sha(copy/'server.log')
                    cases=live.read_trace(shortened.decode().splitlines(True))
                    r['event_sha256']={k:tr.digest_trace(v) for k,v in cases.items()}
                elif change=='expected':r['expected_turns']+=1
                elif change=='flag':r['expected_turns']=True
                elif change=='trace':r['trace']=2
                elif change=='mode':r['reset']=not r['reset']
                elif change=='finish':t.update(finish='stop',native_stop='length')
                elif change=='native':t['native_stop']='stop'
                elif change=='cache':t['cache']='ram'
                elif change=='width':t['budget']+=1
                elif change=='ids':t['ids'][0]^=1
                path=f'turn-{idx:03}.json'
                (copy/path).write_text(json.dumps(t))
                r['receipt_sha256'][path]=r['evidence_sha256'][path]=live.sha(copy/path)
                (copy/'live.json').write_text(json.dumps(r))
                deny(crosscheck.load,copy)
    log=(src/'server.log').read_bytes()
    receipt=live.drain.strict_json((src/'live.json').read_bytes())
    raw=(live.ROOT/'prod'/('stderr.'+receipt['job']+'.log')).read_bytes()
    body=raw[attest.NATIVE.search(raw).end():]
    assert attest.module_proof(receipt,raw,log)==receipt['loaded_modules']
    def wrapped(data):
        return raw[:attest.NATIVE.search(raw).start()]+b'HY41NATIVE '+str(len(data)).encode()+b' '+\
            hashlib.sha256(data).hexdigest().encode()+b'\n'+data
    headers={}
    for kind,(on,done) in attest.OVERLAYS.items():
        headers[kind]=on+b'\n'+body+done+b'\n'
    def validate(r,inner,other=b''):
        patch=wrapped(inner)
        assert attest.child_diagnostics(patch)['bytes']==len(inner)
        return attest.module_proof(r,patch,log.replace(raw,patch)+other)
    seals={live.sha(root/f'q08-eval/qa-a2/{k}/live.sha256') for k in ('raw','numeric')}
    current={live.sha(root/f'ras-builds/q08-{k}-a/live.sha256') for k in ('raw','num')}
    assert current=={tr.Q08_RAW,tr.Q08_NUM} and current.isdisjoint(seals)
    seals.update(current)
    assert seals==tr.Q08_SEALS
    for pin in sorted(seals|{receipt['pack']}):
        for stock in (True,False):
            r=deepcopy(receipt)
            kind=tr.weight_kind(pin,stock)
            r.update(pack=pin,stock=stock,weight_kind=kind)
            health={'weights':'stock' if stock else 'uncensored'}
            if pin in seals:health['overlay_sha256']=None if stock else tr.Q08_PAYLOAD
            tr.weight_health(health,pin,stock)
            deny(tr.weight_health,dict(health,overlay_sha256='0'*64),pin,stock)
            if pin in seals:deny(tr.weight_health,dict(weights=health['weights']),pin,stock)
            if not stock:
                for args in (r['command'],r['launch']['command']):args.remove('--stock')
            content=headers.get(kind,body)
            assert validate(r,content)==receipt['loaded_modules']
            for name,test in dict(stock=body,**headers).items():
                if name!=kind:deny(validate,r,test)
            deny(validate,r,content,b'OVERLAY ignored\n')
            deny(validate,r,content.replace(b'COMPLETE',b'INCOMPLETE') if not stock else
                 b'OVERLAY on: 0 tensors, 0 bytes\n'+content)
            if not stock:
                on,end=attest.OVERLAYS[kind]
                deny(validate,r,content.replace(end,b''))
                deny(validate,r,content.replace(on,b''))
                deny(validate,r,body+on+b'\n'+end+b'\n')
            for j in range(2):
                bad=deepcopy(r)
                args=bad['command'] if j==0 else bad['launch']['command']
                if stock:args.remove('--stock')
                else:args.append('--stock')
                deny(validate,bad,content)
    print('PASS four archived controls, ten loader fixtures and',rejected,'negatives. CPU only.')
if __name__=='__main__':
    if not __debug__:raise SystemExit('assertions required')
    main(Path(sys.argv[1]))
