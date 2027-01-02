#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise real split loader paths, including D02 profile substitution. CPU only."""
from copy import deepcopy
from pathlib import Path
import sys
import hashlib
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'reading')]
from test_channels import Archive,attest as a,f
from transcript import DECODE_SEALS

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main(root):
    x=Archive()
    x.setUp()
    body=f.loader_lines()
    rows=body.splitlines(True)
    match=a.KFD.fullmatch(rows[1].rstrip())
    extra=rows[1].replace(match[1],a.DEEP_MODULE[0]).replace(match[2],a.DEEP_MODULE[1])
    for i in [368,186,4]:rows.insert(i,extra)
    logs=[]
    for msg in (body,b''.join(rows)):
        err=f.split_message(x.err+'peak HBM, junction, VrMem1 raw [53, 65, 113]\n',msg)
        logs.append(x.native+f.attach(x.job,x.hw,err)+x.end)
    success=rejected=0
    def check(report,d02,ok):
        nonlocal success,rejected
        r=deepcopy(report)
        r['loaded_modules']=dict(base=a.BASE_MODULES,per_rank=197+d02,d02=d02)
        try:a.channels(r,logs[d02])
        except ValueError:
            if ok:raise
            rejected+=1
        else:
            assert ok and r['loaded_modules']==dict(base=a.BASE_MODULES,per_rank=197+d02,d02=d02)
            success+=1
    for tag in ('g','control','cut'):
        path=root/'raw/boot1511/channels5-a'/tag
        pin=sha(path/'live.sha256')
        assert a.DEEP_MODULE[0] not in (path/'live.sha256').read_bytes()
        r=dict(x.r,guard_sha256=a.PAIRED_GUARD,stage='all' if tag=='g' else 'protocol',pack=pin,
               stock=True,command=['--stock'],launch=dict(x.r['launch'],command=['--stock']))
        check(r,False,True)
        check(r,True,False)
        for selector in ('D01','D02','D01_D02','control'):
            t=dict(r,selector=selector)
            check(t,True,False)
            check(t,False,False)
            args=['--stock','--hy41-decode',selector]
            check(dict(t,command=args,launch=dict(r['launch'],command=args)),True,False)
    for pin,(tag,host) in DECODE_SEALS.items():
        p=root/'dseal6'/(tag+'-candidate')
        inv=p/'live.sha256'
        home=p/'build/engines/hy41'
        assert pin==sha(inv) and host==sha(home/'hy41_flash')
        assert (home/'decode-trial').read_text().strip()==tag
        companion=home/a.DEEP_MODULE[0].decode()
        if 'D02' in tag:assert sha(companion)==a.DEEP_MODULE[1].decode()
        else:assert not companion.exists()
        for sel in ('control','D01','D02','D01_D02'):
            flag=['--stock','--hy41-decode',sel]
            t=dict(x.r,guard_sha256=a.PAIRED_GUARD,stage='protocol',pack=pin,decode_tag=tag,
                   trace=2,context=1048576,reset=True,stock=True,selector=sel,command=flag,
                   launch=dict(x.r['launch'],host=host,command=flag))
            valid=sel=='control' or set(sel.split('_'))<=set(tag.split('_'))
            extra='D02' in sel
            check(t,extra,valid)
            check(t,not extra,False)
            for k,v in (('stock',False),('stage','traffic'),('pack','0'*64),('decode_tag',''),
                        ('context',262144),('trace',1),('reset',False),('selector',None),
                        ('command',flag*2),('command',[]),('command',['--hy41-decode='+sel]),
                        ('launch',dict(t['launch'],command=[])),('launch',dict(t['launch'],host='0'*64))):
                check(dict(t,**{k:v}),extra,False)
    assert success==15
    print('PASS CPU',success,'allowed inventories',rejected,'rejected substitutions')

if __name__=='__main__':main(Path(sys.argv[1]))
