#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Challenge only the inventory writer, independently of native evidence and device leases."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'tasks'))
from common import BUCKET, FREEZE, digest, require, sha, write
from inventory import Inventory
import natural


def exercises(dest):
    seen=[]
    def reject(key,fn):
        try:fn()
        except (ValueError,RuntimeError,FileExistsError):
            seen.append(key)
            return
        raise AssertionError('accepted '+key)
    def folder(label):
        path=dest/label
        path.mkdir(mode=0o700)
        return path
    identity=dict(manifest=FREEZE,experiment='T01-direct',split='pilot',route='direct',
                  natural=natural.registration('T01-direct'))
    base=folder('unit-only')
    j=Inventory(identity,base)
    a=folder('part-a')
    b=folder('part-b')
    start=j.reserve([],a,[(0,),(1,)])
    reject('pending-omitted',lambda:j.verify([]))
    reject('duplicate-root',lambda:j.reserve([],b,[(0,)]))
    def complete(j,claim,path):
        binding=digest(claim)
        # A deliberately invalid job ID and scope prevent every live reader
        # from accepting these isolated metadata stubs as model evidence.
        selected=claim['selected']
        write(path/'task-plan.json',dict(selected=selected,campaign_claim=binding))
        record=dict(scope='CPU INVENTORY UNIT ONLY',campaign_claim=binding,drained=True,
                    status='OBSERVATION_ONLY',attempts=[dict(ordinal=i) for i in selected],
                    job='unit-'+path.name)
        write(path/'live.json',record)
        final=j.close(claim)
        require(final['normal'],'nominal inventory failed')
        return dict(path=str(path),ordinals=selected,status=record['status'],
                    job=record['job'],live_sha256=sha(path/'live.json'))
    parent=complete(j,start,a)
    j.verify([parent])
    reject('prior-root-omitted',lambda:j.reserve([],b,[(0,)]))
    reject('repeated-close',lambda:j.close(start))
    reject('skipped-task',lambda:j.reserve([parent],b,[(3,)]))
    child=j.reserve([parent],b,[(2,)])
    reject('fork',lambda:j.reserve([parent],folder('branch'),[(2,)]))
    leaf=complete(j,child,b)
    prefix=[parent,leaf]
    j.verify(prefix)
    for k in ('path','live_sha256','job','status','ordinals'):
        altered=deepcopy(prefix)
        altered[1][k]=parent[k]
        if k=='status': altered[1][k]='COLLECTED'
        reject('altered-'+k,lambda:j.verify(altered))
    reject('reversed',lambda:j.verify(prefix[::-1]))
    reject('selected-only-favorable',lambda:j.verify(prefix[:1]))
    reject('changed-source',lambda:Inventory(dict(identity,extra=True),base).verify(prefix))
    confirm=Inventory(dict(identity,split='confirmation',pilot_result='first'),base)
    c=folder('holdout')
    opened=confirm.reserve([],c,[(0,)])
    reject('holdout-reused',lambda:Inventory(dict(identity,split='confirmation',pilot_result='next',
           route='router'),base).reserve([],folder('fork-cohort'),[(0,)]))
    write(c/'terminal-0.json',dict(scope='inventory only',terminal='failed admission'))
    done=confirm.close(opened)
    require(not done['normal'] and done['inventory']['terminal-0.json']==sha(c/'terminal-0.json'),
            'terminal failure discarded')
    reject('failed-holdout-reused',lambda:confirm.reserve([],folder('reuse'),[(0,)]))
    timed=dict(manifest=FREEZE,experiment='T01-direct',split='confirmation',route='direct',
               blocks=5,cold=False,pilot_result='timed')
    untimed=dict(identity,split='confirmation',pilot_result='natural')
    for label,first,second in [('timed-first',timed,untimed),('natural-first',untimed,timed)]:
        db=folder('cohort-'+label)
        sender,other=Inventory(first,db),Inventory(second,db)
        require(sender.directory==other.directory and sender.pin!=other.pin,'cohort scope mismatch')
        output=folder(label+'-claim')
        opened=sender.reserve([],output,[(0,)])
        reject(label+'-pending',lambda:other.reserve([],folder(label+'-pending'),[(0,)]))
        claimed=complete(sender,opened,output)
        sender.verify([claimed])
        reject(label+'-consumed',lambda:other.reserve([],folder(label+'-spent'),[(0,)]))
        reject(label+'-borrowed-parent',lambda:other.verify([claimed]))
    full=Inventory(timed,folder('timed-only'))
    require(full.range_ok(list(range(900)),0) and not full.range_ok(list(range(901)),0)
            and not full.range_ok([1],0) and not full.range_ok([True],1),'timed exposure range')
    return seen


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--out',required=True,type=Path)
    folder=p.parse_args().out
    require(folder.resolve().is_relative_to((BUCKET/'tools').resolve()),'new test folder required')
    folder.mkdir(mode=0o700)
    tests=exercises(folder)
    summary=dict(status='PASS',scope='isolated inventory unit test',negative=len(tests),tests=tests,
                 live_inventory=False,model_measurements=0,device_access=False,promotion=False)
    write(folder/'summary.json',summary)
    print(json.dumps(summary))
