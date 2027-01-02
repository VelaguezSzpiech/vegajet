# SPDX-License-Identifier: AGPL-3.0-only
"""Append-only campaign reservations and closure records for one natural comparison."""
import os
from hashlib import sha256
from pathlib import Path
import stat

from common import BUCKET, FREEZE, canonical, digest, paired, require, sha, strict_json


def durable(path,data):
    """Exclusive publication. A crash or competing root leaves a visible non-creditable file."""
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o400)
    with os.fdopen(fd,'wb') as stream:
        stream.write(canonical(data)+b'\n')
        stream.flush()
        os.fsync(stream.fileno())
    base=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        os.fsync(base)
    finally:
        os.close(base)


def load(path):
    info=path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_uid==os.getuid() and info.st_nlink==1 and
            stat.S_IMODE(info.st_mode)==0o400,'untrusted campaign entry')
    raw=path.read_bytes()
    data=strict_json(raw)
    require(raw==canonical(data)+b'\n','noncanonical campaign entry')
    return data


def private(path):
    info=path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid==os.getuid() and
            stat.S_IMODE(info.st_mode)==0o700,'untrusted campaign directory')


class Inventory:
    def __init__(self,identity,base=BUCKET/'quality-inventory'):
        self.natural=bool(identity.get('natural'))
        timed=(identity['split']=='confirmation' and identity.get('blocks')==5 and
               identity.get('cold') is False and identity.get('experiment') in paired.PAIRS)
        require(identity['manifest']==FREEZE and identity['split'] in ('pilot','confirmation') and
                (self.natural or timed),'unknown evaluation identity')
        self.limit=120 if self.natural else 60*3*identity['blocks']
        self.base=base
        # The pilot has separate predeclared comparisons. Only a single selected
        # finalist may consume the fresh cohort under this frozen manifest.
        scope=dict(manifest=FREEZE,split=identity['split'])
        if identity['split']=='pilot':
            scope.update(experiment=identity['experiment'],route=identity['route'])
        self.directory=base/digest(scope)
        assignment=(identity['natural']['assignment_sha256'] if self.natural else
                    digest([slot for _,slot in paired.schedule('confirmation',identity['experiment'],
                                                               False,identity['blocks'])]))
        self.registration=dict(scope=scope,schema=1,identity=digest(identity),assignment=assignment)
        self.pin=digest(self.registration)

    def range_ok(self,ids,start):
        return (type(ids) is list and ids and all(type(i) is int for i in ids) and
                ids==list(range(start,start+len(ids))) and 0<=ids[0]<=ids[-1]<self.limit and
                (not self.natural or ids[0]//60==ids[-1]//60))

    def verify(self,inputs):
        root=self.directory
        if not root.exists():
            require(not root.is_symlink() and not inputs,'missing campaign inventory')
            return self.pin
        private(self.base)
        private(root)
        require(canonical(load(root/'registration.json'))==canonical(self.registration),
                'different or spent held-out registration')
        files={'registration.json'}
        parent=self.pin
        start=0
        for seq,published in enumerate(inputs):
            opening,closing=(root/f'{seq:03d}.{kind}.json' for kind in ('open','close'))
            files.update((opening.name,closing.name))
            claim,closed=load(opening),load(closing)
            path=Path(published['path'])
            selected=claim['selected']
            require(self.range_ok(selected,start),'altered reservation range')
            expected=dict(seq=seq,previous=parent,path=str(path),selected=selected,registration=self.pin)
            require(canonical(claim)==canonical(expected) and
                    published['ordinals']==selected[:len(published['ordinals'])] and published['ordinals'],
                    'omitted or forked natural attempt')
            plan=strict_json((path/'task-plan.json').read_bytes())
            live=strict_json((path/'live.json').read_bytes())
            require(live['campaign_claim']==plan['campaign_claim']==digest(claim) and
                    canonical(plan['selected'])==canonical(selected),'unbound campaign reservation')
            normalized=self.closure(claim,path)
            require(canonical(normalized)==canonical(closed) and closed['normal'] and
                    closed['live_sha256']==published['live_sha256']==sha(path/'live.json') and
                    closed['ordinals']==published['ordinals'] and closed['job']==published['job']
                    and closed['status']==published['status'],'changed or unsuccessful campaign receipt')
            parent=digest(closed)
            start+=len(published['ordinals'])
        require({p.name for p in root.iterdir()}==files,'unaccounted or incomplete natural comparison attempt')
        return parent

    def reserve(self,inputs,folder,selected):
        parent=self.verify(inputs)
        ids=[t[0] for t in selected]
        start=sum(len(item['ordinals']) for item in inputs)
        require(self.range_ok(ids,start),'reservation outside matched schedule')
        self.base.mkdir(mode=0o700,exist_ok=True)
        private(self.base)
        root=self.directory
        if not inputs:
            # mkdir is the cross-process race barrier for the root.
            root.mkdir(mode=0o700)
            durable(root/'registration.json',self.registration)
        private(root)
        claim=dict(seq=len(inputs),previous=parent,path=str(folder),selected=ids,registration=self.pin)
        durable(root/f'{len(inputs):03d}.open.json',claim)
        return claim

    @staticmethod
    def closure(claim,folder):
        info=dict(claim=digest(claim),normal=False,status='NO_FINAL_REPORT',
                  inventory={p.name:sha(p) for p in sorted(folder.iterdir()) if p.is_file() and
                            (p.name.startswith(('failed-','terminal-','admission-incomplete.')) or
                             p.name in ('task-plan.json','tasks.jsonl','measurements.jsonl'))})
        path=folder/'live.json'
        if path.is_file() and not path.is_symlink():
            raw=path.read_bytes()
            info['live_sha256']=sha256(raw).hexdigest()
            report=strict_json(raw)
            status=report.get('status')
            ids=[turn.get('ordinal') for turn in report.get('attempts',[])]
            info.update(status=status,job=report.get('job'),ordinals=ids,
                        normal=bool(ids and status in ('COLLECTED','OBSERVATION_ONLY','HOLD_DRIFT','HOLD_STATE')
                                    and 'terminal_attempt' not in report
                                    and not any(k.startswith('terminal-') for k in info['inventory'])
                                    and not report.get('error') and report.get('drained') is True
                                    and report.get('campaign_claim')==digest(claim)
                                    and ids==claim['selected'][:len(ids)]))
        return info

    def close(self,claim):
        root=self.directory
        seq=claim['seq']
        require(load(root/f'{seq:03d}.open.json')==claim,'changed reservation')
        done=self.closure(claim,Path(claim['path']))
        durable(root/f'{seq:03d}.close.json',done)
        return done
