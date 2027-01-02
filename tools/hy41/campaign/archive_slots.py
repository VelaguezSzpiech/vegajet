#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Retain and independently check a bounded pair or striped diagnostic."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import drain

def require(test,reason):
    if not test:raise ValueError(reason)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def digest(text):
    return isinstance(text,str) and re.fullmatch('[a-f0-9]{64}',text)

def regular(path,sealed=False):
    """Refuse redirects, oversized files and changes during the read."""
    before=path.lstat()
    require(stat.S_ISREG(before.st_mode) and before.st_size<=64*2**20,'not a bounded regular file '+str(path))
    if sealed:
        require(stat.S_IMODE(before.st_mode)==0o400 and before.st_nlink==1,
                'archive file must be private and sealed '+str(path))
    def identity(s):
        return s.st_dev,s.st_ino,s.st_mode,s.st_nlink,s.st_size,s.st_mtime_ns,s.st_ctime_ns
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC)
    with os.fdopen(fd,'rb') as f:
        require(identity(os.fstat(fd))==identity(before),'source replaced '+str(path))
        data=f.read(before.st_size+1)
        require(len(data)==before.st_size and identity(os.fstat(fd))==identity(before)==identity(path.lstat()),
                'source changed '+str(path))
    return data

def proof_files(root,proof):
    seen=set()
    for row in proof.decode().splitlines():
        value,name=row.split('  ',1)
        path=Path(name)
        require(digest(value) and name and '..' not in path.parts,'invalid proof reference')
        path=path if path.is_absolute() else root/path
        require(path not in seen,'duplicate proof entry')
        seen.add(path)
        yield path,value
    require(seen,'empty proof')

def admission(snapshot,first,collector):
    """Check the separate preflight on the same monotonic clock as admission."""
    require(type(snapshot) is dict and set(snapshot)=={'cards','epoch','monotonic_ns'} and
            type(snapshot['cards']) is list and len(snapshot['cards'])==len(collector.IDS),
            'missing preflight inventory')
    wall,t=snapshot['epoch'],snapshot['monotonic_ns']
    require(type(wall) is float and math.isfinite(wall) and 0<wall<first['epoch'] and
            type(t) is int and 0<t<first['monotonic_ns'] and
            abs((first['epoch']-wall)*collector.NS-(first['monotonic_ns']-t))<collector.MAX_SHIFT_NS,
            'preflight must precede admission on the same boot clock')
    for card,ref in zip(snapshot['cards'],first['cards'],strict=True):
        require(type(card) is dict and set(card)==set(ref) and
                all(collector.same(card[k],ref[k]) for k in ('uid','sclk','mclk','watts','errors')) and
                type(card['mem_mC']) is int and 0<card['mem_mC']<=56000 and
                type(card['junction_mC']) is int and 0<card['junction_mC']<78000,
                'preflight rank, clocks, power, RAS or temperature mismatch')

def reconcile(doc,read):
    """Check unbound supplemental evidence against the pinned pair or stripe receipt."""
    import slots_receipt as collector
    same=collector.same
    root=collector.ROOT
    require(type(doc) is dict and set(doc)=={'job','slug','receipt','receipt_path','files','diagnostic_only'}
            and doc['diagnostic_only'] is True and digest(doc['receipt']),'invalid diagnostic index')
    slug=doc['slug']
    width=collector.width_for(slug)
    out=root/slug
    def file(suffix):return root/(slug+'.'+suffix)
    receipt=file('receipt.json')
    names=doc['files']
    require(doc['receipt_path']==str(receipt) and names[str(receipt)]==doc['receipt'],'unbound receipt')
    report=drain.strict_json(read(receipt))
    require(report['status']=='BOUNDED_RAW_MATCH' and report['outer_drain_verified'] is True and
            report['performance_claim'] is False and doc['job']==report['job'],
            'only complete diagnostics can enter this archive')
    proof=report['proof']
    # The first pair collector predates the explicit width and device fields.
    if 'device_certification' in report:
        require(report['device_certification'] is False and type(proof['width']) is int and
                proof['width']==width and proof['striped'] is (width==4),'wrong diagnostic width')
    else:
        require(width==2 and not {'width','striped','allocation','arena'}.intersection(proof),
                'missing diagnostic identity')
    sources=report['sources']
    files=report['files']
    reference,=[Path(key) for key in sources if Path(key).parent==root/'slots' and
                re.fullmatch(r'probe-[a-zA-Z0-9_-]+\.sha256',Path(key).name)]
    expected={str(receipt),str(file('safety.json')),'CARD-LOG.tsv#'+slug}
    for path,value in (*files.items(),*sources.items(),*proof_files(root,read(reference))):
        require(Path(path).is_absolute() and '..' not in Path(path).parts and names[str(path)]==value,
                'archive source mismatch '+str(path))
        expected.add(str(path))
    require(set(names)==expected,'archive inventory differs from recorded sources and proof')
    cardlog=collector.WORK/'cards'/(slug+'.log')
    cases=collector.variant_for(slug).CASES
    labels=list(cases)
    needed=[out/f for f in ('manifest.json','result.json','server.log','supervisor.log','ras.jsonl','job.json')]
    needed.extend(out/(label+'.ids') for label in labels)
    needed.extend(file(k) for k in ('queue','cmd','check','hw.jsonl','rc','prequeue.json','start.frame','submit.json'))
    needed.append(cardlog)
    require(all(str(path) in files for path in needed) and read(file('rc'))==b'0\n',
            'missing diagnostic evidence')
    result=drain.strict_json(read(out/'result.json'))
    summary=proof['observations']
    require(result['job']==doc['job'] and result['verdict']=='OBSERVED_MATCH' and
            result['device_certification'] is False and result['slot_order']==labels and
            result['stock'] is True and result['cache']=='off' and result['speculation'] is False and
            result['context']==collector.probe.CONTEXT and proof['input_tokens']==list(cases.values()) and
            proof['committed_each']==result['budget']==summary['common_steps']==collector.probe.BUDGET and
            summary['completed_rows']==width*collector.probe.BUDGET and summary['aligned_rank_bits'] is True and
            type(result['width']) is int and result['width']==width and summary['slots']==width and
            same(summary,result['comparison_summary']) and same(result['monitor'],proof['monitor']) and
            same(result['started'],proof['started']) and same(result['elapsed'],proof['elapsed']) and
            summary['device_certification'] is False and
            all(result['prompt_sha256'][name]==files[str(out/(name+'.ids'))] for name in labels),
            'inconsistent observed diagnostic')
    job=drain.strict_json(read(out/'job.json'))
    collector.identity([job],doc['job'],slug)
    require(job['state']=='drained','missing drain')
    log=read(cardlog)
    grant,_=collector.launcher(log.decode(),slug,job,out)
    require(same(grant,report['outer_grant']) and same(grant,proof['inner_grant']),'different reservation')
    frames=[drain.strict_json(line) for line in read(file('hw.jsonl')).splitlines()]
    require(same(collector.hardware(frames,job),report['hardware']),'different hardware coverage')
    admission(drain.strict_json(read(file('safety.json'))),frames[0],collector)
    record=read('CARD-LOG.tsv#'+slug)
    require(collector.iron_record(record,slug)==record,'invalid IronGate record')
    row=record[:-1].decode().split('\t')
    peak,=[line for line in log.decode().splitlines() if line.startswith('peak memory C ')]
    require(len(row)==9 and row[1:5]==['prod',slug,'cards=0,1,2','rc=0'] and row[6:8]==[peak,str(cardlog)],
            'different IronGate invocation or peak')
    scans=[drain.strict_json(line) for line in read(out/'ras.jsonl').splitlines()]
    clocks=collector.correlate(drain.strict_json(read(file('prequeue.json'))),read(file('start.frame')),
                              report['submit_ns'],frames,proof['monitor'],scans,job,grant,
                              proof['started'],proof['elapsed'])
    joint=collector.iron_time(row,frames,clocks,proof['started'],report['submit_ns'])
    # The original sealed pair stored the reservation bounds before the
    # IronGate intersection. Require a feasible joint interval above even
    # for that one immutable historical receipt, then compare its old field.
    if doc['receipt']=='4b8fcfe5e41b2a2ad0ba85396aaa4f8b4e68d8f7960fb8f2e053e3c9bc868144':
        require(slug=='slots2a1' and sha(read(receipt))==doc['receipt'],'foreign historical pair')
        joint=dict(joint,child_timer_start_ns=clocks['child_timer_start_ns'])
    require(same(joint,report['reservation']),'different IronGate or reservation time')
    return doc

def validate(folder,pin):
    info=folder.lstat()
    require(stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode)==0o500,'unsealed archive folder')
    index=regular(folder/'index.json',sealed=True)
    require(sha(index)==pin,'changed archive index')
    doc=drain.strict_json(index)
    expected=set(doc['files'].values())
    require(all(digest(k) for k in expected),'invalid file digest')
    require(set(p.name for p in folder.iterdir())==expected|{'index.json'},'archive inventory changed')
    def item(key):
        raw=regular(folder/key,sealed=True)
        require(sha(raw)==key,'bad archive entry')
        return raw
    for key in expected:item(key)
    reconcile(doc,lambda path:item(doc['files'][str(path)]))
    end=folder.lstat()
    require((info.st_dev,info.st_ino,info.st_ctime_ns)==(end.st_dev,end.st_ino,end.st_ctime_ns),
            'archive folder changed during verification')
    return doc

def capture(root,slug,pin,folder):
    import slots_run as runner
    import slots_receipt as collector
    require(root==collector.ROOT and re.fullmatch('slots[24][a-z0-9]{1,14}',slug),'unknown job')
    receipt=root/(slug+'.receipt.json')
    raw=regular(receipt)
    require(sha(raw)==pin,'changed receipt')
    report=drain.strict_json(raw)
    require(report['status']=='BOUNDED_RAW_MATCH' and report['outer_drain_verified'] is True and
            report['performance_claim'] is False,'only complete diagnostics can enter this archive')
    require(report['sources']==runner.source_ids(),'current launcher or control differs from recorded source')
    proof=runner.PROOF
    files={}
    def bind(path,value):
        path=Path(path)
        key=str(path)
        require(path.is_absolute() and '..' not in path.parts and digest(value) and
                files.get(key,value)==value,'inconsistent source '+key)
        require(sha(regular(path))==value,'digest changed '+key)
        files[key]=value
    for group in ('files','sources'):
        for p,d in report[group].items():bind(p,d)
    bind(receipt,pin)
    manifest=regular(proof)
    require(sha(manifest)==runner.PROOF_SHA,'unexpected proof manifest')
    for path,value in proof_files(root,manifest):bind(path,value)
    extra=root/(slug+'.safety.json')
    bind(extra,sha(regular(extra)))
    cardlog=collector.PROJECT/'CARD-LOG.tsv'
    rec=collector.iron_record(regular(cardlog),slug)
    cardkey='CARD-LOG.tsv#'+slug
    files[cardkey]=sha(rec)
    doc=dict(job=report['job'],slug=slug,receipt=pin,receipt_path=str(receipt),files=files,
             diagnostic_only=True)
    def read(key):
        data=rec if key==cardkey else regular(Path(key))
        require(sha(data)==files[str(key)],'file changed while archiving '+str(key))
        return data
    reconcile(doc,read)
    data=(json.dumps(doc,sort_keys=True,allow_nan=False,indent=2)+'\n').encode()
    folder.mkdir(mode=0o700,parents=False,exist_ok=False)
    for p,value in files.items():
        dest=folder/value
        if not dest.exists():
            blob=read(p)
            with dest.open('xb') as f:f.write(blob)
            dest.chmod(0o400)
    with (folder/'index.json').open('xb') as f:f.write(data)
    (folder/'index.json').chmod(0o400)
    folder.chmod(0o500)
    validate(folder,sha(data))
    print(sha(data),'',folder/'index.json')

if __name__=='__main__':
    os.umask(0o077)
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('digest')
    ap.add_argument('--capture',metavar='SLUG')
    args=ap.parse_args()
    if args.capture:capture(args.folder.parent,args.capture,args.digest,args.folder)
    else:
        d=validate(args.folder,args.digest)
        print(d['slug'],d['job'],len(d['files']),'archived entries checked')
