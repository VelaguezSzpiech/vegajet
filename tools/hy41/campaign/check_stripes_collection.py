#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only four-way receipt replay. Never request a lease or persist synthetic observations."""
import json
import re
import struct
import sys
import check_slots_collection as f
import canary_stripes as variant
from test_stripe_results import stream

s,p,R=f.s,f.p,f.R
v=variant.results
NAME='slots4fixture'
OUT=R/NAME
LOG=s.WORK/'cards'/(NAME+'.log')
encode,digest,require=f.encode,f.digest,s.require


def path(suffix):
    return R/(NAME+'.'+suffix)


def batch(refs,kernels,t):
    pair,streams,_=p.controls(R,kernels)
    _,err,scans=f.batch(pair,streams,t)
    body,room=stream(R,refs)
    prefix,native=err.split('HY41NATIVE ')
    native=native.partition('\n')[2]
    size=f'{(v.CAP-v.PUBLIC)/2**30:.3f}'
    native=native.replace('arena=29.369 GiB',f'arena={size} GiB')
    va=re.search(r'START address (0x\w+) slide=\d+ arena=',native)[1]
    err=prefix+f'HY41NATIVE {len(native.encode())} {digest(native.encode())}\n'+native
    # Keep the comparator fixture's complete ordered stdout. Only move the
    # KFD line to its real channel, using the retained driver's address.
    original,_,request=p.batch_monitor.arena_start(body,v.CAP-v.PUBLIC)
    require(request==size,'different comparator arena')
    body=re.sub(r'^\[vegajet::kfd\] START address .*?\n','',body,flags=re.M)
    body=body.replace(f'START address {original},',f'START address {va},')
    control=(R/f.BASED_ON/'server.log').read_text()
    startup=f.exchange_fixture(control,va,v.CAP-v.PUBLIC)
    body=body.replace('START address ',startup+'START address ',1)
    body=f"STRIPED_RAS_START {scans[0]['start_ns']}\n"+body
    body+=f"STRIPED_RAS_END {scans[-1]['end_ns']+20000} {len(scans)}\n"
    return body,err,scans,room


def main():
    job=s.strict_json((R/'slots-control-ledger.json').read_bytes())[f.BASED_ON]['job']
    description='Checks four independent raw sequences against separate serial results while monitoring all three cards'
    job.update(purpose='hy41-prod-'+NAME,description=description,session=description)
    grant=encode(s.strict_json((s.WORK/'cards'/(f.BASED_ON+'.log')).read_text().split('\npeak HBM,')[0]))
    frames=[f.bracket(s.strict_json(row)) for row in (R/(f.BASED_ON+'.hw.jsonl')).read_bytes().splitlines()]
    t=frames[0]['monotonic_ns']
    paths,kernels=variant.preflight(R,s.MODEL)
    refs,_,_=variant.controls(R,kernels)
    body,err,scans,room=batch(refs,kernels,t)
    controls={n:p.boundary_bits(x[0]) for n,x in refs.items()}
    head=('CPU controls '+json.dumps(controls)+'\n').encode()
    peak='peak memory C [62, 61, 64] junction C [76, 74, 75]'
    tail=(f'OBSERVED_MATCH {OUT}/result.json \n{peak}\nHW no samples\n').encode()
    line=f'12-29 13:52:51\tprod\t{NAME}\tcards=0,1,2\trc=0\t8c872fe2\t{peak}\t{LOG}\tsec=65\n'
    files={LOG:head+grant+tail,s.PROJECT/'CARD-LOG.tsv':line.encode(),s.INBOX:b''}
    for key in ('rc','prequeue.json','start.frame'):
        files[path(key)]=(R/(f.BASED_ON+'.'+key)).read_bytes()
    check=f'note: {OUT} does not exist yet\nCHECKS PASS\n'.encode()
    files[path('check')]=check
    files[path('hw.jsonl')]=f.rows(frames)
    files[path('queue')]=check+s.GIT_NOTICE+b''.join(l[:400]+b'\n' for l in files[LOG].splitlines()[-60:])
    files[path('queue')]+=f'rc=0 log={LOG}\n'.encode()
    program=[sys.executable,'-I','-B',str(s.PAYLOAD),'--root',str(R),'--model',str(s.MODEL),
             '--out',str(OUT),'--timeout','145','--striped']
    command=['vj','run','hy41','prod',NAME,'-c','0,1,2','-t','180','-m','exact','-d',description,'--',*program]
    route=dict(command=command,check_command=['vj','check','hy41','-c','0,1,2','--',*program],
               check_rc=0,cwd=str(s.WORK),sources=f.run.source_ids())
    def submit(values):
        files[path('cmd')]=encode(values)
        checks={k:digest(files[path(k)]) for k in ('cmd','prequeue.json','start.frame','check')}
        files[path('submit.json')]=encode(dict(submitted_ns=t+1_000_000,files=checks))
    submit(route)
    files[OUT/'ras.jsonl']=f.rows(scans)
    files[OUT/'supervisor.log']=err.encode()
    for name,n in variant.CASES.items():
        files[OUT/(name+'.ids')]=struct.pack(f'<{n}I',*v.SLOTS[name].prompt)
    init=dict(verdict='FAILED',device_certification=False,outer_drain_verified=False,provisional=True,
              stock=True,speculation=False,cache='off',context=p.CONTEXT,settings=p.settings(),timeout=145,
              prompt_sha256={k:digest(files[OUT/(k+'.ids')]) for k in variant.CASES},slot_order=list(variant.CASES),
              width=4,budget=12,job=job['id'],command=variant.command(R,paths,OUT),pins=variant.PINS,
              started=frames[0]['epoch']+13,modules=variant.sources(),supervisor=p.entrypoint(NAME))
    files[OUT/'manifest.json']=encode(init)
    broken=[]
    with f.virtual(files,job,out=OUT):
        def stage(payload):
            data=grant+payload.encode()
            files[OUT/'server.log']=data
            mon=p.batch_monitor.parse(OUT,data.decode(),err)
            both=data.decode()+err
            result=dict(init,verdict='OBSERVED_MATCH',exit=0,server_exit=0,monitor=mon,elapsed=60.0,
                        arena=v.arena(both,room),server_sha256=digest(data),
                        supervisor_sha256=digest(err.encode()),peaks_hbm_junction_vrmem1_raw=mon['peaks'])
            require(v.audit(both.splitlines(True),refs,result),'invalid schedule fixture')
            files[OUT/'result.json']=encode(result)
        stage(body)
        receipt=s.collect(NAME)
        proof=receipt['proof']
        require(receipt['status']=='BOUNDED_RAW_MATCH' and not receipt['performance_claim']
                and not receipt['device_certification'] and receipt['outer_grant']==proof['inner_grant']
                and proof['width']==4 and proof['striped'] and proof['observations']['completed_rows']==48
                and proof['allocation']['count']==proof['allocation']['releases']==36
                and proof['slab']['capacity_bytes']==30410801152
                and proof['input_tokens']==[2633,3497,2177,2306]
                and proof['slab']['spare_after_reserve']==[188492800,255295232,286736128],
                'invalid four-way baseline')
        saved=files.copy()
        def reject(label,reason=''):
            try:s.collect(NAME)
            except (TypeError,ValueError,KeyError) as exc:
                require(reason in str(exc),f'{label}: wrong failure {exc}')
                broken.append(label)
            else:raise AssertionError('accepted '+label)
            finally:files.update(saved)
        f.native_mutations(files,OUT,scans,receipt,reject)
        for key in ('command','check_command'):
            submit(dict(route,**{key:route[key][:-1]}))
            reject('missing --striped from '+key,'unrecognized command')
        submit(dict(route,command=command[:-1]+['--striped','--striped']))
        reject('duplicate selector','unrecognized command')
        files[path('queue')]=files[path('queue')].replace(job['id'].encode(),b'0'*32)
        reject('foreign queue','project route not confirmed')
        files[path('queue')]=files[path('queue')].replace(b'OBSERVED_MATCH',b'HOLD_DRIFT')
        reject('queue drift','project route not confirmed')
        for field,val in (('width',2),('stock',False),('cache','reuse'),('context',1048576),
                          ('speculation',True),('budget',24),('command',p.command(R,paths,OUT)),
                          ('slot_order',list(reversed(v.NAMES))),('settings',{}),('pins',p.PINS)):
            for basename in ('manifest.json','result.json'):
                q=OUT/basename
                files[q]=encode(dict(s.strict_json(files[q]),**{field:val}))
            reject('unexpected '+field,'incomplete bounded run')
        for field,val in (('allocation',{}),('elapsed',8.0),('overlay',True),('selector','D02')):
            q=OUT/'result.json'
            files[q]=encode(dict(s.strict_json(files[q]),**{field:val}))
            reject('result '+field)
        for name in v.NAMES:
            q=OUT/(name+'.ids')
            files[q]=bytes([files[q][0]^1])+files[q][1:]
            reject('changed input '+name,'changed slot input')
        for before,after,reason in (
            ('17571 launches PASS','17570 launches PASS','wrong native address checks'),
            ('17571 launches PASS','17572 launches PASS','wrong native address checks'),
            ('123 @walk','122 @walk','wrong native address checks'),
            ('packed cache q8','packed cache q5','room plan drift'),
            ('arena 30.05 GiB','arena 10.00 GiB','room plan drift')):
            bad=body.replace(before,after)
            require(bad!=body,'empty mutation')
            # A corrupted hash-bound record must fail even when the producer
            # claims an observation the hardened in-job code would reject.
            server=OUT/'server.log'
            result=OUT/'result.json'
            files[server]=grant+bad.encode()
            r=s.strict_json(saved[result])
            r['server_sha256']=digest(files[server])
            if 'launches PASS' in before:
                r['arena']['checked_launches']=int(after.split()[0])
            files[result]=encode(r)
            # Check both barriers. The inner comparator now rejects malformed
            # loader evidence before final collection reaches native_plan.
            try:s.native_plan(bad+err,R,r['arena'],variant)
            except ValueError as exc:require(reason in str(exc),'wrong outer rejection '+str(exc))
            else:raise AssertionError('accepted native plan '+after)
            early='room differs from checked four-way planner' if reason=='room plan drift' else (
                'inconsistent peer ownership lifetime')
            reject('native '+after,early)
        startup=proof['native_time']['startup']
        require(startup['earliest_ready_ns']==49_305_500_000 and
                startup['capacity_bytes']==v.CAP-v.PUBLIC,'unexpected startup proof')
        upper=scans[-1]['start_ns']-proof['monitor']['launch']['before_ns']-startup['earliest_ready_ns']
        for delta in (-1,0,1):
            stamp=f'{(upper+delta)//1000}.{(upper+delta)%1000:03d}'
            payload=body.replace('last_us=740.000','last_us='+stamp).replace('end_us=740.000','end_us='+stamp)
            if delta>0:
                data=grant+payload.encode()
                files[OUT/'server.log']=data
                q=OUT/'result.json'
                files[q]=encode(dict(s.strict_json(saved[q]),server_sha256=digest(data)))
                reject('post-wait scan','outside monitored child lifetime')
            else:
                stage(payload)
                require(s.collect(NAME)['status']=='BOUNDED_RAW_MATCH','valid final native offset')
                files.update(saved)
        for old,new in (('STRIPED_RELEASE count=36','STRIPED_RELEASE count=35'),
                        ('STRIPED_TAKEN rank=0','STRIPED_TAKEN rank=1'),('owner=0','owner=1'),
                        ('STRIPED_BO slot=2','STRIPED_BO slot=1'),('replicated=0','replicated=1'),
                        ('PRIVATE_PREFILL row=3','PRIVATE_PREFILL row=0'),
                        ('PRIVATE_RESULT case=d2306','PRIVATE_RESULT case=c2177'),
                        (job['id'],'0'*32)):
            q=OUT/'server.log'
            files[q]=files[q].replace(old.encode(),new.encode(),1)
            require(files[q]!=saved[q],'empty stream mutation')
            result=OUT/'result.json'
            files[result]=encode(dict(s.strict_json(files[result]),server_sha256=digest(files[q])))
            reject('tampered '+old)
        job['changed']=job['created']+16
        reject('early drain','batch not wholly inside the reserved interval')
        job['changed']=receipt['reservation']['drained_epoch']
        require(s.same(s.collect(NAME),receipt),'four-way receipt instability')
    print('PASS CPU-only four-way collection with',len(broken),'rejected virtual receipts,',
          len(scans),'synthetic scans. No measured batch or persisted receipt.')


if __name__=='__main__':
    main()
