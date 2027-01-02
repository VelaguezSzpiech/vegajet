#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise outer clocks and identities using a historical serial reservation on CPU."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
from slots_receipt import (identity,hardware,launcher,ROOT,PROJECT,require,drained,correlate,
                           grant,NS,MAX_SHIFT_NS,route,check_output,project_output,slab_capacity,
                           native_time,ROOM_CAP,RESERVE)
import slots_run as run
from test_batch_monitor import stage_fixture

def bracket(row):
    """Simulated paired read around the historical observer sample."""
    m=row['monotonic_ns']
    return dict(row,clock=[m+100,round(row['epoch']*NS)+200,m+300])

def rejects(fn,*args):
    try:fn(*args)
    except (ValueError,TypeError,KeyError):return 1
    raise AssertionError('accepted invalid '+fn.__name__)

def recorded_tail(slug,raw):
    log=PROJECT/'prod/work/cards'/f'{slug}.log'
    queue=(ROOT/f'{slug}.queue').read_bytes()
    project_output(queue,slug,log,raw,b'')
    n=0
    for bad in (queue+queue,queue.replace(b'OBSERVED_MATCH',b'HOLD_DRIFT'),
                queue.replace(b'rc=0 ',b'rc=1 '),queue.replace(b'CHECKS PASS',b'CHECK FAILED')):
        n+=rejects(project_output,bad,slug,log,raw,b'')
    # Exercise both shell tail limits and the cut even with a nonempty inbox.
    lines=[str(i).encode()+b'-'*420 for i in range(72)]
    raw=b'\n'.join(lines)+b'\n'
    output=check_output(slug)+b''.join(l[:400]+b'\n' for l in lines[12:])+f'rc=0 log={log}\n'.encode()
    for end in (b'',b'\n'):
        inbox=b'\n'.join(lines[:10])+end
        project_output(output+b'\n'.join(lines[2:10])+end,slug,log,raw,inbox)
        n+=rejects(project_output,output+inbox,slug,log,raw,inbox)
    return n

def resource_bounds():
    room=[ROOM_CAP-RESERVE]*3
    def request(q,va=0x1000000000):
        return (f'START address {va:#x}, context 262144, arena {q} GiB\n'
                f'[vegajet::kfd] START address {va:#x} slide={va>>39} arena={q} GiB\n')
    for q in ('29.367','29.368','29.369'):
        require(slab_capacity(request(q),room)['spare_after_reserve']==[0]*3,'slab alignment')
    n=sum(rejects(slab_capacity,request(q),room) for q in ('10.000','29.366','29.370','99.999'))
    n+=rejects(slab_capacity,request('29.368'),room[:2]+[room[2]+1])
    n+=rejects(slab_capacity,request('29.368').replace('arena=29.368','arena=29.367'),room)
    for va in (0x181000000000,0x3e9000000000):
        slab_capacity(request('29.367',va),room)
    for va in (0,0x200000,0x1000000000-0x200000,0x1000000001,2**68,
               2**64-0x200000,2**64-3*ROOM_CAP):
        n+=rejects(slab_capacity,request('29.367',va),room)
    valid=request('29.367')
    for extra in ('START address 0x200000, context 128, arena 1.000 GiB',
                  '[vegajet::kfd] START address 0x200000 slide=0 arena=1.000 GiB',
                  ' START malformed',' START address',' [vegajet::kfd] START'):
        n+=rejects(slab_capacity,extra+'\n'+valid,room)
    n+=rejects(slab_capacity,valid.replace('slide=0','slide=1'),room)
    n+=rejects(slab_capacity,valid.replace('0x1000000000','0x1000200000',1),room)
    body=stage_fixture(ROOT,2)+''.join(f'PRIVATE_PREFILL row={m} tokens=2633 prompt_us=4 copied={m}\n' for m in (1,0))
    body+=('PRIVATE_BATCH slots=2 context=262144 format=0 target_only=1 prefill_serial=1 '
           'common_steps=12 first_us=11.000 last_us=33.000\n')
    body+=''.join(f'PRIVATE_STEP i={i} slots=2 start_us={10+i*2}.000 end_us={11+i*2}.000\n'
                  for i in range(12))
    # 49.3 +/- .05 s table ready and 0.056 +/- .0005 s packing.
    setup=49_305_500_000
    monitor=dict(launch=dict(before_ns=19000,after_ns=19010),ras=dict(last_ns=setup+53000),end_ns=setup+54000)
    require(native_time(body,monitor,setup+52000)['last_end_ns']==33000,'child interval boundary')
    for old,new in (('first_us=11.000','first_us=11.00000000000000000001'),
                    ('first_us=11.000','first_us=11.001'),('first_us=11.000','first_us=011.000'),
                    ('last_us=33.000','last_us=33.0000'),('last_us=33.000','last_us=33.001'),
                    ('end_us=11.000','end_us=11.00000000000000000001'),
                    ('start_us=10.000','start_us=10.00'),('end_us=33.000','end_us=033.000')):
        require(body!=body.replace(old,new),'empty timeline mutation')
        n+=rejects(native_time,body.replace(old,new),monitor,setup+52000)
    n+=rejects(native_time,body,monitor,setup+51999)
    n+=rejects(native_time,body,monitor,setup+53001)
    for changed in ('prompt_us=6 ','prompt_us=0 ','prompt_us=999999999 '):
        n+=rejects(native_time,body.replace('prompt_us=4 ',changed),monitor,setup+52000)
    n+=rejects(native_time,body.replace('end_us=33.000','end_us=999999999.000'),monitor,setup+52000)
    return n

def recorder(frame,pre,heat,width):
    """Intercept the exact command before process creation. All clocks and devices are virtual."""
    slug=f'slots{width}record'
    command=route(slug)
    expected=run.client_argv()+['--out',str(ROOT/slug),'--timeout','145']
    if width==4:expected.append('--striped')
    for key in ('command','check_command'):
        args=command[key]
        require(args[args.index('--')+1:]==expected,'wrong canary arguments')
    m=frame['monotonic_ns']
    stamp=round(frame['epoch']*NS)
    measured=dict(frame)
    measured.pop('clock')
    with tempfile.TemporaryDirectory() as test:
        def file(name):
            return Path(test)/name
        file('cmd').write_text(json.dumps(dict(command,sources=run.source_ids())))
        file('check').write_bytes(check_output(slug))
        file('prequeue.json').write_text(json.dumps(pre))
        file('start.frame').write_bytes(heat)
        with patch.object(run.telemetry,'read',return_value=measured), \
             patch.object(run.probe,'local_stops'), \
             patch.object(run.time,'monotonic_ns',side_effect=[m+100,m+300,m+400]), \
             patch.object(run.time,'time_ns',return_value=stamp+200), \
             patch.object(run.subprocess,'Popen',side_effect=RuntimeError('intercepted')) as stop:
            wrong=dict(command,sources=run.source_ids(),check_rc=False)
            file('cmd').write_text(json.dumps(wrong))
            count=rejects(run.submit,command['command'],file)
            file('cmd').write_text(json.dumps(dict(command,sources=run.source_ids())))
            count+=rejects(run.submit,command['command']+['--stock'],file)
            file('check').write_bytes(b'CHECKS PASS\n')
            count+=rejects(run.submit,command['command'],file)
            swapped=command['command'][:-1] if width==4 else command['command']+['--striped']
            count+=rejects(run.submit,swapped,file)
            stop.assert_not_called()
            file('check').write_bytes(check_output(slug))
            for i,raw in enumerate(('ue: 1\nue: 0\nce: 0\nde: 0\n','ue: 0\nde: 0\n',
                    'ue: 0\nce: 0\nde: 1\nde: 0\n','ue: 0\nce: 0\nde: 0\ntrailing',
                    'ue: 1\nce: 0\nde: 0\n','ue: 0\nce: 0\nde: 1\n')):
                def bad_sample():
                    sample=deepcopy(measured)
                    sample['cards'][2]['errors']['umc']=run.telemetry.ras(raw,'umc')
                    return sample
                def isolated(name):
                    return file(f'bad-{i}.'+name if name in ('queue','hw.jsonl','submit.json') else name)
                with patch.object(run.telemetry,'read',side_effect=bad_sample), \
                     patch.object(run.time,'monotonic_ns',side_effect=[m+100,m+300,m+400]):
                    count+=rejects(run.submit,command['command'],isolated)
                stop.assert_not_called()
                require(not isolated('submit.json').exists(),'malformed hardware reached submission')
            def sample_at(age):
                file('start.frame').write_bytes(b' '.join(
                    [*heat.split()[:-1],str(m-age).encode()])+b'\n')
            for age in (0,1,1_999_999):
                sample_at(age)
                def early(name):
                    return file(f'early-{age}.'+name if name in ('queue','hw.jsonl','submit.json') else name)
                with patch.object(run.time,'monotonic_ns',side_effect=[m+100,m+300,m+400]):
                    count+=rejects(run.submit,command['command'],early)
                stop.assert_not_called()
                require(not early('submit.json').exists(),'premature watcher reached submission')
            sample_at(2_000_000)
            try:run.submit(command['command'],file)
            except RuntimeError as err:require(str(err)=='intercepted','unexpected failure')
            stop.assert_called_once()
            require(stop.call_args.args==(command['command'],) and stop.call_args.kwargs['cwd']==run.WORK
                    and stop.call_args.kwargs['env']['TAIL']=='60'
                    and json.loads(file('hw.jsonl').read_text())==frame and not file('submit.json').exists(),
                    'submission before command or clock verification')
    return count

def main():
    slug='r2633b'
    sample=json.loads((ROOT/'slots-control-ledger.json').read_text())[slug]['job']
    log=(PROJECT/'prod/work/cards'/f'{slug}.log').read_text()
    frames=[json.loads(line) for line in (ROOT/f'{slug}.hw.jsonl').read_bytes().splitlines()]
    rid=sample['id']
    job=identity([sample],rid,slug)
    verified,_=launcher(log,slug,job,ROOT/slug)
    result='OBSERVED_MATCH '+str(ROOT/slug/'result.json')
    # The exact success line from the pinned three-argument print call.
    launcher(log.replace(result,result+' '),slug,job,ROOT/slug)
    print('historical serial launcher, clock and ledger replay',hardware(frames,job))
    rejected=rejects(identity,[sample,sample],rid,slug)+rejects(identity,[],rid,slug)
    rejected+=recorded_tail(slug,log.encode())+resource_bounds()
    for k,v in dict(mask=1,uid=-1,cards=[False,True,2],op='check',purpose='hy41-prod-fake',
                    max_sec=179,campaign=0,loads=True,power_cap=201,changed=False,id='0'*32).items():
        rejected+=rejects(identity,[dict(job,**{k:v})],rid,slug)
    with patch('slots_receipt.subprocess.check_output') as broker,patch('slots_receipt.time.sleep'):
        broker.return_value=json.dumps(dict(jobs=[dict(job,state='reserved')]))
        rejected+=rejects(drained,rid,slug)
        broker.return_value=json.dumps(dict(jobs=[job]))
        require(drained(rid,slug)==job,'drain check failed')
    for fault in ('[vegajet::kfd] QUARANTINE rank=2','release refused','SDMA fence timeout',
                  'shutdown failed','not drained'):
        rejected+=rejects(launcher,log+'\n'+fault,slug,job,ROOT/slug)
    for suffix in ('  ','\t',' false','\n'+result,'x'):
        rejected+=rejects(launcher,log.replace(result,result+suffix),slug,job,ROOT/slug)
    for changed in (log+log,log.replace('OBSERVED_MATCH','error'),log.replace(rid,'f'*32),
                    log.replace('peak memory C','peak C'),log.replace('reserved','drained')):
        rejected+=rejects(launcher,changed,slug,job,ROOT/slug)
    prefix=json.dumps({'job':verified},indent=2)
    for changed in ('',prefix+' trailing\n',prefix+'\n'+prefix+'\n',
                    prefix.replace('"mask": 7','"mask": 1, "mask": 7')+'\n',
                    prefix.replace('"mask": 7','"m\\u0061sk": 1, "mask": 7')+'\n',
                    '{"job": null, "job": '+json.dumps(verified)+'}\n'):
        rejected+=rejects(grant,changed+'STRIPED_RAS_START 1100\n',job)
    for k,v in dict(uid=False,mask=7.0,cards=[False,1,2],id='f'*32,power_cap=201,
                    mclk_mhz=1139,state='drained',changed=job['changed'],extra=1).items():
        bad=json.dumps(dict(job=dict(verified,**{k:v})))+'\nOBSERVED_MATCH x\n'
        rejected+=rejects(grant,bad,job)
    for problem in ('missing','uid','ue','de','ce','one','pause','mem','junction','cap','clocks',
                    'zero','start','mclk','sclk','warm'):
        f=deepcopy(frames)
        c=f[1]['cards'][-1]
        if problem=='missing':f[1]['cards'].pop()
        if problem=='uid':c['uid']='0'*16
        if problem in ('ue','de','ce'):c['errors']['umc'][problem]=1
        if problem=='one':f=f[:1]
        if problem=='pause':f[1]['monotonic_ns']+=8_000_000_000
        if problem=='mem':c['mem_mC']=72000
        if problem=='junction':c['junction_mC']=81000
        if problem=='cap':c['watts']=201
        if problem=='zero':c['mclk']=0
        if problem=='mclk':c['mclk']=1000
        if problem=='sclk':c['sclk']=1726
        if problem=='warm':f[0]['cards'][-1]['mem_mC']=56500
        if problem=='clocks':
            for t in f:t['cards'][0]['sclk']=None
        if problem=='start':f=f[4:]
        rejected+=rejects(hardware,f,job)
    t=frames[0]['monotonic_ns']
    heat=f'53 65 113 0 {t-100000000}\n'.encode()
    pre=dict(mode='managed',result='preflight_passed',blocked_by=[],jobs=[],
             queue_clear_cards=[0,1,2],requested=[0,1,2],grants_ownership=False)
    sample=t+1_000_000
    frames=list(map(bracket,frames))
    for width in (2,4):rejected+=recorder(frames[0],pre,heat,width)
    for wrong in ('slots2','slots4','slots1bad','slots3bad','slots4-bad','slots4BAD',
                  'slots2'+'a'*15,'slots4../a','slots2bad\n'):
        rejected+=rejects(route,wrong)
    c=frames[16]['monotonic_ns']
    end=frames[-3]['monotonic_ns']
    monitor=dict(start_ns=c,end_ns=end,launch=dict(sample_ns=c+100,before_ns=c+200,after_ns=c+300),
                 ras=dict(samples=len(frames)-18,last_ns=end-50))
    inner=[dict(start_ns=r['monotonic_ns'],end_ns=r['monotonic_ns']-50,cards=[
        dict(uid=a['uid'],errors=deepcopy(a['errors']),cap_uw=int(a['watts']*1000000))
        for a in r['cards']]) for r in frames[16:-2]]
    # These are clock-correlation unit inputs only. Per-pulse timing and
    # RAS record validity are separately exercised by test_batch_monitor.
    inner[-1]['start_ns']-=100
    for row in inner[:-1]:row['end_ns']+=100
    started=frames[0]['epoch']+13
    elapsed=(end-c)/NS+4
    good=[pre,heat,sample,frames,monitor,inner,job,verified,started,elapsed]
    correlate(*good)
    for ix,value in [(0,dict(pre,mode='closed')),(0,dict(pre,jobs=[job])),
                     (0,dict(pre,grants_ownership=0)),(1,heat.replace(b'113',b'126')),
                     (2,t+650000001),(2,t-1),(4,dict(monitor,start_ns=t)),
                     (4,dict(monitor,end_ns=frames[-1]['monotonic_ns']+1)),(5,inner[:-1]),
                     (6,dict(job,changed=job['created']+16)),(6,dict(job,changed=job['created']+181)),
                     (7,dict(verified,changed=job['created']+15)),
                     (8,started-6),(8,started+8),(8,True),(9,False),(9,0.0),(9,146.0),
                     (9,elapsed-5),(9,elapsed+8)]:
        args=deepcopy(good)
        args[ix]=value
        rejected+=rejects(correlate,*args)
    for key,value in [('uid',''),('cap_uw',199000000),('errors',{})]:
        args=deepcopy(good)
        args[5][0]['cards'][-1][key]=value
        rejected+=rejects(correlate,*args)
    for alter in ('missing','empty','duplicate','backwards','wide','jump'):
        args=deepcopy(good)
        row=args[3][4]
        if alter=='missing':del row['clock']
        if alter=='empty':row['clock']=[]
        if alter=='duplicate':row['clock'].append(row['clock'][-1])
        if alter=='backwards':row['clock'][2]=row['clock'][0]-1
        if alter=='wide':row['clock'][2]+=MAX_SHIFT_NS
        if alter=='jump':row['clock'][1]+=2*NS
        rejected+=rejects(correlate,*args)
    # Queue wait is outside the 180 s grant. Reuse 300 seconds of identical
    # synthetic admission card values ahead of the historical observer.
    waited=deepcopy(good)
    # Interior one-second waits follow the previous clock bracket.
    waiting=[bracket(dict(frames[0],epoch=frames[0]['epoch']-delta*1.000001,
                          monotonic_ns=t-delta*(NS+1000))) for delta in range(300,0,-1)]
    waited[3]=waiting+frames[1:]
    waited[1]=f'53 65 113 0 {t-300*NS-100000000}\n'.encode()
    waited[2]-=300*NS
    waited[6]['created']-=300
    waited[7]['created']-=300
    hardware(waited[3],waited[6])
    require(correlate(*waited)['wait_seconds']==300,'queue wait counted against reservation')
    print('PASS',rejected,'negative controls, no new measurement or hardware activity')

if __name__=='__main__':main()
