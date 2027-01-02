#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Retained pulse bytes with synthetic, correlated CPU-only RAS ticks and no device."""
import hashlib
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parent))
import batch_monitor as batch
from test_stripe_watch import cards,rejected

def scans_for(prefix):
    """Fit each synthetic scan between the previous publication and this pulse."""
    events=prefix.splitlines()
    child,=[batch.attest.CHILD.fullmatch(line) for line in events if line.startswith('HY41CHILD ')]
    cold,_,_,after,_=map(int,child.groups())
    pulses=[list(map(int,l.split()[1:])) for l in events if l.startswith('HY41PULSE ')]
    rows=[]
    earliest=after
    for i,(_,start,written,*_) in enumerate(pulses):
        lower=(pulses[i-1][2]+200_000_000 if i else 0) if i<=cold else earliest
        if i>cold:earliest=max(earliest+150_000_000,written)
        t=max(lower+1,start-1_000_000)
        assert lower<t<start-1
        rows.append(dict(seq=i,start_ns=t,end_ns=min(t+100000,start-1),cards=cards()))
    t=max(earliest,rows[-1]['start_ns']+150_000_000)+1_000_000
    rows.append(dict(seq=len(pulses),start_ns=t,end_ns=t+100000,cards=cards()))
    return rows

def stage_fixture(root,width):
    """Real paired startup, with exact byte bounds for relocated striped arenas."""
    import re
    from decimal import Decimal as D
    def read(name,pin):
        body=(root/name/'server.log').read_bytes()
        assert hashlib.sha256(body).hexdigest()==pin
        rows=[l for l in body.decode().splitlines() if l.startswith(
            ('STAGE ','experts ','loaded ','card ','draft weights on ','ENGRAM ','q8s ','ORDER of the weights:'))]
        assert len(rows)==17
        return rows
    paired=read('slots2a1','6172c9ed0ccfa5240860cafb0f74829089f538a8307951e23e98206bca401109')
    serial=read('serialfour1a','52ffd8855c61ee0bf1ca72d74743cf186f34f12aa1fe2330492b619dba4a6ad6')
    if width==4:
        for i in (4,5,6,8,9,10):
            def used(line):return D(re.search(r'arena ([0-9.]+) of ',line)[1])
            a=used(serial[i])
            b=used(paired[i])-D(2340096000)/2**30
            delta=D(1458456576)/2**30
            lo=max(a,b)-D('.0005')+delta
            hi=min(a,b)+D('.0005')+delta
            assert lo<hi and round(lo,3)==round(hi,3)
            paired[i]=paired[i].split('arena ')[0]+f'arena {lo:.3f} of 28.322 GiB used'
    return '\n'.join(paired)+'\n'

def stage_tests(root):
    count=0
    for width in (2,4):
        text=stage_fixture(root,width)
        lower=49_250_000_000+55_500_000
        summary=batch.stages(text,width,lower)
        assert summary['earliest_ready_ns']==lower
        assert summary['stage_centers_ns']==[14_600_000_000,47_600_000_000,49_300_000_000,49_300_000_000]
        count+=rejected(lambda:batch.stages(text,width,lower-1))
        count+=rejected(lambda:batch.stages(text,6-width,lower))
        lines=text.splitlines(True)
        for i,line in enumerate(lines):
            for replacement in ('',line+line,' '+line):
                bad=''.join(lines[:i]+[replacement]+lines[i+1:])
                count+=rejected(lambda:batch.stages(bad,width,lower))
            if i:
                bad=''.join(lines[:i-1]+[line,lines[i-1]]+lines[i+1:])
                count+=rejected(lambda:batch.stages(bad,width,lower))
        for before,after in (('14.6 s:','014.6 s:'),('29.6 s','29.60 s'),('29.6 s','33.2 s'),
                ('68.79 GiB','68.78 GiB'),('47.6 s:','14.5 s:'),('49.3 s: draft','47.5 s: draft'),
                ('49.3 s: table','49.2 s: table'),('49.3 s: table','52.0 s: table'),
                ('0.056 s','0.057 s'),('0.056 s','0.0560 s'),('8.30 GiB','8.29 GiB'),
                ('8.30 GiB, 0.0','8.30 GiB, 0.2'),(' in RAM ',' not in RAM ')):
            bad=text.replace(before,after)
            assert bad!=text
            count+=rejected(lambda:batch.stages(bad,width,lower))
        # The lower end of each rounded bin is feasible even when the
        # printed sums exceed the displayed stage by one tenth.
        delayed=text.replace('29.6 s','33.1 s').replace('8.30 GiB, 0.0','8.30 GiB, 0.1')
        assert batch.stages(delayed,width,lower+50_000_000)['earliest_ready_ns']==lower+50_000_000
        count+=rejected(lambda:batch.stages(delayed,width,lower+49_999_999))
    return count

def main(root,scratch=None):
    data=(root/'aftersplit1/server.log').read_bytes()
    assert hashlib.sha256((root/'aftersplit1/live.json').read_bytes()).hexdigest()==(
        'a46d6e47c657ddcc0b631d0366925974ca4b5441bac8084ab0c8e60a48bcafb0')
    record=json.loads((root/'aftersplit1/live.json').read_bytes())
    assert hashlib.sha256(data).hexdigest()==record['server_sha256']
    h,m=batch.attest.CHANNEL.finditer(data)
    err=data[m.end():m.end()+int(m[3])]
    proof=batch.attest.NATIVE.search(err)
    body=err[proof.end():].replace(b'/srv/dev-bulk/builds/hy41/prod/live/',
                                   (str(root/'live6n-readonly')+'/').encode())
    prefix=err[:proof.start()].decode()
    def inner(blob):
        return prefix+f'HY41NATIVE {len(blob)} {hashlib.sha256(blob).hexdigest()}\n'+blob.decode()
    text=inner(body)
    pulses=[list(map(int,l.split()[1:])) for l in prefix.splitlines() if l.startswith('HY41PULSE ')]
    rows=scans_for(prefix)
    samples=[r['start_ns'] for r in rows]
    stdout=(f'STRIPED_RAS_START {samples[0]}\nPRIVATE_MODE fixture\n'
            f'STRIPED_RAS_END {samples[-1]+120000} {len(rows)}\n')
    with tempfile.TemporaryDirectory(dir=scratch or root) as tmp:
        folder=Path(tmp)
        f=folder/'ras.jsonl'
        def encode(ticks):
            return ''.join(json.dumps(r)+'\n' for r in ticks)
        pristine=encode(rows)
        f.write_text(pristine)
        # A standalone stream fixture cannot pass as a production launch.
        cases=stage_tests(root)+rejected(lambda:batch.parse(folder,stdout,text))
        result=batch._parse_streams(folder,stdout,text)
        assert result['frames']==record['pulses']['count'] and result['peaks']==record['peaks']
        assert result['loaded_modules']==record['loaded_modules']
        # Check both the ordinary startup and a delayed first cold pulse.
        # The scan after launch may begin at the same tick, never earlier.
        original=prefix
        for cold in (0,3):
            if cold:
                lines=original.splitlines()
                delayed_lines=[lines[0]]
                for i in range(cold):
                    start=pulses[0][1]-(cold-i)*250_000_000
                    delayed_lines.append(f'HY41PULSE {i} {start} {start+1_000_000} 57 59 111 0')
                for line in lines[1:]:
                    if line.startswith(('HY41PULSE ','HY41CHILD ')):
                        label,i,rest=line.split(' ',2)
                        delayed_lines.append(f'{label} {int(i)+cold} {rest}')
                    else:delayed_lines.append(line)
                assert delayed_lines[-1]=='peak HBM, junction, VrMem1 raw [50, 58, 111]'
                delayed_lines[-1]='peak HBM, junction, VrMem1 raw [57, 59, 111]'
                prefix='\n'.join(delayed_lines)+'\n'
            ticks=scans_for(prefix)
            delayed=inner(body)
            frame=(f"STRIPED_RAS_START {ticks[0]['start_ns']}\nPRIVATE_MODE fixture\n"
                   f"STRIPED_RAS_END {ticks[-1]['end_ns']+20000} {len(ticks)}\n")
            f.write_text(encode(ticks))
            launch=batch._parse_streams(folder,frame,delayed)['launch']
            assert launch['sequence']==cold
            after=launch['after_ns']
            for delta in (0,-1):
                changed=deepcopy(ticks)
                changed[cold+1]['start_ns']=after+delta
                f.write_text(encode(changed))
                if delta:cases+=rejected(lambda:batch._parse_streams(folder,frame,delayed))
                else:assert batch._parse_streams(folder,frame,delayed)['launch']==launch
            for index,ns in [(cold+2,after+5_000_000),
                             (-1,pulses[-1][2]+1_000_000)]+(
                                 [(1,pulses[0][1]-(cold*250_000_000)+20_000_000)] if cold else []):
                changed=deepcopy(ticks)
                changed[index].update(start_ns=ns,end_ns=ns+100000)
                f.write_text(encode(changed))
                cases+=rejected(lambda:batch._parse_streams(folder,frame,delayed))
        # A long scheduler delay inside one publish can shrink adjacent
        # scan spacing without violating the producer's loop cadence.
        ticks=[dict(start_ns=t,end_ns=t+1) for t in (1,98_000_000,150_000_002,300_000_002)]
        batch.cadence(ticks,[(1,2),(98_000_000,98_000_002),(150_000_002,150_000_004)],
                      dict(sequence=0,after_ns=2))
        for width in (2,4):
            times=(f'PRIVATE_BATCH slots={width} context=262144 format=0 target_only=1 prefill_serial=1 '
                   'common_steps=1 first_us=30.012 last_us=30.012\n'
                   f'PRIVATE_STEP i=0 slots={width} start_us=10.001 end_us=30.012\n')
            assert batch.timeline(times,width,1)==[(10001,30012)]
            for old,new in (('30.012','30.0120000000000000001'),('30.012','30.013'),
                            ('10.001','010.001'),('10.001','10.00'),('10.001','10.0010')):
                cases+=rejected(lambda:batch.timeline(times.replace(old,new,1),width,1))
        prefix=original
        f.write_text(pristine)
        for bad in (text[:-1],text+text,text.replace('HY41CHILD','drop',1),text.replace('HY41PULSE 2 ','HY41PULSE 7 ',1),
                    text.replace('local stop 126','local stop 133'),text.replace('HY41CHILD 0','HY41CHILD 1'),
                    text.replace(' 0\nHY41CHILD',' 1\nHY41CHILD'),text.replace('peak HBM','peak'),
                    text.replace('HY41PULSE 5','thermal pause 1234 [65, 77, 114]\nHY41PULSE 5',1),
                    inner(body.replace(b'vj_hy41_step',b'vj_hy41_test',1)),inner(body[11:]),
                    inner(body.replace(b'/live6n-readonly/',b'/live6k-readonly/',1)),
                    inner(body+b'watcher trip 133 local stop 126\n'),
                    inner(body+b'OVERLAY exact: 3783942144 of 3783942144 bytes, COMPLETE\n'),
                    inner(body+b'HY41DECODE control\n')):
            assert bad!=text
            cases+=rejected(lambda:batch._parse_streams(folder,stdout,bad))
        for bad in (stdout[:-1],stdout+stdout,stdout.replace('PRIVATE_MODE','X'),stdout+'HY41PULSE x\n',
                    stdout.replace('STRIPED_RAS_START ','STRIPED_RAS_START 0'),
                    stdout.replace('STRIPED_RAS_END ','STRIPED_RAS_END 0'),
                    stdout.replace(str(samples[0]),str(samples[0]-1)),
                    stdout.replace('STRIPED_RAS_END','END'),stdout.replace('STRIPED_RAS_START','START'),
                    stdout.replace(str(len(rows))+'\n',str(len(rows)-1)+'\n'),
                    stdout.replace('PRIVATE_MODE','OVERLAY on\nPRIVATE_MODE'),
                    stdout.replace('PRIVATE_MODE','HY41ROUND\nPRIVATE_MODE'),
                    stdout.replace('PRIVATE_MODE','--hy41-decode\nPRIVATE_MODE')):
            cases+=rejected(lambda:batch._parse_streams(folder,bad,text))
        for wrong in (encode(rows[:-1]),encode(rows[1:]),encode(rows[:10]+rows[11:]),pristine.replace('"ue": 0','"ue": 1',1),
                      pristine.replace('"ce": 0','"ce": 1',1),pristine.replace('"de": 0','"de": 1',1),
                      pristine.replace('200000000','201000000',1),pristine[:-1],pristine+pristine):
            f.write_text(wrong)
            cases+=rejected(lambda:batch._parse_streams(folder,stdout,text))
        print('PASS CPU',len(pulses),'retained pulse records',len(rows),'synthetic RAS scans',
              cases,'rejected corruptions. No device activity.')

if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else None)
