#!/usr/bin/env python3
# Offline ELF and scheduling model checks. No HIP runtime.
from pathlib import Path
import random, re, json, os, sys, subprocess
assert os.environ['VJ_ALLOW_GPU']=='0' and __debug__
sys.dont_write_bytecode=True
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,'../repo/tools')
import vj_strict_gate as gate
args={'vj_ds41_sol_dual_chain':[160,256], 'vj_ds41_sol_csa':[128], 'vj_ds41_sol_csa_woa':[128,48]}
for src in sorted(Path('.').glob('w59_*.hip')):
    obj=src.with_suffix('.hsaco')
    report=json.loads(src.with_suffix('.json').read_text())
    assert report['ok'] and not report['hazards'] and Path(report['hsaco']).read_bytes()==obj.read_bytes()
    sect=subprocess.check_output(['readelf','-SW',obj],text=True)
    size=int(re.search(r'\.text\s+PROGBITS\s+\w+\s+\w+\s+(\w+)',sect)[1],16)
    assert size<= (20 if 'csa' in src.name else 22)*1024
    asm=subprocess.check_output([gate.LLVM_OBJDUMP,'-d','--mcpu=gfx906',obj],text=True)
    assert not re.search(r'\b(?:flat_\w+|v_mul_lo_u32|s_bfe_i64|scratch_\w+)\b',asm)
    assert 's_sleep' in asm and ('reverse' in src.name or 'global_atomic_xor' in asm)
    notes=gate.parse_amdhsa_notes(str(obj))
    assert {k['name'] for k in notes}==({*list(args)[1:]} if 'csa' in src.name else {next(iter(args))})
    for k in notes:
        name=k['name']; expected=args[name]; a=k['args']; z=len(expected)
        assert [(x['offset'],x['size'],x['value_kind']) for x in a[:z]]==[(sum(expected[:i]),n,'by_value') for i,n in enumerate(expected)]
        assert a[z]['offset']==sum(expected) and a[z]['value_kind']=='hidden_block_count_x'
        assert k['wavefront']==64 and 28<=k['vgpr']<=40 and not (k['vgpr_spill'] or k['sgpr_spill'] or k['scratch'])
        wg=512 if 'dual' in src.name and 'half' not in src.name else 256
        assert ((k['lds']+511)//512*512)*(24//(wg//64))<=65536
        print(obj,name,'text(section/symbol)',size,k['text'],'hidden_x',a[z]['offset'],'VG/SG/LDS',k['vgpr'],k['sgpr'],k['lds'],'PASS')

rng=random.Random(5906)
def cover(items,n): assert sorted(items)==list(range(n))
# All possible numbers e of pre-publication events, including zero and all non-closers.
trials=0
for heads in range(12,23):
    for side in [0,1,2,3,7,23]:
        jobs=1+side+heads*8
        n=max(104,jobs+32)
        for e in range(n):
            z=103+e*256
            z+=1
            got=list(range(n-1-(z>>8),jobs))
            for i in range(n-1-e):
                z+=256
                assert (z&255)==104
                rank=n-1-(z>>8)
                if rank<jobs: got.append(rank)
            assert z==(n-1)*256+104
            cover(got,jobs); trials+=1
print('reverse: PASS',trials,'(head count, side count, early count) cases')

def xor_test(n,owners,queues,mode):
    # Model independent atomic linearization of each word. Release always follows
    # the closer's own delegation; cover late, early, and mixed peers.
    box=[0]*((n+31)//32); got=[]; events=[]
    for w in range(len(box)):
        valid=(1<<min(32,n-w*32))-1
        events.append((w,valid,True))
    for h in owners:
        event=h//32,1<<(h%32),False
        if h in queues: box[event[0]] ^= event[1]
        else: events.append(event)
    if mode==1: events.reverse()
    if mode>1: rng.shuffle(events)
    for w,mask,closing in events:
        both=box[w]&mask
        box[w]^=mask
        while both:
            h=32*w+(both&-both).bit_length()-1
            got.append(h); both&=both-1
    assert not any(box)
    cover(got,n)
    return got
for threads in (512,256):
    n=60*24//(threads//64); p=32*64//threads
    cover([g*32+i*(threads//32)+h for g in range(56) for i in range(32//(threads//32)) for h in range(threads//32)],1792)
    cover([t+i*threads for i in range((1280+threads-1)//threads) for t in range(threads) if t+i*threads<1280],1280)
    for run in range(512):
        got=xor_test(n,list(range(n)),{run%104},run%5)
        rows=(12+run%11)*512; each=threads//8
        proj=[j for h in got if h>=p for j in range(h-p,rows//each,n-p)]
        cover(proj,rows//each)
        ns=run%29
        cover([j for h in got for j in range(ns) if h==1+j%(p-1)],ns)
        assert got.count(0)==1
    print('mail: PASS',n,'x',threads,'512 interleavings, dual rows, collapse, side, ring and projection coverage')
for h0,lh in [(0,22),(22,21),(43,21)]:
    first=h0//8; end=h0+lh; groups=(end+7)//8-first
    workers=[]; prods=[[] for _ in range(groups)]
    for i in range(4*lh+512*groups):
        prod=i<4*lh
        if i>=4*lh+64*groups: continue
        g=(h0+i//4)//8-first if prod else (i-4*lh)//64
        base=(g+first)*8; lo=max(base,h0); need=min(base+8,end)-lo
        home=i-4*(lo-h0) if prod else 4*need+(i-4*lh)%64
        if home>=64: continue
        workers.append(64*g+home)
        if prod: prods[g].append(64*g+home)
    cover(workers,groups*64)
    for alias in (False,True):
        for run in range(256):
            masters={rng.choice(rng.choice(prods))} if alias else {rng.choice(x) for x in prods}
            got=xor_test(64*groups,workers,masters,run%5)
            for tile in got: assert (tile//32)//2==tile//64
    print('CSA: PASS',h0,lh,groups,'groups, both alias modes, 512 mailbox interleavings')
try: xor_test(32,list(range(31)),{0},1)
except AssertionError: print('PASS negative control: removed mailbox participant detected')
else: raise RuntimeError('missing participant not detected')
