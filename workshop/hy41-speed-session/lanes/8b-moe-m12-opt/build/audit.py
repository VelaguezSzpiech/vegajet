from pathlib import Path
import collections, hashlib, re, subprocess as sp
B=Path(__file__).resolve().parent
S=B.parent/'source'
names=re.findall(r'^vj_hy41_(?:gu_s64|down_rt)_m12_\d+(?:_18)?', (S/'ops/kernels/hsaco_gates.txt').read_text(),re.M)
assert len(names)==9 and sorted(names)==sorted(p.stem for p in B.glob('*.hsaco'))

def check_banks(lines):
    pending=set(); ready=set(); groups=[]; seq=[]; loads=0; dots=0
    for inst in lines:
        if 'lgkmcnt(0)' in inst:
            ready.update(pending); pending.clear()
        regs=[]
        for lo,hi,single in re.findall(r'\bs(?:\[(\d+):(\d+)\]|(\d+)\b)',inst):
            regs.extend([int(single)] if single else range(int(lo),int(hi)+1))
        reserved=[r for r in regs if r>=36]
        if not reserved:continue
        reg=reserved[0]
        if inst.startswith('s_load_dwordx16 '):
            assert reg in (36,52,68,84) and reserved==list(range(reg,reg+16)) and not (set(reserved)&(pending|ready)),inst
            assert not seq,inst
            pending.update(reserved); loads+=1
        else:
            assert inst.startswith('v_dot2_f32_f16 ') and len(reserved)==1 and reg in ready, inst
            ready.remove(reg);seq.append(reg);dots+=1
            if len(seq)==16:
                base=seq[0];assert base in (36,52,68,84)
                assert seq==[base+i+8*j for i in range(8) for j in (0,1)]
                groups.append((base-36)//16);seq=[]
    assert not seq and not pending and not ready and loads==20 and dots==320
    assert groups==[0,1,2,3]*2+[0,1,2]*2+[0,1,2,3]+[0,1],groups

def audit(p,final):
    meta=sp.check_output(['llvm-readelf-18','-n','-S','-W',p],text=True)
    code=sp.check_output(['llvm-objdump-18','-d','--mcpu=gfx906',p],text=True)
    assert meta==p.with_suffix('.meta').read_text() and code==p.with_suffix('.isa').read_text()
    name=p.stem;down='_down_' in name
    def val(k):return int(re.search(r'\.'+k+r':\s+(\d+)',meta).group(1))
    size=int(re.search(r'\.text\s+PROGBITS\s+\w+\s+\w+\s+(\w+)',meta).group(1),16)
    v,s,l,pr,vs,ss=[val(k) for k in ('vgpr_count','sgpr_count','group_segment_fixed_size','private_segment_fixed_size','vgpr_spill_count','sgpr_spill_count')]
    assert val('wavefront_size')==64 and val('max_flat_workgroup_size')==(768 if down else 128)
    assert val('kernarg_segment_size')==(72 if down else 96) and val('kernarg_segment_align')==8
    assert re.search(r'\.name:\s+'+name+r'\s',meta) and 'amdgcn-amd-amdhsa--gfx906' in meta
    assert v<=40 and l<=12288 and size<24576 and pr==vs==ss==0 and '.uses_dynamic_stack: false' in meta
    assert not re.search(r'(?:global|buffer)_load.*\blds\b|scratch_(?:load|store)|<unknown>|flat_load',code)
    lines=[x.split('//')[0].strip() for x in code.splitlines() if '//' in x]
    counts=collections.Counter(line.split()[0] for line in lines)
    assert counts['s_barrier']==(1 if down else 2)
    assert counts['global_load_ubyte']==(0 if final else 4 if down else 5)
    assert counts['global_load_dwordx4']==counts['ds_write_b128']==(1 if down else (l+2047)//2048)
    if down:
        if final:check_banks(lines)
        idx=next(i for i,op in enumerate(lines) if op.startswith('global_load_dword '))
        stop=next(i for i,op in enumerate(lines[idx:],idx) if 'vmcnt(' in op)
        lead=sum(op.startswith('global_load_dword ') for op in lines[idx:stop])
        assert lead==(32 if final else 4),lead
    else:
        assert counts['buffer_load_dwordx4']==(2 if final else 0)
        assert sum(op.startswith('buffer_load') and 'glc' in op for op in lines)==(14 if final else 20)
    # gfx906 resource ceilings, not measured occupancy. 4 SIMDs/CU, 16 WG slots.
    waves=12 if down else 2
    limit=min(10,256//((v+3)//4*4),800//((s+15)//16*16))*4
    resident=waves*min(16,limit//waves,65536//((l+511)//512*512))
    off,length=map(lambda h:int(h,16),re.search(r'\.rodata\s+PROGBITS\s+\w+\s+(\w+)\s+(\w+)',meta).groups())
    assert length==64+l
    lut=p.read_bytes()[off+64:off+length]
    return [v,s,l,size,counts['s_barrier'],counts['s_waitcnt'],counts['global_load_ubyte'],sum(n for op,n in counts.items() if op.startswith('ds_read')),counts['global_load_dwordx4'],resident],counts,lut
print('object | VGPR | SGPR | LDS | .text | barrier | waitcnt | VMEM slot | DS read | LUT x4 | resident wave bound')
checks=[]
for n in names:
    p=B/(n+'.hsaco');base,bc,oldlut=audit(B/'before'/p.name,False);after,ac,newlut=audit(p,True)
    assert oldlut==newlut
    assert all(ac[op]==bc[op] for op in ac.keys() | bc.keys() if 'f32' in op or 'f16' in op)
    for op in ['v_dot2_f32_f16','v_fma_mix_f32','s_load_dwordx16','s_load_dwordx8','global_atomic_add','ds_read_b32','ds_read_u16','ds_read_b64','ds_read2st64_b64']:
        assert bc[op]==ac[op],(n,op,bc[op],ac[op])
    print(n,*[(str(a) if a==b else f'{a}->{b}') for a,b in zip(base,after)],sep=' | ')
    checks.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name)
(B/'SHA256SUMS').write_text('\n'.join(checks)+'\n')
print('PASS: 9 ELF, static gates, launch metadata, down bank load / wait / dot sequence, reduction load window, identical LUT bytes and FP opcode counts')
