#!/usr/bin/env python3
"""CPU only. Replay the three R5/S4 disassemblies on synthetic N32 waves.
Not a GPU simulator: inject segment pointers + geometry before the dense
preheader and observe accumulator registers at the split-store boundary.
"""
from pathlib import Path
import ctypes as C
import re
from collections import Counter
import numpy as np

fma = C.CDLL('libm.so.6').fmaf
fma.argtypes = [C.c_float]*3
fma.restype = C.c_float

def fused(x,y,z):
    return np.fromiter((fma(a,b,c) for a,b,c in zip(x,y,z)),np.float32,count=len(x))

def regs(s):
    if '[' not in s: return [s]
    lo,hi = map(int,s[2:-1].split(':'))
    return [s[0]+str(i) for i in range(lo,hi+1)]

def decode(name):
    lines=Path(name+'.dis').read_text().splitlines()
    ins=[s.partition('//')[0].strip() for s in lines]
    start=next(i for i,s in enumerate(ins) if s.startswith('buffer_load_dwordx4'))
    end=next(i for i in range(start,len(ins)) if ins[i].startswith('s_cbranch'))
    stores=[s.split(', ')[1] for s in ins[end:] if s.startswith('global_store_dword ')][:5]
    assert len(set(stores))==5 and ins[89].startswith('s_load_dwordx2 s[0:1]')
    def parse(s):
        op,_,rest=s.partition(' ')
        return op,rest.replace(' offen','').split(', ')
    lead=list(map(parse,ins[90:start]))
    body=list(map(parse,ins[start:end+1]))
    cnt=Counter(op for op,_ in body)
    mult=2 if name=='base' else 1
    assert cnt['v_dot4_i32_i8']*mult==80 and cnt['v_fmac_f32_e32']*mult==10
    print(name,'per 64 K:',len(body)*mult,'instructions;',
          'SMEM',sum(v for k,v in cnt.items() if k.startswith('s_load'))*mult,
          'VMEM',sum(v for k,v in cnt.items() if k.startswith('buffer_load'))*mult,
          'wait',cnt['s_waitcnt']*mult,'VALU',sum(v for k,v in cnt.items() if k.startswith('v_'))*mult)
    return lead,body,stores

programs={n:decode(n) for n in ('base','v0','v1')}

def replay(name,m,n0,group,split,xb,wq,wd):
    pre,body,stores=programs[name]
    # First two segment pointer loads have completed (virtual base addresses zero).
    # Inject row group at the quotient/remainder boundary, before *5 and min.
    reg=dict(s0=0,s1=0,s2=n0//64*4+split,s8=0,s9=0,s10=0,s11=0,s33=6912,
             v0=np.arange(64,dtype=np.int64))
    a=52 if name=='v0' else 56
    reg.update({f's{a}':group,f's{a+2}':m,f's{a+3}':n0})
    sm=set(); vm=[]
    def val(k):
        if k[0] not in 'sv': return int(k,0)
        assert k not in sm and all(k not in pending for pending in vm), (name,k,'early read')
        return reg[k]
    def run(seq):
        for op,args in seq:
            dst,*src=args
            if op=='s_nop': continue
            if op=='s_waitcnt':
                if 'lgkmcnt(0)' in dst: sm.clear()
                match=re.search(r'vmcnt\((\d+)\)',dst)
                if match: del vm[:max(0,len(vm)-int(match[1]))]
                continue
            if op.startswith('s_load_'):
                lo,hi=regs(src[0]); assert val(hi)==0
                addr=int(val(lo))+val(src[1]); targets=regs(dst)
                assert addr%4==0 and 0<=addr<=xb.nbytes-4*len(targets)
                assert not sm.intersection(targets)
                reg.update(zip(targets,xb[addr//4:addr//4+len(targets)])); sm.update(targets)
                continue
            if op.startswith('buffer_load_'):
                addr=val(src[0])+val(src[2]); targets=regs(dst)
                assert not any(set(targets)&pending for pending in vm)
                if op=='buffer_load_dwordx4':
                    assert src[1]=='s[0:3]'
                    addr=addr-n0*3072
                    assert (addr>=0).all() and (addr%16==0).all() and (addr+16<=wq.nbytes).all()
                    for i,k in enumerate(targets): reg[k]=wq[addr//4+i]
                else:
                    assert op=='buffer_load_ushort' and src[1] in ('s[24:27]','s[52:55]')
                    addr=addr-n0*192
                    assert (addr>=0).all() and (addr%2==0).all() and (addr+2<=wd.nbytes).all()
                    reg[dst]=wd[addr//2]
                vm.append(set(targets));continue
            if op.startswith('s_cmp'):
                u,v=map(val,args)
                pred={'s_cmpk_lg_i32':u!=v,'s_cmp_gt_u32':u>v}[op];continue
            if op.startswith('s_cbranch_'): return pred==op.endswith('1')
            if op=='s_addk_i32':src=[dst,*src]
            x,*rest=map(val,src)
            if rest:y=rest[0]
            if op in ('s_addk_i32','s_add_i32','s_add_u32','s_addc_u32'): result=int(x)+int(y)
            elif op in ('s_mul_i32','v_mul_u32_u24_e32'): result=x*y
            elif op in ('s_and_b32','v_and_b32_e32'):result=x&y
            elif op=='s_min_u32':result=min(x,y)
            elif op=='s_lshr_b32':result=x>>y
            elif op=='s_mov_b32':result=x
            elif op=='v_mov_b32_e32':result=np.full(64,x,np.float32)
            elif op=='v_lshl_or_b32':result=(x<<y)|rest[1]
            elif op=='v_or_b32_e32':result=x|y
            elif op=='v_dot4_i32_i8':
                # Interpret each 32-bit dot operand as four signed bytes.
                q=x.view(np.int8).reshape(64,4).astype(np.int32)
                p=np.asarray([y],np.uint32).view(np.int8).astype(np.int32)
                result=q@p+rest[1]
            elif op=='v_cvt_f32_i32_e32':result=x.astype(np.float32)
            elif op=='v_cvt_f32_f16_e32':result=x.view(np.float16).astype(np.float32)
            elif op=='v_mul_f32_e32':result=x.view(np.float32)*y
            elif op=='v_fmac_f32_e32':result=fused(x,y,val(dst))
            else:raise AssertionError((op,args))
            reg[dst]=result
    run(pre)
    iters=24 if name=='base' else 12
    for i in range(iters):assert run(body)==(i+1<iters)
    assert not sm and not vm
    return np.stack([reg[k] for k in stores])

rng=np.random.default_rng(1175)
checks=0
for m,n0 in [(8,0),(10,64),(20,6848),(23,3072),(30,4352)]:
    x=rng.integers(-128,128,(m,96,32),dtype=np.int8)
    w=rng.integers(-128,128,(64,96,32),dtype=np.int8)
    xs=rng.uniform(-.135,.135,(m,96)).astype(np.float32)
    ds=rng.uniform(-.25,.25,(64,96)).astype(np.float16)
    x[0,0]=-128; w[0,0]=-128; w[32,1]=127; x[-1,-1]=127
    xs[1,::11]=0; ds[63,::13]=-0.; ds[31,::9]=np.float16(2.**-18)
    # Independently serialize natural [column,block,K] into N32 planes.
    wq=w.reshape(2,32,96,2,16).transpose(0,2,3,1,4).copy().view(np.uint32).ravel()
    wd=ds.reshape(2,32,96).transpose(0,2,1).copy().view(np.uint16).ravel()
    xb=np.concatenate([x.reshape(m,3072).view(np.uint32),xs.view(np.uint32)],axis=1).ravel()
    # Direct, unpacked 32-wide integer products and serial binary32 FMA.
    dots=np.einsum('ruk,nuk->urn',x.astype(np.int32),w.astype(np.int32)).astype(np.float32)
    factors=xs.T[:,:,None]*ds.astype(np.float32).T[:,None,:]
    for split in range(4):
        ref=np.zeros((m,64),np.float32)
        for u in range(split*24,split*24+24):
            ref=fused(dots[u].ravel(),factors[u].ravel(),ref.ravel()).reshape(m,64)
        for group in range((m+4)//5):
            first=min(group*5,m-5)
            for name in programs:
                got=replay(name,m,n0,group,split,xb,wq,wd)
                np.testing.assert_array_equal(got.view(np.uint32),ref[first:first+5].view(np.uint32))
                checks+=got.size
    print('PASS R5 S4 M',m,'n0',n0,'all lanes, groups, splits, all three disassemblies')
print('PASS',checks,'bitwise accumulator checks incl. overlapping tail rows')

# Geometry proof for the other legal specializations, not ISA replay of unbuilt variants.
for r in (4,5,6):
    for s in (4,8):
        chunk=96//s
        for m in range(8,31):
            groups=(m+r-1)//r
            writes=np.zeros((108,s,m),np.int8)
            for wave in range(108*s*groups):
                nr,g=divmod(wave,groups); tile,split=divmod(nr,s)
                m0=g*r; first=min(m0,m-r)
                assert first>=0 and first+r<=m
                writes[tile,split,m0:first+r]+=1
            assert (writes==1).all()
        for split in range(s):
            first=split*chunk
            indices=[]
            for t in range(0,chunk,2):
                u=first+t
                assert u*32%64==0 and u*32+64<=3072 and 3072+u*4+8<=3456
                indices.extend((u,u+1))
            assert indices==list(range(first,first+chunk))
print('PASS geometry M=8..30 R=4/5/6 S=4/8 N=6912; pair bounds/order and unique stores')
