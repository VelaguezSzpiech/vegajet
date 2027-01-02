#!/usr/bin/env python3
"""isa.py OBJ SYMBOL: natural loops (back edges) with instruction classes and UPDATE 50 cost: ALU/LDS cycles per wave per iteration."""
import re,subprocess,sys,collections
obj,sym=sys.argv[1:3]
t=subprocess.run(['/opt/rocm/llvm/bin/llvm-objdump','-d','--no-show-raw-insn',f'--disassemble-symbols={sym}',obj],capture_output=True,text=True).stdout
ins=[]
for l in t.splitlines():
    m=re.match(r'\s+(\S+)(.*?)//\s*([0-9A-Fa-f]+):',l)
    if m: ins.append((int(m[3],16),m[1],m[2].strip(),l))
addr={a:i for i,(a,*_) in enumerate(ins)}
def lds(op):
    r=0
    if not op.startswith('ds_'): return 0
    if 'permute' in op: return 6.1
    if 'write' in op: r={'b128':10,'b96':8,'b64':6}.get(op.split('_')[-1],4.2); return r*(2 if '2' in op.split('_')[1] else 1) if 'write2' in op else r
    if 'read2' in op: return 8.1 if 'b64' in op else 4.1
    return {'b128':8.1,'b96':6.1,'b64':4.1}.get(op.split('_')[-1],2.1)
def cls(op):
    if op.startswith('v_'): return 'valu'
    if op.startswith('ds_'): return 'lds'
    if op.startswith(('global_','buffer_','flat_','scratch_')): return 'vmem'
    if op=='s_waitcnt': return 'wait'
    if op=='s_barrier': return 'bar'
    if op.startswith('s_'): return 'salu'
    return 'x'
def summ(a,b):
    c=collections.Counter(); L=0.; A=0.; top=collections.Counter()
    for _,op,_,_ in ins[a:b+1]:
        k=cls(op); c[k]+=1; L+=lds(op); top[op]+=1
        if k=='valu': A+=2.1 if 'mul_lo' in op or 'mul_hi' in op else 1.07
    return c,A,L,top
print(sym,'instr',len(ins),dict(summ(0,len(ins)-1)[0]))
for i,(a,op,arg,l) in enumerate(ins):
    if op.startswith(('s_cbranch','s_branch')):
        m=re.search(r'<[^>]*\+0x([0-9a-f]+)>',l)
        if not m: continue
        base=ins[0][0]; tgt=base+int(m[1],16)
        if tgt<=a and tgt in addr:
            c,A,L,top=summ(addr[tgt],i)
            print(f'loop {tgt-base:#x}..{a-base:#x} n={i-addr[tgt]+1} {dict(c)} ALUcyc={A:.0f} LDScyc={L:.0f}')
            print('    ',' '.join(f'{k}:{v}' for k,v in top.most_common(26)))
