#!/usr/bin/env python3
"""ptrtab.py OUT  table 'kernel arg_bytes offset,offset,...' of all 64-bit integer and pointer fields of every kernel argument block,
from clang's own record layouts (device side). Read by Device::args_in_buffers (VJ_KERNARG_POINTERS)."""
import glob, os, re, subprocess, sys, json
from concurrent.futures import ThreadPoolExecutor
S='/srv/dev/projects/ds41-iq1m/clprefill/src'; C='/opt/rocm-6.4.1/'
t=open(S+'/cmake/hsaco_manifest.cmake').read(); M={}
for m in re.finditer(r'^vj_hsaco_register\(NAME (\S+)\s+SRC (\S+)([^)]*)\)',t,re.M):
    f=re.search(r'FLAGS(.*?)(?:WHEN_EXISTS|LANE|$)',m[3],re.S); M[m[1]]=(m[2],f[1].split() if f else [])
names=[n for n in M if n.startswith('vj_ds41_tile_') or 'down_rows' in n]
WIDE=re.compile(r'(\*|\bunsigned long\b|\buint64_t\b|\bsize_t\b|\blong\b)')
def run(n,extra):
    src,fl=M[n]
    p=subprocess.run(['nice',C+'bin/hipcc','--offload-arch=gfx906','--cuda-device-only','-fsyntax-only','-O3','-std=c++17','-I'+S,'-I'+S+'/include',*fl,*extra,S+'/'+src],capture_output=True,text=True)
    if p.returncode: raise SystemExit(n+' '+p.stderr[-400:])
    return p.stdout
def one(n):
    lay={}
    for b in run(n,['-Xclang','-fdump-record-layouts-complete']).split('*** Dumping AST Record Layout')[1:]:
        L=[l for l in b.split('\n') if re.match(r'\s*\d+(:\S+)? \|',l)]
        head=re.match(r'\s*0 \| (?:struct|class|union) (.*?)(?: \(empty\))?$',L[0])
        if not head: continue
        size=re.search(r'sizeof=(\d+)',b); fields=[]
        for l in L[1:]:
            m=re.match(r'\s*(\d+) \|(\s+)(.+?) (\w+)$',l)
            if m: fields.append((int(m[1]),len(m[2]),m[3]))
        lay[head[1]]=(int(size[1]) if size else 0,fields)
    ast=''.join('\n'+run(n,['-Xclang','-ast-dump','-Xclang','-ast-dump-filter='+q,'-fno-color-diagnostics']) for q in (['vj_','kfd_'] if n=='vj_kfd_base' else ['vj_'])); out={}
    for blk in re.split(r'\nDumping |^Dumping ',ast):
        h=re.search(r'FunctionDecl .*? (\w+) \'void \(',blk)
        if not h or 'CUDAGlobalAttr' not in blk: continue
        off=0; ptr=[]
        for q in re.finditer(r"^[|`]-ParmVarDecl .*?'([^']+)'(?::'([^']+)')?",blk,re.M):
            ty=re.sub(r'\bconst\b|\bstruct\b|\b__restrict\b','',q[2] or q[1]).strip()
            c=[k for k in lay if k==ty] or [k for k in lay if k.endswith('::'+ty)]
            if c:
                size,fl=lay[c[0]]; off=(off+7)//8*8
                for o,ind,f in fl:
                    a=re.search(r'\[(\d+)\]',f)
                    if WIDE.search(f): ptr+= [off+o+8*i for i in range(int(a[1]) if a else 1)]
                off+=size
            else:
                w=8 if WIDE.search(ty) else 4 if re.search(r'int|float|unsigned',ty) else None
                if w is None: raise SystemExit(f'{n}:{h[1]} unknown type {ty}')
                off=(off+w-1)//w*w
                if w==8: ptr.append(off)
                off+=w
        out[h[1]]=(off,sorted(set(ptr)))
    return out
T={}
with ThreadPoolExecutor(2) as ex:
    for n,r in zip(names,ex.map(one,names)):
        for k,v in r.items():
            if k in T and T[k]!=v: raise SystemExit(f'{k}: two layouts {T[k]} {v}')
            T[k]=v
assert all(v[0]<=512 and all(o%8==0 for o in v[1]) for v in T.values())
P=S+'/core/kernarg_pointers.inc'; old=open(P).read(); add=[]
for k in sorted(T):
    size,ptr=T[k]; w=sum(1<<o//8 for o in ptr)
    if k=='vj_ds41_tile_hcout': w|=1<<9 # pad:pad2 hold the address of the three scales (tile ABI)
    if '{"%s",'%k not in old: add.append('{"%s", %du, 0x%xull},'%(k,size,w))
open(P,'w').write(old.rstrip('\n')+'\n'+'\n'.join(add)+'\n'); print(len(add),'added')
