#!/usr/bin/env python3
"""Opcode histogram diff between two hsaco (per kernel). Usage: ophist.py old new"""
import subprocess, sys, re, collections
OD="/opt/rocm/llvm/bin/llvm-objdump"
def hist(p):
    out=subprocess.check_output([OD,"-d","--mcpu=gfx906",p],text=True)
    k=None; h={}
    for l in out.splitlines():
        m=re.match(r'^[0-9a-f]+ <(.+)>:',l)
        if m: k=m.group(1); h[k]=collections.Counter(); continue
        m=re.match(r'^\s+([a-z_0-9]+)\b[^/]*//',l)
        if m and k: h[k][m.group(1)]+=1
    return h
a,b=hist(sys.argv[1]),hist(sys.argv[2])
for k in sorted(set(a)|set(b)):
    ca,cb=a.get(k,collections.Counter()),b.get(k,collections.Counter())
    d={o:(ca[o],cb[o]) for o in set(ca)|set(cb) if ca[o]!=cb[o]}
    print(f"== {k}: old {sum(ca.values())} ins, new {sum(cb.values())} ins")
    for o,(x,y) in sorted(d.items()): print(f"   {o:32s} {x:5d} -> {y:5d}")
