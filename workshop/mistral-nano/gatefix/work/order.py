#!/usr/bin/env python3
"""order.py FILE.co kernel lo hi: memory/wait/branch sequence of an instruction range, runs collapsed."""
import re,sys,subprocess
co,k,a,b=sys.argv[1:5]
t=subprocess.run(['/srv/dev/opt/therock-7.12/lib/llvm/bin/llvm-objdump','-d','--no-show-raw-insn','--disassemble-symbols='+k,co],capture_output=True,text=True).stdout
L=[l.split('//')[0].split() for l in t.splitlines() if l.startswith('\t')][int(a):int(b)]
out=[];n=0
for i in L:
    o=i[0]
    if o.startswith(('global_','ds_','flat_','buffer_','s_wait','s_barrier','s_cbranch','s_branch')):
        if n: out.append(f'[{n}]'); n=0
        out.append(o.replace('global_load_','G:').replace('ds_read','L')+(' '+' '.join(i[1:]) if o=='s_waitcnt' else ''))
    else: n+=1
print(' '.join(out))
