#!/usr/bin/env python3
"""stalls.py PROGRAM ARGS...: published simulator, imported unchanged; also prints the counters that forecast leaves out."""
import sys, runpy
P='/srv/dev/projects/irongate/sim'; sys.path.insert(0,P); sys.dont_write_bytecode=True
import card
real=card.launch
def launch(code,name,*a,**k):
    r=real(code,name,*a,**k)
    if 'us' in r and 'quad' in name:
        g=r['groups']; w=g*8
        print(f"COUNTERS {name[17:]} us {r['us']:.2f} start_us {r['start_us']:.2f} per wave: instr {r['instr']/w:.0f} alu {r['alu']/w:.0f} stall_mem {r['stall_mem']/w:.0f} stall_lds {r['stall_lds']/w:.0f} vmem {r['vmem']/w:.0f}; per group: lds {r['lds']/g:.0f} ta {r['ta']/g:.0f} dram_kB {r['dram_b']/1024:.0f}",file=sys.stderr)
    return r
card.launch=launch
sys.argv=[P+'/record.py','--']+sys.argv[1:]
runpy.run_path(P+'/record.py',run_name='__main__')
