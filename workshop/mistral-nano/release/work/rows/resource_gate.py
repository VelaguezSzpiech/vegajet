"""Bound the resources of every entry point in both wide modules."""
from pathlib import Path
import re, subprocess
root=Path(__file__).resolve().parent
for mode in (10,20):
    abi={1:488 if mode==10 else 528,2:336 if mode==10 else 376}
    for part in range(1,6):
        co=root/f'long20_vj_m5n_r{mode}_{part}.co'
        size=subprocess.check_output(['size','-A',str(co)],text=True)
        text=int(re.search(r'^\.text\s+(\d+)',size,re.M)[1])
        if text>24576: raise SystemExit(f'{co}: text {text}')
        meta=subprocess.check_output(['llvm-readelf-18','--notes','--wide',str(co)],text=True)
        count=2 if part in (1,3) else 1
        for field,limit in [('vgpr_count',40),('vgpr_spill_count',0),('sgpr_spill_count',0),('private_segment_fixed_size',0)]:
            values=list(map(int,re.findall(r'\.'+field+r':\s+(\d+)',meta)))
            if len(values)!=count or max(values)>limit: raise SystemExit(f'{co}: {field} {values}')
            if field=='vgpr_count': vgpr=values
        if part in abi and list(map(int,re.findall(r'\.kernarg_segment_size:\s+(\d+)',meta)))!=[abi[part]]*count:
            raise SystemExit(f'ABI mismatch: {co}')
        print(f'{co.name} text={text} vgpr={vgpr} spills=0 private=0')
