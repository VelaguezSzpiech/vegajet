#!/bin/bash
set -eu
f=$1
T=/srv/dev/opt/therock-7.12/llvm/bin
$T/llvm-readelf -n "$f" | python3 -c '
import sys,re
t=sys.stdin.read(); cur={}
for line in t.splitlines():
    s=line.strip()
    m=re.match(r"Name: (\S+)",s)
    if m: cur={"name":m.group(1)}; continue
    for k in ("vgpr_count","sgpr_count","group_segment_fixed_size","private_segment_fixed_size"):
        if s.startswith("."+k+":"):
            cur[k]=s.split(":")[1].strip()
            if k=="group_segment_fixed_size" and "name" in cur:
                print(f"{cur[\"name\"]:34s} V={cur.get(\"vgpr_count\",\"?\"):>3s} S={cur.get(\"sgpr_count\",\"?\"):>3s} LDS={cur.get(\"group_segment_fixed_size\",\"?\"):>6s} SCR={cur.get(\"private_segment_fixed_size\",\"?\"):>4s}")
'
