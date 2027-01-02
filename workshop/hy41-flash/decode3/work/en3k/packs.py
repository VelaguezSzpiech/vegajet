#!/usr/bin/env python3
# packs.py IN OUT   code list of the drafted passes with engram3 out of split's pack-krow-attn.txt: the five Engram launches of 2..4 rows become three, the one-row pass takes the lines of nx-attn-en3.txt
import sys
H='vj_hy41_'; out=[]
drop={'rkt_close','rkt_engram','close_t','engram_parallel_g'}      # rk_site stays: it follows rk_begin
tgt={'rkt_close':'rkt_engram_rows','close_t':'site_engram_x','engram_parallel_g':None,'rkt_engram':None}
for l in open(sys.argv[1]):
    h,k,w,t=l.split(); k=k.removeprefix(H); t=[x.removeprefix(H) for x in t.split(',')]
    if k in drop: continue
    if k=='rkt_engram_rows': t=['rows_q8s8s_k4','rows_q8s8s_k3','rows_q8s8s_k2']
    elif k=='engram_rows_t': t=['site_en_kv']
    elif k in('rows_q8s8_k4','rows_q8s8_k3','rows_q8s8_k2'): t=['site4_rows64_relay','rkt_engram_rows']      # an Engram layer can follow the experts
    else: t=[y for x in t for y in [tgt.get(x,x)] if y]
    out.append(f"{h} {H+k} {w} {','.join(x if x in('-','self') else H+x for x in t) or '-'}")
out+=[f'SPREAD {H}rows_q8s8s_k{k} 384 {H}site_engram_rows_x' for k in (4,3,2)]
out+=[f'PACK {H}site_engram_rows_x 64 {H}rmi_in4_k4,{H}rmi_in4_k3,{H}rmi_in4_k2',f'PACK {H}site_en_kv 160 {H}site4_rows64',f'PACK {H}site_engram_x 32 {H}lin_in16']
open(sys.argv[2],'w').write('\n'.join(out)+'\n')
