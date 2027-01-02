# ops16.py   ops of the tiles-of-16 kernels (vj_hy41_pre_*_v8_t16), counted as ops.py does -> ops16.json; the half loop counts twice a block
import re,json,subprocess,glob
s=open('ops.py').read(); m=sorted(glob.glob('/srv/dev-bulk/builds/hy41/prefill/engine_v1[5-8]/mod/vj_hy41_prefill_tiles.hsaco'))[-1]
s=re.sub(r"^M='[^']*'","M='%s'"%m,s,flags=re.M).replace(r'_v7_t(\d)',r'_v8_t(\d+)').replace("'ops.json'","'ops16.json'")
exec(s)
