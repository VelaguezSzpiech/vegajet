cd /srv/dev/projects/hy41-flash/split/work/prefill128; export N=64
for px in '{}' '{"fetch":545}' '{"fetch":545,"lat_sm_miss":470}' ; do echo "$px"; PX=$px CH=512 timeout 600 python3 -B g.py sh_down base; PX=$px timeout 600 python3 -B g.py sh_down,kv_a,router base; done
echo "128 rows"; N=128 PX='{"fetch":545,"lat_sm_miss":470}' timeout 900 python3 -B g.py kv_a,router,sh_down base
N=128 PX='{"fetch":545}' CH=512 timeout 900 python3 -B g.py kv_a base
echo "new"; N=64 PX='{"fetch":545}' timeout 900 python3 -B gj.py j2 sh_down:512 kv_a:128 router:128
echo DONE
