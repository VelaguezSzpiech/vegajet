export PYTHONDONTWRITEBYTECODE=1
for s in router:256 kv_a:256 qa_gate:256+kv_a:256 rd_sh:256+router:256 out:512; do LDS=1 ../../../sim.sh timeout 1500 python3 gj.py j3 $s; done
for s in router:256 router:128 kv_a:256 kv_a:128; do ../../../sim.sh timeout 1500 python3 gj.py j3 $s; done
echo DONE
