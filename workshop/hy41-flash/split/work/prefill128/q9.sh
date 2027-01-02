cd /srv/dev/projects/hy41-flash/split/work/prefill128
timeout 2000 python3 -B gj.py j2 sh_down:128 router:128 routed_up:128 qa_gate:256+kv_a:128 rd_sh:256+router:128 out:512
echo DONE
