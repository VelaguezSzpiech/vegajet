cd /srv/dev/projects/hy41-flash/split/work/prefill128; export DRAM=450
timeout 2000 python3 -B gj.py j2 qa_gate:256+kv_a:128 rd_sh:256+router:128 out:512 routed_up:128 q_b:128 v_b:128 sh_down:128
timeout 2000 python3 -B g.py qa_gate,kv_a,rd_sh,router,out,routed_up,q_b,v_b,sh_down base
echo DONE
