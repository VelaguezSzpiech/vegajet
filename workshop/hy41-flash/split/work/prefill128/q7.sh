cd /srv/dev/projects/hy41-flash/split/work/prefill128; P="timeout 2000 python3 -B g.py"
$P rd_sh,k_b,v_b e1 base
CH=128 $P routed_up,q_b,k_b,v_b e1
CH=64 $P sh_down,routed_up e1
CH=256 $P out,qa_gate,rd_sh e1
$P out,qa_gate base
echo DONE
