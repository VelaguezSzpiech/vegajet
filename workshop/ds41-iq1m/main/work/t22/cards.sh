cd /srv/dev/projects/ds41-iq1m/main/work/t22
run(){ n=$1; shift; timeout 110 gpuq run --cards 0,1,2 --wait 30 --max-sec 80 --purpose iq1m-$n -- env VJ_ALLOW_GPU=1 python3 -B /srv/dev-bulk/vj-ds41-swarm/live_ds41/08c4a71e/guarded.py "$@" > $n.log 2>&1; rc=$?; echo "$n rc=$rc $(grep -vE 'manifest ok' $n.log | tail -3 | tr '\n' '|' | cut -c1-400)"; return $rc; }
D=$PWD; H=$PWD/../hs22
run csa $D/iq_csa_probe --tp3 $H && run index $D/iq_index_probe --tp3 $H && run kv $D/iq_kv_probe --tp3 $H && run chain $D/iq_kv_probe --chain $H; run ffn $D/ds41_iq1m_card_verify --verify-kernels $H
