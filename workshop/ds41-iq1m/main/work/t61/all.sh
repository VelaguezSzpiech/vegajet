# four short card probes with rests; each checks exactness and prints timings
cd /srv/dev/projects/ds41-iq1m/main/work/t61; T=$PWD; export EXTRA="M6_BASE=$T/../hs50"
bash run.sh xp 60 $T/b_experts/iq_m6_probe --tp3 $T/x32v3; sleep 15
bash run.sh xd 60 $T/b_experts/iq_m6_probe --tp3-diag $T/x32v3; sleep 15
bash run.sh ap 60 $T/b_attn/iq_attn_m6_probe --gpu $T/../hs61; sleep 15
bash run.sh fp 60 $T/b_flow/iq_flow_m6_probe --tp3 $T/../hs61
