cd /srv/dev/projects/ds41-iq1m/main/work/t63; while pgrep -f 'purpose iq1m-i1 ' >/dev/null; do sleep 3; done; python3 -B ../trial.py i1 | cut -c1-200; sleep 10
cd ../t64; T=$PWD; export EXTRA="M6_BASE=$T/../hs50"
f(){ grep -vE 'manifest ok|AllReduce|stats_|QUARANTINE' $1.log | tail -60 | cut -c1-215; sleep 8; }
bash run.sh ap 80 $T/b_attn/iq_attn_m6_probe --gpu $T/hsa; f ap
bash run.sh xp 80 $T/b_experts/iq_m6_probe --tp3 $T/x32v4; f xp
bash run.sh xd 100 $T/b_experts/iq_m6_probe --tp3-diag $T/x32v4; f xd
