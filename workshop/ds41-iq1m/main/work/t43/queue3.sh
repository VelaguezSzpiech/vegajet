cd /srv/dev/projects/ds41-iq1m/main/work/t43; W=$PWD/..
sleep 20; while pgrep -f "bash.*t43/queue2.sh" >/dev/null; do sleep 5; done; sleep 12
chk(){ if ! grep -q FAIL $1.log && grep -q PASS $1.log && ! grep -q STOPPED $1.log; then echo "ok $1 pass=$(grep -c PASS $1.log)"; else echo "BAD $1"; grep -E 'FAIL|STOPPED|differs|far' $1.log | head -4 | cut -c1-200; tail -2 $1.log | cut -c1-200; return 1; fi; }
EXTRA=VJ_IQ_PLANES=1 bash run.sh planes 80 $PWD/iq_planes_probe --tp3 $W/hs45; chk planes || exit 1; sleep 8
for h in 45 44; do bash run.sh ffn$h 80 $W/t22/ds41_iq1m_card_verify --verify-kernels $W/hs$h; chk ffn$h || exit 1; sleep 8; done
EXTRA=VJ_IQ_SHORT_WAVE=1 MRI=1 bash run.sh idx 90 $PWD/iq_index_probe --direct $W/hs45; chk idx; python3 -B ../../src/tools/iq_index_report.py idx.log | grep -E '1048576|DERIVED' | cut -c1-110; sleep 10
cd $W; B="VJ_IQ_LIST=1 VJ_IQ_QUERY=1"; N="VJ_IQ_LIST=1 VJ_IQ_SHORT_WAVE=1 VJ_IQ_STREAMS=1 VJ_IQ_DIRECT=1"
bash trial.sh t43 a45 hs45 $B; sleep 12
bash trial.sh t43 a44 hs44 $B; sleep 12
bash trial.sh t43 a45host hs45 $N VJ_IQ_QUERY=1; sleep 12
bash trial.sh t43 a45tp hs45 $N VJ_IQ_QUERY_TP=1
