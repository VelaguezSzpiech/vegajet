cd /srv/dev/projects/ds41-iq1m/main/work/t43; W=$PWD/..
chk(){ if ! grep -q FAIL $1.log && grep -q PASS $1.log && ! grep -q STOPPED $1.log; then echo "ok $1 pass=$(grep -c PASS $1.log)"; else echo "BAD $1"; grep -E 'FAIL|STOPPED|differs|far' $1.log | head -4 | cut -c1-200; tail -2 $1.log | cut -c1-200; return 1; fi; }
EXTRA="VJ_IQ_SHORT_WAVE=1 MRI=1" bash run.sh idx46 90 $PWD/iq_index_probe --direct $W/hs46; chk idx46; sleep 10
cd $W; B="VJ_IQ_LIST=1 VJ_IQ_QUERY=1"; N="VJ_IQ_LIST=1 VJ_IQ_SHORT_WAVE=1 VJ_IQ_STREAMS=1 VJ_IQ_DIRECT=1"
bash trial.sh t43 a46 hs46 $B; sleep 12
bash trial.sh t43 a46host hs46 $N VJ_IQ_QUERY=1; sleep 12
bash trial.sh t43 a46tp hs46 $N VJ_IQ_QUERY_TP=1
