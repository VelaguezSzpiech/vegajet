cd /srv/dev/projects/ds41-iq1m/main/work/t49; W=$PWD/..
while pgrep -f "bash.*t47/queue.sh" >/dev/null; do sleep 4; done; sleep 10
chk(){ if ! grep -q FAIL $1.log && grep -q PASS $1.log && ! grep -q STOPPED $1.log; then echo "ok $1 pass=$(grep -c PASS $1.log)"; else echo "BAD $1"; grep -E 'FAIL|STOPPED|differs|far' $1.log | head -4 | cut -c1-200; tail -2 $1.log | cut -c1-200; return 1; fi; }
N="VJ_IQ_LIST=1 VJ_IQ_QUERY=1 VJ_IQ_SHORT_WAVE=1 VJ_IQ_STREAMS=1 VJ_IQ_DIRECT=1"
bash run.sh ffn49 80 $PWD/ds41_iq1m_card_verify --verify-kernels $W/hs49; chk ffn49 || exit 1; sleep 8
EXTRA=VJ_IQ_PLANES=1 bash run.sh pl49 80 $PWD/iq_planes_probe --tp3 $W/hs49; chk pl49 || exit 1; sleep 8
cd $W
bash trial.sh t49 b48 hs48 $N; sleep 12
bash trial.sh t49 b49 hs49 $N; sleep 12
bash trial.sh t49 b49crit hs49 $N VJ_IQ_CRITICAL=1 VJ_IQ_SCREEN=1; sleep 12
bash trial.sh t49 b49bal hs49 $N VJ_IQ_CRITICAL=1 VJ_IQ_SCREEN=1 VJ_IQ_BALANCE=1
