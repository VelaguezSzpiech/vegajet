cd /srv/dev/projects/ds41-iq1m/main/work/t50; W=$PWD/..; M=$(ls /srv/ai/work/*iq1m/*00001-of*.gguf)
while pgrep -f "bash.*t4[79]/queue.sh" >/dev/null; do sleep 4; done; sleep 10
chk(){ if ! grep -q FAIL $1.log && grep -q PASS $1.log && ! grep -q STOPPED $1.log; then echo "ok $1 pass=$(grep -c PASS $1.log)"; else echo "BAD $1"; grep -E 'FAIL|STOPPED|differs|far' $1.log | head -4 | cut -c1-200; tail -2 $1.log | cut -c1-200; return 1; fi; }
N="VJ_IQ_LIST=1 VJ_IQ_QUERY=1 VJ_IQ_SHORT_WAVE=1 VJ_IQ_STREAMS=1 VJ_IQ_DIRECT=1"
bash run.sh ffn50 80 $PWD/ds41_iq1m_card_verify --verify-kernels $W/hs50; chk ffn50 || exit 1; sleep 8
S="VJ_IQ_QUERY=1 VJ_IQ_PAUSE_SEC=45 VJ_IQ_SITES=1 VJ_IQ_PREFILL_POST=1"
p(){ n=$1; shift; EXTRA="$S $*" bash run.sh $n 300 $PWD/iq_prefill_decode --compare $M $W/t26/split26/use.place $W/hs50 $W/t26/in26/fit-code.in 129; chk $n; tail -3 $n.log | cut -c1-400; sleep 12; }
p presites
p prepair VJ_IQ_PREFILL_PAIR=1
p preall VJ_IQ_PREFILL_PAIR=1 VJ_IQ_PREFILL_LEAN=1 VJ_IQ_PREFILL_WIDE=1 VJ_IQ_PREFILL_OVERLAP=1
cd $W; bash trial.sh t50 c50 hs50 $N VJ_IQ_CRITICAL=1 VJ_IQ_SCREEN=1
sleep 12; bash trial.sh t50 c50opts hs50 $N VJ_IQ_CRITICAL=1 VJ_IQ_SCREEN=1 VJ_IQ_EIGHT=1 VJ_IQ_FULL_GU=1 VJ_IQ_BF64=1
