cd /srv/dev/projects/ds41-iq1m/main/work/t51; W=$PWD/..; M=$(ls /srv/ai/work/*iq1m/*00001-of*.gguf)
while pgrep -f "bash.*t(50|51)/(queue|diag).sh" >/dev/null; do sleep 4; done; sleep 10
S="VJ_IQ_QUERY=1 VJ_IQ_PAUSE_SEC=45 VJ_IQ_SITES=1 VJ_IQ_PREFILL_POST=1 VJ_IQ_PREFILL_PAIR=1"
p(){ n=$1; shift; EXTRA="$S $*" bash run.sh $n 300 $PWD/iq_prefill_decode --compare $M $W/t26/split26/use.place $W/hs42p $W/t26/in26/fit-code.in 129 > /dev/null; echo "$n: $(grep -E 'prefill comparison|FAIL|STOPPED|129 rows' $n.log | tr '\n' ';' | cut -c1-300)"; sleep 12; }
L="VJ_IQ_PREFILL_LEAN=1 VJ_IQ_PREFILL_WIDE=1 VJ_IQ_PREFILL_OVERLAP=1"
p q42pair
p q42lean $L
p q42all $L VJ_IQ_PREFILL_Q5X4=1 VJ_IQ_PREFILL_HC8=1
