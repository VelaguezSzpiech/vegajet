cd /srv/dev/projects/ds41-iq1m/main/work/t43; W=$PWD/..; M=$(ls /srv/ai/work/*iq1m/*00001-of*.gguf)
sleep 20; while pgrep -f 'bash.*t43/queue.sh' >/dev/null; do sleep 5; done; sleep 12
for n in 129 2000; do EXTRA="VJ_IQ_QUERY=1 VJ_IQ_PAUSE_SEC=45" bash run.sh pre$n $((n>500?800:300)) $PWD/iq_prefill_decode --compare $M $W/t26/split26/use.place $W/hs42 $W/t26/in26/fit-code.in $n
grep -E 'MEASURED (tile|M1 rows|equal)|FAIL|PASS|STOPPED|peak' pre$n.log | cut -c1-230; grep -q 'comparison PASS' pre$n.log || exit 1; sleep 12; done
