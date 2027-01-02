cd /srv/dev/projects/ds41-iq1m/main/work/t51; W=$PWD/..; M=$(ls /srv/ai/work/*iq1m/*00001-of*.gguf)
while pgrep -f "bash.*t(49|50)/queue.sh" >/dev/null; do sleep 4; done; sleep 10
chk(){ if ! grep -q FAIL $1.log && grep -q PASS $1.log && ! grep -q STOPPED $1.log; then echo "ok $1 pass=$(grep -c PASS $1.log)"; else echo "BAD $1"; grep -E 'FAIL|STOPPED|differs|far' $1.log | head -4 | cut -c1-200; tail -2 $1.log | cut -c1-200; return 1; fi; }
N="VJ_IQ_LIST=1 VJ_IQ_QUERY=1 VJ_IQ_SHORT_WAVE=1 VJ_IQ_STREAMS=1 VJ_IQ_DIRECT=1 VJ_IQ_CRITICAL=1 VJ_IQ_SCREEN=1 VJ_IQ_EIGHT=1 VJ_IQ_FULL_GU=1 VJ_IQ_BF64=1"
bash run.sh ffn51 80 $PWD/ds41_iq1m_card_verify --verify-kernels $W/hs51; chk ffn51 || exit 1; sleep 8
EXTRA="VJ_IQ_EIGHT=1 VJ_IQ_PLANES=1" bash run.sh pl51 80 $PWD/iq_planes_probe --tp3 $W/hs51; chk pl51 || exit 1; sleep 8
EXTRA="VJ_IQ_SHORT_WAVE=1 VJ_IQ_MID_RADIX=1 VJ_IQ_COMPACT_RADIX=1 MRI=1" bash run.sh idx51 90 $PWD/iq_index_probe --direct $W/hs51; chk idx51; python3 -B ../../src/tools/iq_index_report.py idx51.log | grep -E '1048576|DERIVED' | cut -c1-110; sleep 10
cd $W; bash trial.sh t51 d51 hs51 $N; sleep 12
bash trial.sh t51 d51host hs51 $N VJ_IQ_HANDOFF=1 VJ_IQ_QA64=1; sleep 12
bash trial.sh t51 d51push hs51 $N VJ_IQ_HANDOFF=1 VJ_IQ_QA64=1 VJ_IQ_MIRROR=1 VJ_IQ_GATHER=1; sleep 12
cd t51; EXTRA="VJ_IQ_QUERY=1 VJ_IQ_PAUSE_SEC=45 VJ_IQ_SITES=1 VJ_IQ_PREFILL_POST=1 VJ_IQ_PREFILL_PAIR=1 VJ_IQ_PREFILL_LEAN=1 VJ_IQ_PREFILL_WIDE=1 VJ_IQ_PREFILL_OVERLAP=1 VJ_IQ_PREFILL_Q5X4=1 VJ_IQ_PREFILL_HC8=1" bash run.sh pre51 300 $PWD/iq_prefill_decode --compare $M $W/t26/split26/use.place $W/hs51 $W/t26/in26/fit-code.in 129; chk pre51; tail -3 pre51.log | cut -c1-400
