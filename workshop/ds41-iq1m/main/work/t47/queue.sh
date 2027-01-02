cd /srv/dev/projects/ds41-iq1m/main/work/t47; W=$PWD/..
while pgrep -f "bash.*t43/queue4.sh" >/dev/null; do sleep 4; done; sleep 10
chk(){ if ! grep -q FAIL $1.log && grep -q PASS $1.log && ! grep -q STOPPED $1.log; then echo "ok $1 pass=$(grep -c PASS $1.log)"; else echo "BAD $1"; grep -E 'FAIL|STOPPED|differs|far' $1.log | head -4 | cut -c1-200; tail -2 $1.log | cut -c1-200; return 1; fi; }
B="VJ_IQ_LIST=1 VJ_IQ_QUERY=1"
bash run.sh ffn48 80 $PWD/ds41_iq1m_card_verify --verify-kernels $W/hs48; chk ffn48 || exit 1; sleep 8
EXTRA=VJ_IQ_FULL_GU=1 bash run.sh ffn48full 80 $PWD/ds41_iq1m_card_verify --verify-kernels $W/hs48; chk ffn48full; sleep 8
EXTRA=VJ_IQ_PLANES=1 bash run.sh pl48 80 $PWD/iq_planes_probe --tp3 $W/hs48; chk pl48 || exit 1; sleep 8
EXTRA="VJ_IQ_EIGHT=1 VJ_IQ_PLANES=1" bash run.sh pl48e 80 $PWD/iq_planes_probe --tp3 $W/hs48; chk pl48e; sleep 8
EXTRA="VJ_IQ_SHORT_WAVE=1 MRI=1" bash run.sh idx48 90 $PWD/iq_index_probe --direct $W/hs48; chk idx48; python3 -B ../../src/tools/iq_index_report.py idx48.log | grep -E '1048576|DERIVED' | cut -c1-110; sleep 10
cd $W
bash trial.sh t47 a48 hs48 $B; sleep 12
bash trial.sh t47 a48gather hs48 $B VJ_IQ_MIRROR=1 VJ_IQ_GATHER=1; sleep 12
bash trial.sh t47 a48stripe hs48 $B VJ_IQ_STRIPE=1 VJ_IQ_GATHER=1; sleep 12
bash trial.sh t47 a48opts hs48 $B VJ_IQ_EIGHT=1 VJ_IQ_FULL_GU=1 VJ_IQ_BF64=1
