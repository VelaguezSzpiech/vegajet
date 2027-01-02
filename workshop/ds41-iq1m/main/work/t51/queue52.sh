cd /srv/dev/projects/ds41-iq1m/main/work; N="VJ_IQ_LIST=1 VJ_IQ_QUERY=1 VJ_IQ_SHORT_WAVE=1 VJ_IQ_STREAMS=1 VJ_IQ_DIRECT=1 VJ_IQ_CRITICAL=1 VJ_IQ_SCREEN=1 VJ_IQ_EIGHT=1 VJ_IQ_FULL_GU=1 VJ_IQ_BF64=1"
bash t51/run.sh ffn52 80 $PWD/t51/ds41_iq1m_card_verify --verify-kernels $PWD/hs52
if grep -qE 'FAIL|STOPPED' t51/ffn52.log || ! grep -q PASS t51/ffn52.log; then echo "BAD ffn52, no trials"; else echo "ok ffn52 pass=$(grep -c PASS t51/ffn52.log)"; sleep 10
bash trial.sh t51 e52 hs52 $N; sleep 12
bash trial.sh t51 e50 hs50 $N; sleep 12
bash trial.sh t51 e52host hs52 $N VJ_IQ_HANDOFF=1 VJ_IQ_QA64=1; sleep 12
bash trial.sh t51 e52push hs52 $N VJ_IQ_HANDOFF=1 VJ_IQ_QA64=1 VJ_IQ_MIRROR=1 VJ_IQ_GATHER=1; sleep 12; fi
bash t51/diag.sh; bash t51/pre.sh
