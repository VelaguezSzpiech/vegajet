cd /srv/dev/projects/ds41-iq1m/main/work/t41; W=$PWD/..
chk(){ if [ "$(grep -c 'FAIL' $1.log)" = 0 ] && grep -q PASS $1.log && ! grep -q STOPPED $1.log; then echo "ok $1 pass=$(grep -c PASS $1.log)"; else echo "BAD $1"; grep -E 'FAIL|STOPPED|rror' $1.log | head -5 | cut -c1-200; tail -3 $1.log | cut -c1-200; return 1; fi; }
EXTRA=VJ_IQ_PLANES=1 bash run.sh planes 80 $PWD/iq_planes_probe --tp3 $W/hs41; chk planes || exit 1; sleep 8
for h in 41 42; do bash run.sh ffn$h 80 $W/t22/ds41_iq1m_card_verify --verify-kernels $W/hs$h; chk ffn$h || exit 1; sleep 8; done
# prefill probes do not gate the decode trials
bash run.sh pre 80 $PWD/iq_prefill_probe --tp3 $W/hs41; chk pre; sleep 8
bash run.sh preidx 90 $PWD/iq_prefill_index_probe --tp3 $W/hs41; chk preidx; sleep 10
cd $W; B="VJ_IQ_LIST=1 VJ_IQ_QUERY=1"
bash trial.sh t41 a41 hs41 $B; sleep 12
bash trial.sh t41 a42 hs42 $B; sleep 12
bash trial.sh t41 a42mix hs42 $B VJ_IQ_MIX=1; sleep 12
bash trial.sh t41 a42both hs42 $B VJ_IQ_MIX=1 VJ_IQ_EARLY_SHARED=1
