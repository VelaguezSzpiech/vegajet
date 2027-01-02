cd /srv/dev-bulk/builds/m5n/mtpfast/work/acc; for n in 0 1; do sh ../../../wins/work/gq.sh m5n-mtp-text$n 298 sh gen$n.sh; grep -c '^VJ_M5N_RESULT' gen$n.log; tail -1 gen$n.log | cut -c1-120; done
