cd /srv/dev-bulk/builds/m5n/mtpfast/work/acc; while pgrep -f 'acc/gen.sh$' >/dev/null; do sleep 3; done
python3 mkfin.py; sh ../../../wins/work/gq.sh m5n-mtp-states 298 sh fin.sh; ls /srv/ai/work/m5n-scratch/fin | wc -l; tail -1 fin.log | cut -c1-100
cd ..; sh ../../wins/work/gq.sh m5n-mtp-long 298 sh long4.sh; python3 ../src/tests/m5n_fast_emu/requests.py check long4.log
