cd /srv/dev-bulk/builds/m5n/final5/work
sh ../../wins/work/gq.sh m5n-final5-smoke 130 sh smoke.sh; python3 ../../final4/work/show.py; grep -c 'numbers restarted' smoke.log; grep draft-test smokem.log
sh ../../wins/work/gq.sh m5n-final5-real 298 sh real.sh; python3 ../../final/work/realshow.py real.log | cut -c1-140; R=../../wins/work/par40/ref; python3 ../../wins/work/cmpn.py $R got32 22; tail -1 real.log | cut -c1-120
