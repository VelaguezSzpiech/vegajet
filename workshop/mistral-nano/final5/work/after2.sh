cd /srv/dev-bulk/builds/m5n/final5/work
while pgrep -x nll_bin >/dev/null; do sleep 5; done
sh ../../wins/work/gq.sh m5n-final5-real2 298 sh real2.sh; uptime; python3 ../../final/work/realshow.py real2.log | cut -c1-140; R=../../wins/work/par40/ref; python3 ../../wins/work/cmpn.py $R got32 22; tail -1 real2.log | cut -c1-120
