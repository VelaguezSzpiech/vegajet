cd /srv/dev/projects/ds41-iq1m/clprefill/work; L="systemd-run --user --scope -q -p MemoryMax=3000M -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19"
$L bash bounds44.sh pre44 > scr/ends-bounds44b.log 2>&1; echo "bounds rc=$?"; tail -1 scr/ends-bounds44b.log
VJ_TIGHT=1 $L ./test_bounds44 $PWD/pre44/mod > scr/tight44.log 2>&1; echo "tight rc=$?"; tail -1 scr/tight44.log
rm -f order/p1200-*.tsv; VJ_ORDER_DUMP=order/p1200 $L ./test_bounds44 $PWD/pre44/mod > scr/order44-dump.log 2>&1; echo "dump rc=$?"; $L python3 order44.py > scr/order44.log 2>&1; echo "order rc=$?"; tail -1 scr/order44.log
$L ./test_bounds44 $PWD/pre43/mod >scr/neg43.log 2>&1; echo "neg43 rc=$? (1 wanted)"
