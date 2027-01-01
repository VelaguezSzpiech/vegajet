#!/bin/bash
# slot5.sh: wait for DeepSeek's load to come and go, then the full test of r7 (small model, live speed run, owner's commands)
cd /srv/dev-bulk/builds/m5n/release/work/live; ln -sfn ../../release/work/r7 /srv/dev-bulk/builds/m5n/promptcache/work/r7
mkdir -p r4_logs; cp -n one.log live.txt small.txt nano.txt r4_logs/ 2>/dev/null
rm -f /srv/dev-bulk/builds/m5n/.hold_mine
bash /srv/dev-bulk/builds/m5n/promptcache/work/block3.sh r7 small | tee small.txt; grep -q 'SMALL DONE' small.txt || { echo "SLOT OVER: small failed"; exit 1; }
bash live.sh r7 | tee live.txt; grep -q 'LIVE DONE' live.txt || { echo "SLOT OVER: live failed"; exit 1; }
n=/srv/dev-bulk/builds/m5n/nano; sed -i 's|work/r4/|work/r7/|' $n
python3 nano_real.py | tee nano.txt; if grep -qE 'FAIL|STOPPED' nano.txt || ! grep -q PASS nano.txt; then sed -i 's|work/r7/|work/r4/|' $n; echo "nano command failed: back on r4"; else echo "ALL DONE: nano now starts r7"; fi
echo; for c in 0c 45 48; do echo "$c $(grep -h . /sys/bus/pci/devices/0000:$c:00.0/ras/umc_err_count | tr '\n' ' ')"; done; echo "SLOT OVER $(date +%T)"
