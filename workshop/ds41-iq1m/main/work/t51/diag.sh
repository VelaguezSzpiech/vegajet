cd /srv/dev/projects/ds41-iq1m/main/work/t51; W=$PWD/..
while pgrep -f "bash.*t(50|51)/queue.sh" >/dev/null; do sleep 4; done; sleep 10
for s in hs48 hs49 hsd_x hsd_w hsd_xw hsd_ds hsd_all; do bash run.sh gu_$s 60 $PWD/iq_gu_probe --tp3 $W/$s >/dev/null; echo "$s $(grep -hE 'MEASURED|FAIL|STOPPED' gu_$s.log | cut -c1-120)"; sleep 6; done
