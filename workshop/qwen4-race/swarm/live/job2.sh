#!/bin/bash
# job.sh main|park|turbo RELEASE LOGDIR: one gpuq job of staging checks of an installed release. Run through gpuq with all three cards.
D=$(dirname "$(readlink -f "$0")"); what=$1 R=$2 L=$3; PORT=8190; PD=/srv/ai/work/qwen4-park-test
gpuq verify || exit 9
mkdir -p $L
ras() { echo "RAS $1: $(cat /sys/bus/pci/drivers/amdgpu/0000:*/ras/umc_err_count /sys/bus/pci/drivers/amdgpu/0000:*/ras/gfx_err_count /sys/bus/pci/drivers/amdgpu/0000:*/ras/mmhub_err_count | grep -E '^(ue|de):' | tr '\n' ' ')"; }
watch_server() { local swap=0 rss=0; while kill -0 $SP 2>/dev/null; do
    read s r < <(awk '/VmSwap/{s=$2} /VmRSS/{r=$2} END{print s+0, r+0}' /proc/$SP/status 2>/dev/null)
    [ "${s:-0}" -gt $swap ] && swap=$s; [ "${r:-0}" -gt $rss ] && rss=$r; echo "VmSwap_max_kB=$swap VmRSS_max_kB=$rss" > $L/mem_$1; sleep 2; done; }
start() { # name chats ctx flags...
    name=$1; shift; local c=$1 x=$2; shift 2; local t0=$SECONDS
    $R/serve.sh $PORT $c $x high "$@" > $L/server_$name.log 2>&1 & SP=$!
    for i in $(seq 900); do curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null && break; kill -0 $SP 2>/dev/null || { echo "server $name ended"; tail -20 $L/server_$name.log; return 1; }; sleep 0.5; done
    echo "server $name ready after $((SECONDS - t0)) s"; watch_server $name & WP=$!; }
stop() { kill -INT $SP; for i in $(seq 120); do kill -0 $SP 2>/dev/null || break; sleep 0.5; done; kill -0 $SP 2>/dev/null && { echo "server does not stop"; kill -9 $SP; }; wait $SP; echo "server $name stopped, rc $?; $(cat $L/mem_$name)"; kill $WP 2>/dev/null; }
files() { echo "park folder $(stat -c %a $PD), files:"; stat -c '%a %s %n' $PD/* 2>/dev/null | awk '{n++; m[$1]++; s+=$2} END{printf "%d files, %.1f GiB, modes", n, s/2^30; for (k in m) printf " %s x%d", k, m[k]; print ""}'; }
ras before
case $what in
main)
    rm -rf $PD
    start main 30 122880 --park-dir $PD --park-gb 16 --park-idle-sec 30 || exit 1
    echo "== new live_test"; timeout 900 $R/live_test.py $PORT; echo "live_test rc $?"
    echo "== exact and concurrency"; timeout 1500 python3 $D/check.py $PORT exact 1,4,8,16,30; echo "exact rc $?"
    files; stop ;;
park)
    rm -rf $PD
    start ref 30 122880 || exit 1
    timeout 600 python3 $D/check.py $PORT talk $L/talk_ref.json; echo "== 30 at once, for the step time"; timeout 600 python3 $D/check.py $PORT exact 30; stop; grep "^decoding" $L/server_ref.log
    start park 4 122880 --park-dir $PD --cache-gb 0.25 --park-idle-sec 3 || exit 1
    timeout 600 python3 $D/check.py $PORT talk $L/talk_park.json; python3 $D/check.py diff $L/talk_ref.json $L/talk_park.json; files; stop
    start again 4 122880 --park-dir $PD --cache-gb 0.25 --park-idle-sec 3 || exit 1
    timeout 600 python3 $D/check.py $PORT talk $L/talk_again.json; python3 $D/check.py diff $L/talk_ref.json $L/talk_again.json; files; stop
    start old 4 32768 --park-dir $PD || exit 1
    echo "== live_test of the release of 23 December"; timeout 600 /srv/dev/opt/vegajet-qwen4/ccb80696-ablit/live_test.py $PORT; echo "old live_test rc $?"; stop
    rm -rf $PD ;;
long)
    rm -rf $PD
    start ref 30 122880 || exit 1
    timeout 900 python3 $D/check.py $PORT long $L/long_ref.json; stop
    start long 30 122880 --park-dir $PD --park-idle-sec 30 || exit 1
    timeout 900 python3 $D/check.py $PORT long $L/long_park.json; python3 $D/check.py diff $L/long_ref.json $L/long_park.json; files; stop
    rm -rf $PD ;;
turbo)
    start turbo 30 122880 --turbo || exit 1
    timeout 900 python3 $D/check.py $PORT exact 1,4,4,4; echo "(turbo writes other words, differences are expected)"; stop ;;
esac
ras after
