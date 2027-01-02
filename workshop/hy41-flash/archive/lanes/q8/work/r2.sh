#!/bin/bash
# r2.sh  card job of round 2: all arms, all shapes with the arguments in card memory, four with them in host memory; memory error counters before and after
cd /srv/dev/projects/hy41-flash/q8/work; . ./arms.sh; export HY41_BASE=/srv/dev-bulk/builds/hy41/kexp/hs/base/vj_kfd_base.hsaco; rc=0; t0=$SECONDS
ras() { for d in /sys/bus/pci/devices/0000:{0c,45,48}:00.0; do for f in umc gfx sdma mmhub; do echo "$(basename $d) $f $(tr '\n' ' ' < $d/ras/${f}_err_count 2>/dev/null)"; done; done; }
ras > /tmp/q8ras.$$; echo "RAS before:"; cat /tmp/q8ras.$$
B=/srv/dev-bulk/builds/hy41/q8/bin; P=$B/hy41_q8s_probe3; [ -x $B/hy41_q8s_probe4 ] && P=$B/hy41_q8s_probe4; echo "probe $P"
for m in 1 1 0; do SH=; [ $m = 0 ] && SH=gate_w,q_b_w,k_b_w,q_a
VJ_VRAM_KERNARG=$m $P --gpu "$ARMS" $SH || rc=1; echo "mode $m done after $((SECONDS-t0)) s"; done
ras | diff /tmp/q8ras.$$ - && echo "RAS unchanged" || { echo "RAS MOVED"; rc=9; }; rm -f /tmp/q8ras.$$; exit $rc
