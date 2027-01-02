#!/bin/bash
# gap2.sh: second card job of the gap test, card 2, COMMAND PROGRAMS (PM4): NOT before the owner's yes and before gap1 has been read. Process 1: programs of ONE
# launch only. Process 2, only if process 1 ended well: chains of launches, arguments in registers last. Memory error counters and kernel log before and after; the second process starts only if the first ended well.
set -u; O=/srv/dev-bulk/builds/hy41/plain2; Q=/srv/dev-bulk/builds/hy41/q8/hs/q8s_attn/q8s_attn.hsaco; S=/srv/dev-bulk/builds/hy41/q8/hs/sub/vj_hy41_q8s_sub.hsaco; T=$(mktemp); b0=$(date +%s)
export VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1; unset GAP_NO_CLOCKS VJ_QUEUE_DESCRIBED VJ_VRAM_AQL_RING
ras() { for d in /sys/bus/pci/devices/0000:{0c,45,48}:00.0; do for f in umc gfx sdma mmhub; do echo "$(basename $d) $f $(tr '\n' ' ' < $d/ras/${f}_err_count 2>/dev/null)"; done; done; }
klog() { journalctl -k --no-pager -o cat --since "@$b0" 2>/dev/null | grep -E 'amdgpu|kfd' | grep -iE 'fault|error|reset|hang|timeout|preempt|illegal'; }
ras > $T; rc=0
echo "== process 1: programs of one launch"; timeout -k 3 20 $O/hy41_gap --gpu 1 $O/mod/vj_kfd_base.hsaco $O/mod/vj_hy41_gap.hsaco $Q $S || rc=$?
if [ $rc = 0 ] && [ -z "$(klog)" ]; then echo "== process 2: chains"; sleep 10; timeout -k 3 40 $O/hy41_gap --gpu PR $O/mod/vj_kfd_base.hsaco $O/mod/vj_hy41_gap.hsaco $Q $S || rc=$?; else echo "process 2 not started"; fi
ras | diff $T - && echo "RAS unchanged" || { echo "RAS MOVED"; rc=9; }; rm -f $T
k=$(klog); [ -z "$k" ] && echo "kernel log clean" || { echo "KERNEL LOG: $k"; rc=9; }
[ $rc = 0 ] && echo "PASS gap2.sh"; exit $rc
