#!/bin/bash
# r3.sh  card job of round 3: all arms, all shapes with the arguments in card memory; memory error counters before and after
cd /srv/dev/projects/hy41-flash/q8/work; . ./arms.sh; export HY41_BASE=/srv/dev-bulk/builds/hy41/kexp/hs/base/vj_kfd_base.hsaco; rc=0; t0=$SECONDS
ras() { for d in /sys/bus/pci/devices/0000:{0c,45,48}:00.0; do for f in umc gfx sdma mmhub; do echo "$(basename $d) $f $(tr '\n' ' ' < $d/ras/${f}_err_count 2>/dev/null)"; done; done; }
before=$(ras); echo "RAS before: $before"
P=/srv/dev-bulk/builds/hy41/q8/bin/hy41_q8s_probe7
for m in 0 1; do
echo "Q8 scales code_vram=$m"
VJ_CODE_VRAM=$m VJ_VRAM_KERNARG=1 $P --gpu "$ARMS" || { rc=1; break; }; echo "pass $m done after $((SECONDS-t0)) s"; done
after=$(ras); [[ "$before" == "$after" ]] && echo "RAS unchanged" || { echo "RAS MOVED $after"; rc=9; }; exit $rc
