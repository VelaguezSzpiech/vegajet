#!/bin/bash
# chain1.sh   behind g7: gate/up with part2 into guc, down IQ3_XXS, both checks, both simulator runs
cd /srv/dev/projects/hy41-flash/ffn/codepack; O=/srv/dev-bulk/builds/hy41/ffn/rows; W=../work/rows
OUT=$O/guc ../../light.sh $W/gu_build.sh; echo "gu build rc $?"; python3 -B $W/regs.py $O/guc/*.hsaco; $W/sums.sh $O/guc
FMTS=18:iq3xxs ../../light.sh $W/down_build.sh; echo "down build rc $?"; python3 -B $W/regs.py $O/down/*.hsaco; $W/sums.sh $O/down
../../light.sh $W/down_probe.sh; echo "down probe rc $?"
MODS=$O/guc $W/gu_check.sh > $W/gu_check.log 2>&1; grep -E "^PASS|^FAIL|FP check" $W/gu_check.log
$W/down_check.sh > $W/down_check.log 2>&1; grep -E "^PASS|^FAIL|FP check" $W/down_check.log
[ -e $O/down5.bin ] || { nice -n 15 python3 -B $W/down_real.py 5 en $O/down5.bin; echo "down5 rc $?"; }
$W/down_sim.sh d5 $O/down5.bin
SIM=tlb MODS=$O/guc $W/gu_sim.sh g8 $O/gu{36,24,10,17,3}.bin
echo CHAIN1 DONE
