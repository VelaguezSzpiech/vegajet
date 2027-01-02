#!/bin/bash
# merged_lines.sh DIR   the command lines that run_merged.sh would give to card.sh (from the sandbox copy), run with the test programs against the stand-in, then the judge on their logs. It must name ONLY faults that zeros make. CPU only; needs merged_sandbox.sh DIR before.
set -u; D=$1; W=/srv/dev/projects/hy41-flash/prefill/work; M=/srv/dev-bulk/builds/hy41/prefill/merged; V=/srv/dev-bulk/builds/hy41/prefill/order; O=$M/real; export TMPDIR=$M/tmp
printf '#!/bin/bash\nwhile [ "$1" != -- ]; do shift; done; shift; printf "%%s\\0" "$@" > $CMD_OUT\n' > $D/card.sh; echo 45 > $D/temp; w=$(grep -oE "W=$D/w\.[A-Za-z0-9]+;" $D/run.sh | head -1); w=${w#W=}; w=${w%;}; [ -d "$w" ] || exit 9; [ ! -e $w/NO-CARDS ] || mv $w/NO-CARDS $w/stopped-before;      # the marker of the sandbox itself, never the real one
 : > $D/cardlog
for k in ref long short; do n=merged-lines-$k-$$; CMD_OUT=$D/$k.cmd bash $D/run.sh $n $k -p prefill-merged > $D/$k.out 2>&1 || { echo "run script refused: $(tail -1 $D/$k.out)"; exit 3; }
  mapfile -d '' -t A < $D/$k.cmd; for i in "${!A[@]}"; do case ${A[i]} in $O/hy41_merged) A[i]=$V/merged_replay;; $O/hy41_prefill_engine) A[i]=$M/release_replay;; */memguard.sh) g=$i;; esac; [[ ${A[i]} != --prompt-rest && ${A[i]} != --pause ]] || A[i+1]=1; done
  unset "A[$g]" "A[$((g+1))]"; if [ $k != ref ]; then x=$M/index.txt; r=; else x=$M/index_rel.txt; r=VJ_REAL_READS=1; fi
  printf '%s\n' "${A[@]}" | grep -q "^$O/hy41_" && { echo "real program in the line"; exit 9; }
  /srv/dev/projects/hy41-flash/heavy.sh env $r VJ_HY41_RAM_MAP=1 SLIDE_K=66 CWSR=20930560 MODINDEX=$x VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 timeout 1500 "${A[@]}" > $D/$k.log 2>&1; rc=$?; printf 'x\tprefill\t%s\tcards\trc=%s\ty\tz\t%s\n' $k $rc $D/$k.log >> $D/cardlog; echo "$k rc=$rc $(grep -m1 FATAL $D/$k.log | cut -c1-200)"; done
for k in long short; do echo "== judge $k"; CARD_LOG=$D/cardlog python3 -I $W/merged_judge.py $k $D/$k.log $D/ref.log; done
