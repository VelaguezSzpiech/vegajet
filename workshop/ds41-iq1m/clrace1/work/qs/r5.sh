cd /srv/dev/projects/ds41-iq1m/clrace1/work/qs
for a in "d20 1 8192 8192" "d28 1 8192 8192" "d28 2 12288 0" "q 0 4096 0" "d28 1 8192 6144" "q 0 6144 0"; do set -- $a; echo "== $a"; N=9 TO=3000 bash sim.sh $1 $1_$2_$3_$4 $2 $3 $4 01 | grep -E "FAIL|HIP|vj_|used"; done
cd ../ch; for c in 0 1 2; do N=9 TO=3000 bash sim.sh oaob oaob_$c $c 0101 | grep -E "PASS|FAIL|HIP|vj_|used"; done
