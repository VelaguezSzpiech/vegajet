cd /srv/dev/projects/ds41-iq1m/clrace1/work/ch
for c in 0 1; do N=9 TO=3000 bash sim.sh oaob oaob_$c $c 011 | grep -E "PASS|FAIL|HIP|vj_|used"; done
cd ../qs
for a in "qa 2 12288 4096" "qa 2 12288 0" "qa 1 8192 4096" "q 0 4096 0"  "qa 1 8192 8192"; do set -- $a; echo "== $a"; N=9 TO=3000 bash sim.sh $1 $1_$2_$4 $2 $3 $4 01 | grep -E "PASS|FAIL|HIP|vj_|used"; done
