cd /srv/dev/projects/hy41-flash/pq2/work; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MODES="nudge h20 z22 3p mix:down mix:ru mix:shared mix:ru+shared mix:up"
for l in 1 5 30 41; do for c in en de code tool; do LAYER=$l timeout 300 nice -n 15 taskset -c 0-8,12-20 python3 tools/digits.py $c 2>&1 | grep -v "RMS\|no reference" | sed "s/^/L$l /"; done; done
