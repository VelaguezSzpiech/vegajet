cd /srv/dev/projects/hy41-flash/split/work
for e in end start; do for g in 0 1; do export EDGES=$e LOGS=$g; HY41_POS=1023 bash addr.sh split 1,2; HY41_POS=2047 bash addr.sh split 1; done; done; echo all done
