cd /srv/dev-bulk/builds/hy41/draft2/w4; L=/srv/dev/projects/hy41-flash/draft2/work/sl/bits_tiny.log; : > $L; r=0
for p in 0 2 6; do /srv/dev/projects/hy41-flash/sim.sh timeout 900 python3 -B tools/hy41_down_sl_sim.py ../eng13/mod ../sl/mod $p 102 >> $L 2>&1 || r=1; done; echo "rc=$r" >> $L
