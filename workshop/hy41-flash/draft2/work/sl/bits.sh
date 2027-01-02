cd /srv/dev-bulk/builds/hy41/draft2/w4; L=/srv/dev/projects/hy41-flash/draft2/work/sl/bits.log; : > $L; r=0
for p in 0 1 2 3 4 5 6; do for s in 0 1; do T=; [ $s = 0 ] && T=../sl/tl; /srv/dev/projects/hy41-flash/sim.sh timeout 900 python3 -B tools/hy41_down_sl_sim.py ../eng13/mod ../sl/mod $p $s $T >> $L 2>&1 || r=1; done; done; echo "rc=$r" >> $L
