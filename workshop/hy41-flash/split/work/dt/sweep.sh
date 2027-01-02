cd /srv/dev/projects/hy41-flash/split/work/dt
S="-DVJ_RT_STEPS=2"
./sw.sh t16 16 2,3,4 -DVJ_HY_VGPR=64 $S -DVJ_RT_TILES=1
./sw.sh t12 12 2,3,4 $S -DVJ_RT_TILES=1
./sw.sh c16 16 2,3,4 -DVJ_HY_VGPR=64 $S
./sw.sh c16a6 16 2,3,4 -DVJ_HY_VGPR=64 $S -DVJ_RT_AHEAD=6
SNAKE=1 ./sw.sh c16s 16 2,3,4 -DVJ_HY_VGPR=64 $S
./sw.sh c12a6 12 2,3,4 $S -DVJ_RT_AHEAD=6
SNAKE=1 ./sw.sh c12s 12 2,3,4 $S
echo END
