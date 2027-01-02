D=/srv/dev/projects/hy41-flash/draft2/work/race-d; cd $D
/srv/dev/projects/hy41-flash/sim.sh timeout 400 python3 -B core.py ${1:-/srv/dev-bulk/builds/hy41/draft2/rd/t/all.hsaco}:vj_hy41_core_ahead window,sparse ${2:-100,199,1200,1500} 2>&1
