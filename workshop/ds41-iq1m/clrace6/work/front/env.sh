S=/srv/dev/projects/ds41-iq1m/clrace6/src; FD=/srv/dev/projects/ds41-iq1m/clrace6/work/front; CM=/srv/dev/projects/ds41-iq1m/clmega/work
export TMPDIR=/srv/dev/projects/ds41-iq1m/clrace6/work/tmp
R="systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 nice -n 19 taskset -c 0-8,12-20 env SIM_WORKERS=3 SIM_MEM_GB=4"
F=/srv/dev/projects/irongate/sim/forecast
