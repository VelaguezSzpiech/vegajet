W=/srv/dev/projects/ds41-iq1m/clattn/work; S=$W/../src; CM=$W/../../clmega/work
R="systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 nice -n 19 taskset -c 0-8,12-20 env SIM_WORKERS=3 SIM_MEM_GB=4"
F=/srv/dev/projects/irongate/sim/forecast; B=/opt/rocm-6.4.1/lib/llvm/bin
