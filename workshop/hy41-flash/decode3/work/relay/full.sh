R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/decode3/relay; . $R/decode3/work/relay/args.sh; relay_args $O/mod
for i in "${!A[@]}"; do [ "${A[$i]}" != --budget ] || A[$((i+1))]=100000; done
export CWSR=20930560 MODINDEX=$O/index.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 VJ_REAL_READS=1 VJ_REPLAY_KERNELS=1 SLIDE_K=429
$R/sim.sh timeout 1500 $O/replay "${A[@]}"; echo "rc=$?"
