exec systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 nice -n19 taskset -c 0-8,12-20 env OMP_NUM_THREADS=2 /srv/dev/opt/venvs/rocm-kl-lora/bin/python "$@"
