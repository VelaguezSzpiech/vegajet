set -eu
src=$(realpath ../../src)
out=$PWD
rocm=/srv/dev/opt/therock-7.12
export TMPDIR="$PWD" M5N_PACKED=1
long_flag=
if [ "$M5N_PACKED" = 1 ]; then
    # Match the expert nibble permutation across decode, draft, cached tails and prefill.
    for name in plan4 plan8 up4 up8 down4 down8 gridf8 gridf6 grid8 grid6 xone xpup xpdn; do
        flags=-DM5N_EX8
        case "$name" in
            plan*) k=compact; flags="$flags -DM5N_GROUP=${name#plan} -DM5N_ROUTE_PLAN";;
            up*) k=compact; flags="$flags -DM5N_GROUP=${name#up} -DM5N_ROUTE_UP";;
            down*) k=compact; flags="$flags -DM5N_GROUP=${name#down}";;
            gridf*) k=grid; flags="-DM5N_GRID_M=${name#gridf} -DM5N_GRID_FIXED";;
            grid*) k=grid; flags="-DM5N_GRID_M=${name#grid}";;
            xone) k=moe;;
            xpup) k=moe_prefill; flags="$flags -DM5N_EX8_UP";;
            xpdn) k=moe_prefill;;
        esac
        n=long20_vj_m5n_$name
        d="$src/ops/kernels/m5n"
        "$rocm/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 -I"$src" \
            $flags -DM5N_LONG_SWARM -I"$d" -x hip "$d/vj_m5n_$k.hip" -o "$out/$n.hsaco"
        "$rocm/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle --input="$out/$n.hsaco" \
            --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$out/$n.co"
        python3 -B "$src/tools/vj_strict_gate.py" --max-vgpr 48 --src "$d/vj_m5n_$k.hip" \
            --kernarg-map "$src/tools/m5n/compact_abi.txt" "$out/$n.co"
    done
    long_flag="$long_flag -mssse3"
fi
