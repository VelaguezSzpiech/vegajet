#!/bin/bash
# hy41_split_build.sh kernels|...   Modules and CPU tests of lane split into /srv/dev-bulk/builds/hy41/split (OUT). Never into a folder that a waiting card job uses. Call it through ../../light.sh.
set -e; cd "$(dirname "$0")/.."; O=${OUT:-/srv/dev-bulk/builds/hy41/split}; mkdir -p $O/mod $O/obj $O/emu $O/isa; export TMPDIR=$O
OLD=/opt/rocm-6.4.1 NEW=/srv/dev/opt/therock-7.12         # split_in like the q8s module, split_norm like vj_hy41_step, whose results it must repeat
one() { n=$1 T=$2; shift 2; ROCM_PATH=$T $T/bin/hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=${CONTRACT:-off} -fuse-cuid=none -std=c++17 -I. "$@" -x hip ops/kernels/$n.hip -o $O/$n.bundle
    $T/llvm/bin/clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/$n.bundle --output=$O/mod/$n.hsaco; rm $O/$n.bundle
    $T/llvm/bin/llvm-objdump -d $O/mod/$n.hsaco > $O/isa/$n.isa
    echo "$n $(stat -c%s $O/mod/$n.hsaco) B: $($OLD/llvm/bin/llvm-readelf --notes $O/mod/$n.hsaco | grep -E '\.name: +vj|vgpr_count|sgpr_count|vgpr_spill|sgpr_spill|group_segment_fixed|private_segment_fixed' | tr -s ' ' | tr '\n' ' ')"; }
for what in "$@"; do case $what in
kernels) one vj_hy41_split_in $OLD; one vj_hy41_split_norm $NEW; one vj_hy41_split_in_log $OLD; one vj_hy41_split_norm_log $NEW
    CONTRACT=fast one vj_hy41_split_first $OLD -DVJ_HY_VGPR=48; one vj_hy41_split_pick $OLD; CONTRACT=fast one vj_hy41_split_first_log $OLD -DVJ_HY_VGPR=48; one vj_hy41_split_pick_log $OLD; one vj_hy41_split_pick2 $OLD; one vj_hy41_split_pick2_log $OLD; one vj_hy41_split_pick3 $OLD; one vj_hy41_split_pick3_log $OLD
    export CONTRACT=fast; one vj_hy41_split_first2 $OLD -DVJ_HY_VGPR=48; one vj_hy41_split_first2_log $OLD -DVJ_HY_VGPR=48; CONTRACT=fast-honor-pragmas one vj_hy41_ffn_early_log $OLD -DVJ_HY_VGPR=48 -DVJ_HY_RANK8 -DVJ_HY_ROUTER_FIRST=1; unset CONTRACT          # first: the flags of vj_hy41_ffn_early
    (cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS);;
wide) one vj_hy41_lin_wide $OLD; mv $O/mod/vj_hy41_lin_wide.hsaco $O/mod/vj_hy41_lin_in4_w8.hsaco; mv $O/isa/vj_hy41_lin_wide.isa $O/isa/vj_hy41_lin_in4_w8.isa;;
last) one vj_hy41_split_last $OLD;;
touch) for v in 2 3 4; do one vj_hy41_ffn_out_rows $OLD -DVJ_HY_K=$v; mv $O/mod/vj_hy41_ffn_out_rows.hsaco $O/mod/vj_hy41_rows_lane8t_k$v.hsaco; mv $O/isa/vj_hy41_ffn_out_rows.isa $O/isa/vj_hy41_rows_lane8t_k$v.isa; done;;
walk) for v in "2 48" "4 84"; do set -- $v; one vj_hy41_split_first_walk $OLD -DVJ_HY_WALK_N=$1u -DVJ_HY_WALK_P=1u -DVJ_HY_VGPR=$2 -DVJ_HY_NAME=vj_hy41_split_first2_walk$1; mv $O/mod/vj_hy41_split_first_walk.hsaco $O/mod/vj_hy41_split_first2_walk$1.hsaco; mv $O/isa/vj_hy41_split_first_walk.isa $O/isa/vj_hy41_split_first2_walk$1.isa; done;;
emu) for n in vj_hy41_q8s_attn vj_hy41_split_in vj_hy41_split_norm vj_hy41_split_in_log vj_hy41_split_norm_log vj_hy41_step; do g++ -std=c++20 -O2 -march=haswell -ffp-contract=off -w -DHY41_EMU -I. -x c++ -c ops/kernels/$n.hip -o $O/emu/$n.o; done
    g++ -std=c++20 -O2 -march=haswell -ffp-contract=off -w -DHY41_EMU -I. tests/test_hy41_split.cpp core/gguf_reader.cpp $O/emu/*.o -o $O/test_split;;
emu-r) mkdir -p $O/emu-r; E="g++ -std=c++20 -O2 -w -DHY41_EMU -I. -x c++ -c"
    $E -DVJ_HY_VGPR=48 -DVJ_HY_NAME=vj_hy41_ffn_early -DVJ_HY_RANK8 -DVJ_HY_ROUTER_FIRST=1 ops/kernels/vj_hy41_ffn_in.hip -o $O/emu-r/early.o
    $E -DVJ_HY_VGPR=48 -DVJ_HY_NAME=vj_hy41_ffn_early_deal -DVJ_HY_RANK8 -DVJ_HY_ROUTER_FIRST=1 -DVJ_HY_DEAL -DVJ_HY_WHOLE_GROUP ops/kernels/vj_hy41_ffn_in.hip -o $O/emu-r/early_deal.o
    $E ops/kernels/vj_hy41_split_first.hip -o $O/emu-r/first.o; $E -ffp-contract=off ops/kernels/vj_hy41_split_pick.hip -o $O/emu-r/pick.o; $E ops/kernels/vj_hy41_split_first_log.hip -o $O/emu-r/first_log.o; $E -ffp-contract=off ops/kernels/vj_hy41_split_pick_log.hip -o $O/emu-r/pick_log.o
    for k in pick2 pick2_log pick3 pick3_log; do $E -ffp-contract=off ops/kernels/vj_hy41_split_$k.hip -o $O/emu-r/$k.o; done; for k in first2 first2_log; do $E ops/kernels/vj_hy41_split_$k.hip -o $O/emu-r/$k.o; done
    $E -DVJ_HY_VGPR=48 -DVJ_HY_RANK8 -DVJ_HY_ROUTER_FIRST=1 ops/kernels/vj_hy41_ffn_early_log.hip -o $O/emu-r/early_log.o; $E -ffp-contract=off ops/kernels/vj_hy41_step.hip -o $O/emu-r/step.o
    g++ -std=c++20 -O2 -w -DHY41_EMU -I. tests/test_hy41_split_r.cpp core/gguf_reader.cpp $O/emu-r/*.o -o $O/test_split_r;;
lists) g++ -std=c++20 -O2 -w -I. tests/test_hy41_real_arms.cpp core/gguf_reader.cpp -o $O/test_lists;;
waits) g++ -std=c++20 -O2 -w -I. tests/test_hy41_split_wait.cpp core/gguf_reader.cpp -o $O/test_waits
    python3 -B tools/hy41_wait_resources.py $O/mod > $O/limits; $O/test_waits ${ARM:?} < $O/limits; python3 -B tools/hy41_barrier_check.py $O/mod/vj_hy41_split_{in,norm}{,_log}.hsaco
    c=$(grep -c s_memrealtime $O/isa/vj_hy41_split_norm.isa) d=$(grep -c 0x4c4b4 $O/isa/vj_hy41_split_norm.isa); [ $c = 2 ] && [ $d = 1 ] && ! grep -q s_memrealtime $O/isa/vj_hy41_split_in.isa && echo "ISA: one wait, in split_norm, with its limit of 5000000 ticks PASS";;
fail-r) mkdir -p $O/fail; E="g++ -std=c++20 -O2 -w -DHY41_EMU -I. -x c++ -c"; X=ops/kernels/vj_hy41_exp_row1.hip      # the flags of tools/hy41_ffn_build.sh
    for v in 23:iq4xs 21:iq3s; do f=${v%:*} n=${v#*:}; $E -DVJ_HY_FMT=$f -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_gu_row1_$n $X -o $O/fail/gu$f.o; $E -DVJ_HY_FMT=$f -DVJ_HY_DOWN=1 -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_down_row1_$n $X -o $O/fail/down$f.o; done
    $E -DVJ_HY41_PIN_PAIRS -DVJ_HY41_GU_PLAIN=1 -DVJ_HY41_GU_PREFETCH ops/vj_hy41_dsexp_row1.hip -o $O/fail/dsexp.o
    g++ -std=c++20 -O2 -w -DHY41_EMU -I. tests/test_hy41_split_r_fail.cpp $O/fail/*.o $O/emu-r/pick.o $O/emu-r/pick2.o $O/emu-r/pick3.o -o $O/test_split_r_fail;;
gate-r) $O/test_gate $O/mod/vj_hy41_split_{first,pick,first2,pick2,pick3}{,_log}.hsaco $O/mod/vj_hy41_ffn_early_log.hsaco; python3 -B tools/vj_strict_gate.py $O/mod/vj_hy41_split_{first,pick,first2,pick2,pick3}{,_log}.hsaco $O/mod/vj_hy41_ffn_early_log.hsaco;;
isa-r) M=$O/mod; python3 -B tools/hy41_barrier_check.py $M/vj_hy41_split_{first,pick,first2,pick2,pick3}{,_log}.hsaco
    masked() { python3 -B tools/hy41_barrier_check.py $1 | grep -c MASKED || true; }; [ $(masked $M/ffn_early.hsaco) = $(masked $M/vj_hy41_ffn_early_log.hsaco) ] && echo "ffn_early_log: as many masked barriers as the kernel in use ($(masked $M/ffn_early.hsaco)), none added"
    python3 -B tools/hy41_fp_check.py $M/vj_hy41_ffn_early_log.hsaco:vj_hy41_ffn_early_log $M/ffn_early.hsaco:vj_hy41_ffn_early; for k in {first,pick,first2,pick2,pick3}{,_log}; do python3 -B tools/hy41_fp_check.py $M/vj_hy41_split_$k.hsaco:vj_hy41_split_$k $M/ffn_early.hsaco:vj_hy41_ffn_early; done
    c=$(grep -c s_memrealtime $O/isa/vj_hy41_split_pick.isa) d=$(grep -c 0x4c4b4 $O/isa/vj_hy41_split_pick.isa); [ $c = 2 ] && [ $d = 1 ] && ! grep -q s_memrealtime $O/isa/vj_hy41_split_first.isa && ! grep -q s_memrealtime $O/isa/vj_hy41_split_first2.isa && [ $(grep -c s_memrealtime $O/isa/vj_hy41_split_pick2.isa) = 2 ] && [ $(grep -c 0x4c4b4 $O/isa/vj_hy41_split_pick2.isa) = 1 ] && echo "ISA: one wait, in split_pick, with its limit of 5000000 ticks PASS";;
fp) M=$O/mod; for x in "" _log; do python3 -B tools/hy41_fp_check.py $M/vj_hy41_split_in$x.hsaco:vj_hy41_split_in$x $M/vj_hy41_q8s_attn.hsaco:vj_hy41_q8s_in4
    python3 -B tools/hy41_fp_check.py $M/vj_hy41_split_norm$x.hsaco:vj_hy41_split_norm$x $M/vj_hy41_step.hsaco:vj_hy41_query_norm; done;;
gate) g++ -std=c++20 -O1 -w -I. -Iinclude -I$O/cmake/generated tests/test_hy41_module_gate.cpp $O/obj/hsaco_gate.o $O/obj/hsaco_bundle.o $O/obj/grid_planner.o -o $O/test_gate
    $O/test_gate $O/mod/vj_hy41_split_{in,norm}{,_log}.hsaco; python3 -B tools/vj_strict_gate.py --max-vgpr 84 $O/mod/vj_hy41_split_in{,_log}.hsaco; python3 -B tools/vj_strict_gate.py $O/mod/vj_hy41_split_norm{,_log}.hsaco;;
*) echo "unknown: $what"; exit 2;;
esac; done
