#!/bin/bash
# hy41_ffn_build.sh emu|kernels|gates|probe   Builds lane ffn's test, kernels and probe into /srv/dev-bulk/builds/hy41/ffn (OUT). Call through ../../light.sh or heavy.sh.
set -e; S=$(cd "$(dirname "$0")/.." && pwd); O=${OUT:-/srv/dev-bulk/builds/hy41/ffn}; mkdir -p $O/emu $O/mod $O/obj; cd $S; export TMPDIR=$O
E1="vj_hy41_exp_row1.hip"; Q="vj_hy41_q8_row1.hip"
# name | source | flags
V="ffn_in|ops/kernels/vj_hy41_ffn_in.hip|-DVJ_HY_VGPR=48
ffn_early|ops/kernels/vj_hy41_ffn_in.hip|-DVJ_HY_VGPR=48 -DVJ_HY_NAME=vj_hy41_ffn_early -DVJ_HY_RANK8 -DVJ_HY_ROUTER_FIRST=1
ffn_early_deal|ops/kernels/vj_hy41_ffn_in.hip|-DVJ_HY_VGPR=48 -DVJ_HY_NAME=vj_hy41_ffn_early_deal -DVJ_HY_RANK8 -DVJ_HY_ROUTER_FIRST=1 -DVJ_HY_DEAL -DVJ_HY_WHOLE_GROUP
site|ops/kernels/vj_hy41_site.hip|
pick|ops/kernels/vj_hy41_pick.hip|
out|ops/kernels/$Q|-DVJ_HY_NB=8 -DVJ_HY_NAME=vj_hy41_q8_row1_nb8
dense12|ops/kernels/$Q|-DVJ_HY_NB=12 -DVJ_HY_FMTS=3 -DVJ_HY_NAME=vj_hy41_q8_row1_nb12
dense24|ops/kernels/$Q|-DVJ_HY_NB=24 -DVJ_HY_NAME=vj_hy41_q8_row1_nb24
gu23|ops/kernels/$E1|-DVJ_HY_FMT=23 -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_gu_row1_iq4xs
gu21|ops/kernels/$E1|-DVJ_HY_FMT=21 -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_gu_row1_iq3s
down23|ops/kernels/$E1|-DVJ_HY_FMT=23 -DVJ_HY_DOWN=1 -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_down_row1_iq4xs
down21|ops/kernels/$E1|-DVJ_HY_FMT=21 -DVJ_HY_DOWN=1 -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_down_row1_iq3s
gu16|ops/kernels/$E1|-DVJ_HY_FMT=16 -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_gu_unit_iq2xxs
gu22|ops/kernels/$E1|-DVJ_HY_FMT=22 -DVJ_HY_AHEAD=1 -DVJ_HY_IQ2_DICT -DVJ_HY_NAME=vj_hy41_gu_unit_iq2s
gu18|ops/kernels/$E1|-DVJ_HY_FMT=18 -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_gu_unit_iq3xxs
down18|ops/kernels/$E1|-DVJ_HY_FMT=18 -DVJ_HY_DOWN=1 -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_down_unit_iq3xxs
dsexp|ops/vj_hy41_dsexp_row1.hip|-DVJ_HY41_PIN_PAIRS -DVJ_HY41_GU_PLAIN=1 -DVJ_HY41_GU_PREFETCH
site4|ops/kernels/vj_hy41_site.hip|-DVJ_HY_SITE4
site4_log|ops/kernels/vj_hy41_site.hip|-DVJ_HY_SITE4 -DVJ_HY_SITE_LOG
site4_send|ops/kernels/vj_hy41_site.hip|-DVJ_HY_SITE4 -DVJ_HY_SITE_SEND
site4_send64|ops/kernels/vj_hy41_site.hip|-DVJ_HY_SITE4 -DVJ_HY_SITE_SEND -DVJ_HY_SITE_LINES
site4_rows|ops/kernels/vj_hy41_site.hip|-DVJ_HY_SITE4 -DVJ_HY_SITE_SEND -DVJ_HY_SITE_ROWS
site4_rows64|ops/kernels/vj_hy41_site.hip|-DVJ_HY_SITE4 -DVJ_HY_SITE_SEND -DVJ_HY_SITE_LINES -DVJ_HY_SITE_ROWS
site4_rows64_duo|ops/kernels/vj_hy41_site_duo.hip|-DVJ_HY_DUO_ROWS
site4_rows64_relay|ops/kernels/vj_hy41_site_duo.hip|-DVJ_HY_DUO_RELAY
site4_rows64_relay_m12|ops/kernels/vj_hy41_site_duo.hip|-DVJ_HY_DUO_RELAY_M12
$([ "$1" = emu ] || echo 'site4_rows64_relay_m12_int8|ops/kernels/vj_hy41_relay_m12_int8.hiph|-ffp-contract=off -mllvm -disable-machine-licm')
site4_send64_duo|ops/kernels/vj_hy41_site_duo.hip|
site4_send64_mix|ops/kernels/vj_hy41_site_duo.hip|-DVJ_HY_DUO_MIX
site4_send64_mix_poll1|ops/kernels/vj_hy41_site_duo.hip|-DVJ_HY_DUO_MIX -DVJ_HY_POLL1
site_in4|ops/kernels/vj_hy41_site_next.hip|-DVJ_HY_DUO_MIX
site4_send_log|ops/kernels/vj_hy41_site.hip|-DVJ_HY_SITE4 -DVJ_HY_SITE_SEND -DVJ_HY_SITE_LOG
out_site|ops/kernels/vj_hy41_ffn_out_site.hip|
q8s_site8|ops/kernels/vj_hy41_q8s_site.hip|-DVJ_HY_Q8S_SITE=8 -DVJ_HY_NAME=vj_hy41_q8s_site8
q8s_site16|ops/kernels/vj_hy41_q8s_site.hip|-DVJ_HY_Q8S_SITE=16 -DVJ_HY_NAME=vj_hy41_q8s_site16
quartet|ops/kernels/vj_hy41_site.hip|-DVJ_HY_SITE4 -DVJ_HY_QUARTET
q8_heads|ops/kernels/vj_hy41_q8_heads.hip|-ffp-contract=off
q8_attn|ops/kernels/vj_hy41_q8_attn.hip|-ffp-contract=off
q8_short|ops/kernels/vj_hy41_q8_short.hip|-ffp-contract=off
prefolded|ops/kernels/vj_hy41_site.hip|-DVJ_HY_SITE4 -DVJ_HY_PREFOLDED
prefold8|ops/kernels/vj_hy41_prefold.hip|-DVJ_HY_NB=8 -DVJ_HY_NAME=vj_hy41_prefold8
prefold12|ops/kernels/vj_hy41_prefold.hip|-DVJ_HY_NB=12 -DVJ_HY_NAME=vj_hy41_prefold12
prefold24|ops/kernels/vj_hy41_prefold.hip|-DVJ_HY_NB=24 -DVJ_HY_NAME=vj_hy41_prefold24
vj_hy41_engram|ops/kernels/vj_hy41_engram.hip|-ffp-contract=off
vj_hy41_q8s_attn|ops/kernels/vj_hy41_q8s_attn.hip|-ffp-contract=off
vj_hy41_lin|ops/kernels/vj_hy41_lin.hip|-ffp-contract=off
vj_hy41_lin_query|ops/kernels/vj_hy41_lin_query.hip|-ffp-contract=off
vj_hy41_trips|ops/kernels/vj_hy41_trips.hip|-ffp-contract=off
vj_hy41_core2_win|ops/kernels/vj_hy41_core2.hip|-ffp-contract=off
vj_hy41_core2_spr|ops/kernels/vj_hy41_core2.hip|-ffp-contract=off -DVJ_CORE_SPARSE
vj_hy41_engram_gate1|ops/kernels/vj_hy41_engram_gate1.hip|-ffp-contract=off
vj_hy41_trips2|ops/kernels/vj_hy41_trips2.hip|-ffp-contract=off
vj_hy41_out_t|ops/kernels/vj_hy41_out_flat.hip|-ffp-contract=off
vj_hy41_split_last_t|ops/kernels/vj_hy41_split_last.hip|-ffp-contract=off -DVJ_HY_FLAT -DVJ_HY_VGPR=48
vj_hy41_engram2|ops/kernels/vj_hy41_engram2.hip|-ffp-contract=off
vj_hy41_engram2_trips|ops/kernels/vj_hy41_engram2_trips.hip|-ffp-contract=off
vj_hy41_engram3|ops/kernels/vj_hy41_engram3.hip|-ffp-contract=off
vj_hy41_engram3_rows|ops/kernels/vj_hy41_engram3_rows.hip|-ffp-contract=off
vj_hy41_stripe|ops/kernels/vj_hy41_stripe.hip|-ffp-contract=off
vj_hy41_stripe_index|ops/kernels/vj_hy41_stripe_index.hip|-ffp-contract=off
$([ "$1" = emu ] || echo 'vj_hy41_rows_list_m12_accept|ops/kernels/vj_hy41_rows_list_m12_accept.hip|-ffp-contract=off -mllvm -disable-machine-licm
vj_hy41_gu_s64_23|ops/kernels/vj_hy41_gu_s64.hip|-ffp-contract=off -DVJ_HY_VGPR=40 -DVJ_HY_OVERLAP_U=1 -DVJ_HY_GFMT=23 -DVJ_HY_UFMT=23 -DVJ_HY_NAME=vj_hy41_gu_s64_23
vj_hy41_gu_s64_21|ops/kernels/vj_hy41_gu_s64.hip|-ffp-contract=off -DVJ_HY_VGPR=40 -DVJ_HY_OVERLAP_U=1 -DVJ_HY_GFMT=21 -DVJ_HY_UFMT=21 -DVJ_HY_NAME=vj_hy41_gu_s64_21
vj_hy41_gu_s64_22|ops/kernels/vj_hy41_gu_s64.hip|-ffp-contract=off -DVJ_HY_VGPR=40 -DVJ_HY_OVERLAP_U=1 -DVJ_HY_GFMT=22 -DVJ_HY_UFMT=22 -DVJ_HY_NAME=vj_hy41_gu_s64_22
vj_hy41_gu_s64_16|ops/kernels/vj_hy41_gu_s64.hip|-ffp-contract=off -DVJ_HY_VGPR=40 -DVJ_HY_OVERLAP_U=1 -DVJ_HY_GFMT=16 -DVJ_HY_UFMT=16 -DVJ_HY_NAME=vj_hy41_gu_s64_16
vj_hy41_gu_s64_18|ops/kernels/vj_hy41_gu_s64.hip|-ffp-contract=off -DVJ_HY_VGPR=40 -DVJ_HY_OVERLAP_U=1 -DVJ_HY_GFMT=18 -DVJ_HY_UFMT=18 -DVJ_HY_NAME=vj_hy41_gu_s64_18
vj_hy41_gu_s64_22_18|ops/kernels/vj_hy41_gu_s64.hip|-ffp-contract=off -DVJ_HY_VGPR=40 -DVJ_HY_OVERLAP_U=1 -DVJ_HY_GFMT=22 -DVJ_HY_UFMT=18 -DVJ_HY_NAME=vj_hy41_gu_s64_22_18
vj_hy41_gu_s64_sl_23|ops/kernels/vj_hy41_gu_s64.hip|-ffp-contract=off -DVJ_GU_SL=1 -DVJ_HY_VGPR=40 -DVJ_HY_OVERLAP_U=1 -DVJ_HY_GFMT=23 -DVJ_HY_UFMT=23 -DVJ_HY_NAME=vj_hy41_gu_s64_sl_23
vj_hy41_gu_s64_sl_21|ops/kernels/vj_hy41_gu_s64.hip|-ffp-contract=off -DVJ_GU_SL=1 -DVJ_HY_VGPR=40 -DVJ_HY_OVERLAP_U=1 -DVJ_HY_GFMT=21 -DVJ_HY_UFMT=21 -DVJ_HY_NAME=vj_hy41_gu_s64_sl_21
vj_hy41_gu_s64_sl_22|ops/kernels/vj_hy41_gu_s64.hip|-ffp-contract=off -DVJ_GU_SL=1 -DVJ_HY_VGPR=40 -DVJ_HY_OVERLAP_U=1 -DVJ_HY_GFMT=22 -DVJ_HY_UFMT=22 -DVJ_HY_NAME=vj_hy41_gu_s64_sl_22
vj_hy41_gu_s64_sl_16|ops/kernels/vj_hy41_gu_s64.hip|-ffp-contract=off -DVJ_GU_SL=1 -DVJ_HY_VGPR=40 -DVJ_HY_OVERLAP_U=1 -DVJ_HY_GFMT=16 -DVJ_HY_UFMT=16 -DVJ_HY_NAME=vj_hy41_gu_s64_sl_16
vj_hy41_gu_s64_sl_18|ops/kernels/vj_hy41_gu_s64.hip|-ffp-contract=off -DVJ_GU_SL=1 -DVJ_HY_VGPR=40 -DVJ_HY_OVERLAP_U=1 -DVJ_HY_GFMT=18 -DVJ_HY_UFMT=18 -DVJ_HY_NAME=vj_hy41_gu_s64_sl_18
vj_hy41_gu_s64_sl_22_18|ops/kernels/vj_hy41_gu_s64.hip|-ffp-contract=off -DVJ_GU_SL=1 -DVJ_HY_VGPR=40 -DVJ_HY_OVERLAP_U=1 -DVJ_HY_GFMT=22 -DVJ_HY_UFMT=18 -DVJ_HY_NAME=vj_hy41_gu_s64_sl_22_18
vj_hy41_down_sl_23|ops/kernels/vj_hy41_down_sl.hip|-ffp-contract=off -DVJ_HY_VGPR=32 -DVJ_SL_G=768 -DVJ_HY_FMT=23 -DVJ_HY_NAME=vj_hy41_down_sl_23
vj_hy41_down_sl_21|ops/kernels/vj_hy41_down_sl.hip|-ffp-contract=off -DVJ_HY_VGPR=32 -DVJ_SL_G=768 -DVJ_HY_FMT=21 -DVJ_HY_NAME=vj_hy41_down_sl_21
vj_hy41_down_sl_18|ops/kernels/vj_hy41_down_sl.hip|-ffp-contract=off -DVJ_HY_VGPR=32 -DVJ_SL_G=768 -DVJ_HY_FMT=18 -DVJ_HY_NAME=vj_hy41_down_sl_18
vj_hy41_down_sl384_23|ops/kernels/vj_hy41_down_sl.hip|-ffp-contract=off -DVJ_HY_VGPR=32 -DVJ_SL_G=384 -DVJ_HY_FMT=23 -DVJ_HY_NAME=vj_hy41_down_sl384_23
vj_hy41_down_sl384_21|ops/kernels/vj_hy41_down_sl.hip|-ffp-contract=off -DVJ_HY_VGPR=32 -DVJ_SL_G=384 -DVJ_HY_FMT=21 -DVJ_HY_NAME=vj_hy41_down_sl384_21
vj_hy41_down_sl384_18|ops/kernels/vj_hy41_down_sl.hip|-ffp-contract=off -DVJ_HY_VGPR=32 -DVJ_SL_G=384 -DVJ_HY_FMT=18 -DVJ_HY_NAME=vj_hy41_down_sl384_18
slice|ops/kernels/vj_hy41_slice.hip|-ffp-contract=off
window|ops/kernels/vj_hy41_window.hip|-ffp-contract=off -mllvm -disable-machine-licm
sparse|ops/kernels/vj_hy41_sparse.hip|-ffp-contract=off -mllvm -disable-machine-licm
attn_out|ops/kernels/vj_hy41_out.hip|-ffp-contract=off
screen8|ops/kernels/vj_hy41_head_screen.hip|-DVJ_SCREEN_ONLY -DVJ_HEAD_WAVES=8 -Dvj_hy41_head_screen=vj_hy41_head_screen8
head_pick|ops/kernels/vj_hy41_head_screen.hip|-DVJ_PICK_ONLY')"
for what in "$@"; do case $what in
emu) while IFS='|' read -r n s f; do [ -n "$n" ] || continue; [ -n "$ONLY" ] && [ "$ONLY" != $n ] || g++ -std=c++20 -O2 -w -DHY41_EMU -I. $f -x c++ -c $s -o $O/emu/$n.o; done <<< "$V"
    g++ -std=c++20 -O2 -w -DHY41_EMU -I. -c tests/test_hy41_ffn_emu.cpp -o $O/emu/test.o; g++ -o $O/ffn_emu $O/emu/*.o;;
kernels) R=${VJ_HY_ROCM:-/opt/rocm-6.4.1}; export ROCM_PATH=$R PATH=$R/bin:$R/llvm/bin:$PATH
    for op in store pack query direct merge gather; do
        V="$V
vj_hy41_far_${op}_wide|ops/kernels/vj_hy41_far_wide.hip|-ffp-contract=off -mllvm -disable-machine-licm -DVJ_WIDE_${op^^}"
    done
    printf 'step|ops/kernels/vj_hy41_step.hip|-ffp-contract=off\nbase|ops/kernels/vj_kfd_base.hip|-ffp-contract=off\n%s\n' "$V" | while IFS='|' read -r n s f; do
        [ -n "$ONLY" ] && [ "$ONLY" != $n ] && continue
        T=$R; case $n in step|base|site4_rows64_duo|site4_rows64_relay|site4_rows64_relay_m12|site4_rows64_relay_m12_int8|site4_send64_duo|site4_send64_mix|site4_send64_mix_poll1|site_in4|vj_hy41_engram|vj_hy41_core2_*|vj_hy41_gu_s64_*) T=/srv/dev/opt/therock-7.12;; esac      # core builds its two modules with this one (the other needs scratch for hc_site)
        ROCM_PATH=$T $T/bin/hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 $f -x hip $s -o $O/mod/$n.bundle
        clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/mod/$n.bundle --output=$O/mod/$n.hsaco; rm $O/mod/$n.bundle
        llvm-objdump -d $O/mod/$n.hsaco > $O/mod/$n.isa
        echo "$n $(stat -c%s $O/mod/$n.hsaco) B: $(llvm-readelf --notes $O/mod/$n.hsaco | grep -E '\.name: +vj|vgpr_count|vgpr_spill|sgpr_spill|group_segment_fixed|private_segment_fixed' | tr -s ' ' | tr '\n' ' ')"
    done
    (cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS);;
gates) cmake -S . -B $O/cmake -DVEGAJET_CPU_ONLY=ON | tail -1;;   # generated/hsaco_gates.inc
probe) F="-std=c++20 -O2 -I. -Iinclude -I$O/cmake/generated -ffunction-sections -fdata-sections -pthread"; L=""
    for f in kfd_runtime hsaco_bundle gpu_select host_preflight hsaco_gate grid_planner vram_planner; do L="$L $O/obj/$f.o"; [ $O/obj/$f.o -nt core/$f.cpp ] && [ $O/obj/$f.o -nt $O/cmake/generated/hsaco_gates.inc ] || g++ $F -w -c core/$f.cpp -o $O/obj/$f.o; done
    g++ $F -Wall -Wextra -Wno-missing-field-initializers tools/hy41_ffn_probe.cpp $L -Wl,--gc-sections -o $O/hy41_ffn_probe;;
esac; done
